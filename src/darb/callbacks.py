"""SB3 callbacks that observe training without changing it."""

from __future__ import annotations

import copy
import csv
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
from mujoco import mj_copyData  # ty: ignore[missing-module-member]  # native stubs lack it
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from darb.provenance import REPO_ROOT, _sha256
from darb.tracker_log import IncrementalSummary, TrackerLog, analytic_reference, save_log
from darb.tracking import write_or_warn
from darb.training import component_env, make_env

SUMMARY_TIMING = "summary_timing.csv"
VALUE_DIAGNOSTICS = "value_diagnostics.csv"


def _layout(model: Any) -> tuple[int, ...]:
    """Size fields that must agree for ``mj_copyData`` between two models to be memory-safe."""
    return (model.nq, model.nv, model.nu, model.na, model.nbody, model.nbuffer, model.narena)


class GradientTracker(BaseCallback):
    """Records every training step's components ``f`` and the zero-action counterfactual ``f0``.

    ``f0`` comes from a shadow env per training env: before each step the training env's whole ``MjData`` is copied
    into the shadow, which is then stepped with a zero action. A full copy rather than ``mj_getState``: some envs
    (Ant v5) read derived quantities such as ``xpos`` before stepping, which lag ``qpos`` by one ``mj_step`` and
    are not part of any ``mjtState`` spec; the copy also carries the solver warm start. The shadow is only ever written from the
    training env, never the reverse, and nothing here draws from a global RNG, so training is unchanged.

    Rows go into arrays preallocated from the training budget (one row per vectorized step, plus one rollout of
    slack), so memory is fixed up front rather than per-step objects accumulating over a long run.

    Attributes:
        log: The run's ``TrackerLog``, set at the end of training.
        summary_times: ``(rows, seconds)`` per rollout whose summary ran, timing the summary update alone.
    """

    def __init__(
        self,
        env_id: str,
        out_path: Path,
        half_life: int = 10_000,
        analytic_csv: Path | str | None = None,
        env_kwargs: Mapping[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> None:
        """Configures the tracker.

        Args:
            env_id: Gymnasium id of the training env; the shadows are built from it.
            out_path: Where the raw log (``.npz``) is written at the end of training.
            half_life: Half-life in pooled transitions for the decayed-max summaries.
            analytic_csv: Spec-1 ``analytic_bounds.csv``; adds analytic-range ``k_c`` summaries when given. A relative
                path is taken from the repo root, so stored run settings stay valid when the checkout moves.
            env_kwargs: ``gym.make`` kwargs, matching the training env's.
            log_to_mlflow: Log summaries to the active MLflow run at the end of each rollout.
        """
        super().__init__()
        self.env_id = env_id
        self.out_path = Path(out_path)
        self.half_life = half_life
        self.analytic_csv = REPO_ROOT / analytic_csv if analytic_csv is not None else None
        self.env_kwargs = dict(env_kwargs or {})
        self.log_to_mlflow = log_to_mlflow
        self.analytic_ranges: dict[str, float] | None = None
        if self.analytic_csv is not None:
            ref = analytic_reference(self.analytic_csv, env_id)
            self.analytic_ranges = {c: v["range"] for c, v in ref.items()}
        self.log: TrackerLog
        self._envs: list[gym.Env] = []
        self._shadows: list[gym.Env] = []
        self._f = np.empty((0, 0, 0), dtype=np.float32)
        self._f0 = np.empty_like(self._f)
        self._terminated = np.empty((0, 0), dtype=bool)
        self._truncated = np.empty_like(self._terminated)
        self._rows = 0
        self._rollout_start = 0
        self.summary_times: list[tuple[int, float]] = []
        self._summary: IncrementalSummary

    def _init_callback(self) -> None:
        base = self.training_env.unwrapped
        if not isinstance(base, DummyVecEnv):
            raise TypeError(f"GradientTracker needs a DummyVecEnv base to read env state, got {type(base).__name__}")
        self._envs = list(base.envs)
        self._shadows = []
        for _ in self._envs:
            shadow = make_env(self.env_id, **self.env_kwargs)
            shadow.reset(seed=0)
            self._shadows.append(shadow)
        specs = component_env(self._shadows[0]).specs
        self._names = [s.name for s in specs]
        self._kinds = [s.kind for s in specs]
        u: Any = self._shadows[0].unwrapped
        self._dt = float(u.dt)
        space: Any = self._shadows[0].action_space
        self._zero = np.zeros(space.shape, dtype=space.dtype)
        for env in self._envs:
            src: Any = env.unwrapped
            if _layout(src.model) != _layout(u.model):
                raise ValueError(f"training env model differs from {self.env_id}; pass the training env_kwargs")

    def _copy_pre_states(self) -> None:
        """Loads each training env's current data, the next step's pre-state, into its shadow."""
        for env, shadow in zip(self._envs, self._shadows, strict=True):
            src: Any = env.unwrapped
            dst: Any = shadow.unwrapped
            mj_copyData(dst.data, dst.model, src.data)

    def _allocate(self, rows: int) -> None:
        """Resizes the row buffers to ``rows``, keeping the rows written so far."""
        n, k = len(self._envs), len(self._names)
        keep = self._rows
        for name, shape, dtype in (
            ("_f", (rows, n, k), np.float32),
            ("_f0", (rows, n, k), np.float32),
            ("_terminated", (rows, n), bool),
            ("_truncated", (rows, n), bool),
        ):
            buf = np.empty(shape, dtype=dtype)
            if keep:
                buf[:keep] = getattr(self, name)[:keep]
            setattr(self, name, buf)

    def _on_training_start(self) -> None:
        self._timestep0 = self.num_timesteps
        n = len(self._envs)
        remaining = max(int(getattr(self.model, "_total_timesteps", 0)) - self.num_timesteps, 0)
        # PPO finishes its last rollout, so it can step past the budget by up to one rollout.
        slack = int(getattr(self.model, "n_steps", 1))
        self._rows = 0
        self._allocate(-(-remaining // n) + slack)
        self._rollout_start = 0
        self.summary_times = []
        self._summary = IncrementalSummary(self._names, self._kinds, self.half_life, self.analytic_ranges)
        if self.analytic_csv is not None and mlflow.active_run() is not None:
            sha = _sha256(self.analytic_csv)
            write_or_warn(lambda: mlflow.set_tag("analytic_csv_sha256", sha))
        # Pre-states are captured after SB3's initial reset, which happens before training start.
        self._copy_pre_states()

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        if self._rows == len(self._f):
            self._allocate(2 * len(self._f) + 1)
        t = self._rows
        f, f0, terminated, truncated = self._f[t], self._f0[t], self._terminated[t], self._truncated[t]
        for e, shadow in enumerate(self._shadows):
            # The shadow is never reset after construction; its own done flags (e.g. its TimeLimit) are ignored.
            _, _, _, _, info0 = shadow.step(self._zero)
            f0[e] = [info0["darb_components"][c] for c in self._names]
            f[e] = [infos[e]["darb_components"][c] for c in self._names]
            truncated[e] = bool(infos[e].get("TimeLimit.truncated", False))
            terminated[e] = bool(dones[e]) and not truncated[e]
        self._rows += 1
        # DummyVecEnv has already auto-reset finished envs, so this is the next step's pre-state.
        self._copy_pre_states()
        return True

    def _build_log(self) -> TrackerLog:
        """The rows written so far, as views into the buffers (no copy)."""
        rows = self._rows
        return TrackerLog(
            names=list(self._names),
            kinds=list(self._kinds),
            f=self._f[:rows],
            f0=self._f0[:rows],
            terminated=self._terminated[:rows],
            truncated=self._truncated[:rows],
            dt=self._dt,
            timestep0=self._timestep0,
        )

    def _on_rollout_end(self) -> None:
        rows = self._rows
        if self.log_to_mlflow and mlflow.active_run() is not None:
            log = self._build_log()
            t0 = time.perf_counter()
            metrics = self._summary.update(log, rows, rollout_start=self._rollout_start)
            self.summary_times.append((rows, time.perf_counter() - t0))
            step = self.num_timesteps
            write_or_warn(lambda: mlflow.log_metrics(metrics, step=step))
        self._rollout_start = rows

    def _on_training_end(self) -> None:
        self.log = self._build_log()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        save_log(self.log, self.out_path)
        with open(self.out_path.parent / SUMMARY_TIMING, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["rows", "summary_s"])
            writer.writerows(self.summary_times)
        for shadow in self._shadows:
            shadow.close()
        # The sorted series take ~0.3-0.4 GB at pilot length; jobs share RAM, so drop them once training ends.
        self._summary = IncrementalSummary(self._names, self._kinds, self.half_life, self.analytic_ranges)


class LearningCurveEval(BaseCallback):
    """Scores the deterministic policy on fixed episode seeds at set points in training.

    Every arm evaluates on the same seeds with the env's own raw reward (no ``ReweightWrapper``), so curves are
    comparable across reward weightings. Evaluation uses its own env and a frozen copy of the observation
    statistics, and never touches the training env, ``VecNormalize`` or any global RNG, so training is unchanged.

    Points are step 0, each time ``num_timesteps`` crosses a multiple of ``eval_every``, and the end of training
    (always, with ``final_eval_episodes``). Crossings are checked at rollout starts: SB3 runs ``train()`` after a
    rollout's end, so only at the next rollout's start has the policy seen ``num_timesteps`` steps. Each point is
    recorded at the actual step. If a periodic point and the final one share a step, the final one replaces it.
    """

    def __init__(
        self,
        env_id: str,
        out_csv: Path,
        eval_every: int = 40_960,
        eval_episodes: int = 10,
        final_eval_episodes: int | None = None,
        eval_seed_base: int = 1_000_000,
        env_kwargs: Mapping[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> None:
        """Configures the evaluation.

        Args:
            env_id: Gymnasium id of the env to score on (the default-reward env, not the training arm's).
            out_csv: CSV with columns ``step, episode, seed, return``, one row per episode.
            eval_every: Timestep interval between evaluations.
            eval_episodes: Episodes per evaluation point.
            final_eval_episodes: Episodes at the end-of-training point; ``eval_episodes`` when None.
            eval_seed_base: Episode ``i`` is reset with ``eval_seed_base + i``.
            env_kwargs: ``gym.make`` kwargs, matching the training env's.
            log_to_mlflow: Log ``eval/mean_return`` to the active MLflow run at each point.
        """
        super().__init__()
        if eval_every <= 0:
            raise ValueError(f"eval_every must be positive, got {eval_every}")
        self.env_id = env_id
        self.out_csv = Path(out_csv)
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.final_eval_episodes = final_eval_episodes
        self.eval_seed_base = eval_seed_base
        self.env_kwargs = dict(env_kwargs or {})
        self.log_to_mlflow = log_to_mlflow
        self._rows: list[tuple[int, int, int, float]] = []
        self._last_step: int | None = None
        self._env: gym.Env | None = None

    def _init_callback(self) -> None:
        self._env = make_env(self.env_id, **self.env_kwargs)

    def _evaluate(self, n_episodes: int) -> None:
        env = self._env
        assert env is not None
        venv = self.model.get_vec_normalize_env()
        if venv is None:
            raise ValueError("LearningCurveEval needs a VecNormalize-wrapped training env")
        # A snapshot, so later training updates cannot change what this point was scored with.
        obs_rms: Any = copy.deepcopy(venv.obs_rms)
        clip, eps = venv.clip_obs, venv.epsilon
        returns = []
        for i in range(n_episodes):
            seed = self.eval_seed_base + i
            obs, _ = env.reset(seed=seed)
            ret, done = 0.0, False
            while not done:
                z = np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip).astype(np.float32)
                action, _ = self.model.predict(z, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                ret += float(reward)
                done = terminated or truncated
            returns.append(ret)
            self._rows.append((self.num_timesteps, i, seed, ret))
        self._last_step = self.num_timesteps
        self._write()
        if self.log_to_mlflow and mlflow.active_run() is not None:
            mean, step = float(np.mean(returns)), self.num_timesteps
            write_or_warn(lambda: mlflow.log_metric("eval/mean_return", mean, step=step))

    def _write(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_csv, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["step", "episode", "seed", "return"])
            writer.writerows(self._rows)

    def _on_training_start(self) -> None:
        self._rows = []
        self._evaluate(self.eval_episodes)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        last = self._last_step or 0
        if self.num_timesteps // self.eval_every > last // self.eval_every:
            self._evaluate(self.eval_episodes)

    def _on_training_end(self) -> None:
        self._rows = [r for r in self._rows if r[0] != self.num_timesteps]
        self._evaluate(self.eval_episodes if self.final_eval_episodes is None else self.final_eval_episodes)
        if self._env is not None:
            self._env.close()
            self._env = None


class ValueDiagnostics(BaseCallback):
    """Records the value function's explained variance after every PPO update.

    SB3 logs ``train/explained_variance`` at the end of ``train()`` and clears its logger only when it dumps, which
    comes after the next rollout, so the value is still there at the next rollout's start and at training end.
    Nothing here draws from an RNG or touches the model, so training is unchanged.
    """

    def __init__(self, out_csv: Path) -> None:
        """Configures the recorder.

        Args:
            out_csv: CSV with columns ``update, step, explained_variance``; ``update`` is 1-based and ``step`` is
                ``num_timesteps`` after the update's rollout.
        """
        super().__init__()
        self.out_csv = Path(out_csv)
        self._rows: list[tuple[int, int, float]] = []
        self._started = False

    def _record(self) -> None:
        value = self.model.logger.name_to_value["train/explained_variance"]
        self._rows.append((len(self._rows) + 1, self.num_timesteps, float(value)))

    def _on_training_start(self) -> None:
        self._rows = []
        self._started = False

    def _on_rollout_start(self) -> None:
        # No update has run before the first rollout.
        if self._started:
            self._record()
        self._started = True

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        self._record()
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_csv, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["update", "step", "explained_variance"])
            writer.writerows(self._rows)
