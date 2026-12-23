"""Online DARB during PPO training: warm-up, per-rollout weight updates and the saved weight schedule.

Only observed components (``info["darb_components"]``) and the env's default weights are read, never an analytic
bound, so the arm works on any env with a component adapter.
"""

from __future__ import annotations

import random
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

import mlflow
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from darb.balancing import calculate_c_gain, calculate_gain, calculate_weights
from darb.components import ComponentSpec, ReweightWrapper
from darb.online_rule import RunningStats, even_weights, smoothing_factor, step_towards, target_weights
from darb.tracker_log import TrackerLog, consecutive_abs_df, sparse_event_mask
from darb.tracking import write_or_warn
from darb.training import component_env, make_env

SCHEDULE_FILE = "weight_schedule.npz"
RULE = "consecutive_running_max_observed_range"


@dataclass(frozen=True)
class OnlineConfig:
    """Constants of the online rule.

    Attributes:
        smoothing_half_life: Half-life in env steps of the average over applied weights; None applies each target
            in full.
        warmup_steps: Steps of the untrained policy taken before training.
        warmup_seed_base: The warm-up env and action noise are seeded with ``warmup_seed_base + seed``.
        rule: Name of the weight rule, recorded with the run; only ``RULE`` is implemented.
    """

    smoothing_half_life: int | None = None
    warmup_steps: int = 2048
    warmup_seed_base: int = 2_000_000
    rule: str = RULE

    def __post_init__(self) -> None:
        """Rejects an unknown rule and non-positive step counts."""
        if self.rule != RULE:
            raise ValueError(f"unknown online rule {self.rule!r}; only {RULE!r} is implemented")
        if self.smoothing_half_life is not None and self.smoothing_half_life <= 0:
            raise ValueError(f"smoothing_half_life must be positive or None, got {self.smoothing_half_life}")
        if self.warmup_steps <= 0:
            raise ValueError(f"warmup_steps must be positive, got {self.warmup_steps}")


@dataclass
class WeightSchedule:
    """Weights and running statistics of one run, one row per setting of the weights (``U = updates + 1``).

    Row 0 is the start: step 0, warm-up statistics, even weights. The last row is computed after the last rollout,
    so no training step used it.

    Attributes:
        names: Dense component names.
        k_gym: The env's default weight per dense component, shape ``(n,)``.
        step: Training steps at which the row's weights took effect, shape ``(U,)``.
        f_min: Running minimum per component, shape ``(U, n)``.
        f_max: Running maximum per component, shape ``(U, n)``.
        max_abs_df: Running largest per-step change per component, shape ``(U, n)``.
        target: Weights the rule asks for, shape ``(U, n)``; the even weights in row 0.
        applied: Weights in force from ``step`` on, shape ``(U, n)``; the even weights in row 0.
    """

    names: list[str]
    k_gym: np.ndarray
    step: np.ndarray
    f_min: np.ndarray
    f_max: np.ndarray
    max_abs_df: np.ndarray
    target: np.ndarray
    applied: np.ndarray


def save_schedule(schedule: WeightSchedule, path: Path) -> None:
    """Writes ``schedule`` to a compressed npz file."""
    arrays: dict[str, Any] = {f.name: np.asarray(getattr(schedule, f.name)) for f in fields(schedule)}
    np.savez_compressed(path, **arrays)


def load_schedule(path: Path) -> WeightSchedule:
    """Reads a schedule written by ``save_schedule``."""
    with np.load(path) as z:
        arrays = {f.name: z[f.name] for f in fields(WeightSchedule) if f.name != "names"}
        return WeightSchedule(names=[str(n) for n in z["names"]], **arrays)


@contextmanager
def _preserved_rng() -> Generator[None]:
    """Restores the global python, numpy and torch (CPU) generators on exit."""
    py, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)


def _component_row(infos: Sequence[Mapping[str, Any]], names: Sequence[str]) -> np.ndarray:
    return np.array([[info["darb_components"][n] for n in names] for info in infos])


def run_warmup(model: PPO, env_id: str, env_kwargs: Mapping[str, Any], config: OnlineConfig, seed: int) -> RunningStats:
    """Runs the untrained policy with sampled actions in a separate env and returns its component statistics.

    The global RNGs, the policy, the training env and its normalization are left exactly as they were, so a run
    stays paired with one that has no warm-up.

    Args:
        model: Model whose policy acts; not trained here.
        env_id: Gymnasium id of the training env.
        env_kwargs: ``gym.make`` kwargs, matching the training env's.
        config: Warm-up length and seed base.
        seed: Training seed.

    Returns:
        Statistics over ``config.warmup_steps`` steps.
    """
    training_mode = model.policy.training
    warmup_seed = config.warmup_seed_base + seed
    with _preserved_rng():
        env = make_env(env_id, **env_kwargs)
        venv = VecNormalize(DummyVecEnv([lambda: env]), norm_reward=False)
        try:
            specs = component_env(env).specs
            names = [s.name for s in specs]
            stats = RunningStats(names, [s.kind for s in specs])
            torch.manual_seed(warmup_seed)
            venv.seed(warmup_seed)
            obs = venv.reset()
            for _ in range(config.warmup_steps):
                action, _ = model.predict(cast(np.ndarray, obs), deterministic=False)
                obs, _, dones, infos = venv.step(action)
                stats.push(_component_row(infos, names), dones)
        finally:
            venv.close()
            model.policy.set_training_mode(training_mode)
    return stats


class OnlineWeights(BaseCallback):
    """Sets every training env's dense weights from observed statistics after each rollout.

    A warm-up before training gives the even starting weights and seeds the running statistics. SB3 ends a rollout
    after its returns are computed and before the policy update, so weights set there first affect the next rollout
    and rewards already in the buffer keep the weights they were collected under.

    Attributes:
        schedule: The run's ``WeightSchedule``, set at the end of training.
    """

    schedule: WeightSchedule

    def __init__(
        self,
        env_id: str,
        seed: int,
        out_path: Path,
        config: OnlineConfig,
        env_kwargs: Mapping[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> None:
        """Configures the updates.

        Args:
            env_id: Gymnasium id of the training env; the warm-up env is built from it.
            seed: Training seed.
            out_path: Where the schedule (``.npz``) is written at the end of training.
            config: Rule constants.
            env_kwargs: ``gym.make`` kwargs, matching the training env's.
            log_to_mlflow: Log target and applied weights to the active MLflow run whenever they are set.
        """
        super().__init__()
        self.env_id = env_id
        self.seed = seed
        self.out_path = Path(out_path)
        self.config = config
        self.env_kwargs = dict(env_kwargs or {})
        self.log_to_mlflow = log_to_mlflow

    def _init_callback(self) -> None:
        if not all(self.training_env.env_is_wrapped(ReweightWrapper)):
            raise TypeError("OnlineWeights needs a ReweightWrapper in every training env; build them with weights={}")

    def _on_training_start(self) -> None:
        assert isinstance(self.model, PPO)
        specs: list[ComponentSpec] = self.training_env.get_attr("specs", 0)[0]
        self._names = [s.name for s in specs]
        self._k_gym = {s.name: s.weight for s in specs if s.kind == "dense"}
        self._stats = RunningStats(self._names, [s.kind for s in specs])
        self._stats.continue_from(run_warmup(self.model, self.env_id, self.env_kwargs, self.config, self.seed))
        self._factor = smoothing_factor(
            self.model.n_steps * self.training_env.num_envs, self.config.smoothing_half_life
        )
        self._rows: dict[str, list[Any]] = {
            name: [] for name in ("step", "f_min", "f_max", "max_abs_df", "target", "applied")
        }
        even = even_weights(self._stats, self._k_gym)
        self._set(even, even)

    def _set(self, target: dict[str, float], applied: dict[str, float]) -> None:
        """Applies ``applied`` and records the row."""
        self._apply_weights(applied)
        self._applied = applied
        step, dense = self.num_timesteps, self._stats.dense
        row = {
            "step": step,
            "f_min": self._stats.f_min,
            "f_max": self._stats.f_max,
            "max_abs_df": self._stats.max_abs_df,
            "target": [target[n] for n in dense],
            "applied": [applied[n] for n in dense],
        }
        for name, value in row.items():
            self._rows[name].append(value)
        if self.log_to_mlflow and mlflow.active_run() is not None:
            metrics = {f"online/target/{n}": target[n] for n in dense}
            metrics |= {f"online/applied/{n}": applied[n] for n in dense}
            write_or_warn(lambda: mlflow.log_metrics(metrics, step=step))

    def _apply_weights(self, weights: Mapping[str, float]) -> None:
        """Gives every training env the same dense weights."""
        self.training_env.env_method("set_weights", weights)

    def _on_step(self) -> bool:
        self._stats.push(_component_row(self.locals["infos"], self._names), self.locals["dones"])
        return True

    def _on_rollout_end(self) -> None:
        target = target_weights(self._stats, self._k_gym)
        self._set(target, step_towards(self._applied, target, self._factor))

    def _on_training_end(self) -> None:
        dense = self._stats.dense
        self.schedule = WeightSchedule(
            names=list(dense),
            k_gym=np.array([self._k_gym[n] for n in dense]),
            **{name: np.array(values) for name, values in self._rows.items()},
        )
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        save_schedule(self.schedule, self.out_path)


def recompute_schedule(
    log: TrackerLog, start: WeightSchedule, config: OnlineConfig, rollout_rows: int
) -> WeightSchedule:
    """Recomputes a run's schedule from its tracker log and its start row.

    Statistics come from the vectorized ``darb.tracker_log`` functions rather than ``RunningStats``, so equality
    with the saved schedule checks the live path.

    Args:
        log: The run's tracker log.
        start: Schedule whose ``names``, ``k_gym`` and row 0 (warm-up statistics, even weights) are used.
        config: The run's rule constants.
        rollout_rows: Vectorized steps per rollout (PPO's ``n_steps``).

    Returns:
        The schedule, equal bit for bit to the one the run saved.

    Raises:
        ValueError: If the log's dense components differ from ``start``'s or it is not a whole number of rollouts.
    """
    cols = [i for i, k in enumerate(log.kinds) if k == "dense"]
    names = [log.names[i] for i in cols]
    if names != start.names:
        raise ValueError(f"log has dense components {names}, the schedule has {start.names}")
    rows, n_envs = log.f.shape[:2]
    if rows % rollout_rows:
        raise ValueError(f"{rows} log rows are not a whole number of {rollout_rows}-row rollouts")

    change = consecutive_abs_df(log)
    change[sparse_event_mask(log)] = np.nan
    # Excluded steps become 0, the smallest possible change, so they never set the maximum.
    per_row = np.where(np.isnan(change), 0.0, change)[..., cols].max(axis=1)
    f = log.f[..., cols].astype(np.float64)
    ends = np.arange(0, rows + 1, rollout_rows)
    # The start row goes first, so index e of each running array covers the warm-up and log rows [0, e).
    f_min = np.minimum.accumulate(np.vstack([start.f_min[:1], f.min(axis=1)]))[ends]
    f_max = np.maximum.accumulate(np.vstack([start.f_max[:1], f.max(axis=1)]))[ends]
    max_abs_df = np.maximum.accumulate(np.vstack([start.max_abs_df[:1], per_row]))[ends]

    factor = smoothing_factor(rollout_rows * n_envs, config.smoothing_half_life)
    target, applied = [start.target[0]], [start.applied[0]]
    for lo, hi, df in zip(f_min[1:], f_max[1:], max_abs_df[1:], strict=True):
        span = hi - lo
        # Plain floats, as the live rule passes: sum() is compensated only for them, so np.float64 inputs would
        # differ in the last place once three or more components are dense.
        w = calculate_weights(
            {n: [0.0, r] for n, r in zip(names, span.tolist(), strict=True)},
            dict(zip(names, df.tolist(), strict=True)),
        )
        total = sum((start.k_gym * span).tolist())
        k = calculate_gain(total, calculate_c_gain(w))
        t = np.array([k[n] for n in names]) / span
        target.append(t)
        applied.append(t if config.smoothing_half_life is None else applied[-1] + factor * (t - applied[-1]))
    return WeightSchedule(
        names=names,
        k_gym=start.k_gym,
        step=log.timestep0 + ends * n_envs,
        f_min=f_min,
        f_max=f_max,
        max_abs_df=max_abs_df,
        target=np.array(target),
        applied=np.array(applied),
    )
