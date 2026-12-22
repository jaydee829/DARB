import csv
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient
from mujoco import mj_getState, mj_setState, mj_stateSize, mjtState  # ty: ignore[missing-module-member]
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from darb.analytic.tightness import _OneStep
from darb.callbacks import VALUE_DIAGNOSTICS, GradientTracker, LearningCurveEval, ValueDiagnostics
from darb.provenance import _sha256
from darb.tracker_log import analytic_reference, consecutive_abs_df, load_log, summarize
from darb.tracking import get_or_create_experiment, tracking_uri
from darb.training import build_model, load_policy, make_env, train_ppo

ENV = "Hopper-v5"
PPO_KW: dict[str, Any] = {"n_steps": 64, "batch_size": 64}
STEPS = 256
N_ENVS = 2
ANALYTIC_CSV = Path(__file__).resolve().parents[1] / "studies/analytic_gradients/results/analytic_bounds.csv"
STATE_SPEC = mjtState.mjSTATE_INTEGRATION


@pytest.fixture
def store(tmp_path):
    """Points MLflow at a throwaway store and restores the global state afterwards."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri(tmp_path / "mlflow"))
    yield tmp_path / "mlflow"
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(previous)


class ZeroAction(gym.ActionWrapper):
    def action(self, action):
        return np.zeros_like(action)


class StateRecorder(BaseCallback):
    """Records each training env's state after every step (i.e. the next row's pre-step state).

    Placed after the tracker in the callback list, so it sees the same post-auto-reset state the tracker stores.
    """

    def __init__(self) -> None:
        super().__init__()
        self.states: list[list[np.ndarray]] = []
        self.qpos_qvel: list[list[tuple[np.ndarray, np.ndarray]]] = []

    def _record(self) -> None:
        base: Any = self.training_env.unwrapped
        envs = base.envs
        full, pv = [], []
        for env in envs:
            u = env.unwrapped
            s = np.empty(mj_stateSize(u.model, STATE_SPEC))
            mj_getState(u.model, u.data, s, STATE_SPEC)
            full.append(s)
            pv.append((u.data.qpos.copy(), u.data.qvel.copy()))
        self.states.append(full)
        self.qpos_qvel.append(pv)

    def _on_training_start(self) -> None:
        self._record()

    def _on_step(self) -> bool:
        self._record()
        return True


def _learn(venv, callbacks, seed: int = 0) -> PPO:
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **PPO_KW)
    model.learn(total_timesteps=STEPS, callback=callbacks)
    return model


def test_tracker_is_passive(tmp_path):
    a = train_ppo(ENV, None, seed=3, total_timesteps=STEPS, out_dir=tmp_path / "a", n_envs=N_ENVS, ppo_kwargs=PPO_KW)
    tracker = GradientTracker(ENV, tmp_path / "log.npz")
    b = train_ppo(
        ENV,
        None,
        seed=3,
        total_timesteps=STEPS,
        out_dir=tmp_path / "b",
        n_envs=N_ENVS,
        ppo_kwargs=PPO_KW,
        callbacks=[tracker],
    )
    pa = PPO.load(a / "model.zip", device="cpu").policy.state_dict()
    pb = PPO.load(b / "model.zip", device="cpu").policy.state_dict()
    assert pa.keys() == pb.keys()
    for k in pa:
        assert torch.equal(pa[k], pb[k]), k
    na = VecNormalize.load(str(a / "vecnormalize.pkl"), DummyVecEnv([lambda: make_env(ENV)]))
    nb = VecNormalize.load(str(b / "vecnormalize.pkl"), DummyVecEnv([lambda: make_env(ENV)]))
    ra: Any = na.obs_rms
    rb: Any = nb.obs_rms
    np.testing.assert_array_equal(ra.mean, rb.mean)
    np.testing.assert_array_equal(ra.var, rb.var)
    assert tracker.log.f.shape == (STEPS // N_ENVS, N_ENVS, 3)


# Ant v5 reads body xpos (a derived quantity that lags qpos) before stepping, so a state-only copy fails there.
@pytest.mark.parametrize("env_id", [ENV, "Ant-v5"])
def test_shadow_matches_zero_action_step(tmp_path, env_id):
    # A short time limit puts auto-resets inside the run, so post-reset pre-states are covered too.
    kw: dict[str, Any] = {"max_episode_steps": 20}
    venv = DummyVecEnv([lambda: ZeroAction(make_env(env_id, **kw)) for _ in range(N_ENVS)])
    tracker = GradientTracker(env_id, tmp_path / "log.npz", env_kwargs=kw)
    _learn(venv, [tracker])
    log = tracker.log
    assert log.f.shape[0] == STEPS // N_ENVS
    assert log.truncated.any()
    np.testing.assert_array_equal(log.f0, log.f)


def test_shadow_close_to_spec1_one_step(tmp_path):
    venv = DummyVecEnv([lambda: make_env(ENV) for _ in range(N_ENVS)])
    tracker = GradientTracker(ENV, tmp_path / "log.npz")
    recorder = StateRecorder()
    _learn(venv, [tracker, recorder])
    log = tracker.log
    dense = [i for i, k in enumerate(log.kinds) if k == "dense"]
    oracle = _OneStep(ENV, [log.names[i] for i in dense])
    zero = np.zeros(oracle.u.action_space.shape, dtype=np.float32)
    rows = np.linspace(0, log.f.shape[0] - 1, 20).astype(int)
    for t in rows:
        e = t % N_ENVS
        ref = oracle.f(recorder.qpos_qvel[t][e], zero)
        got = log.f0[t, e, dense]
        np.testing.assert_allclose(got, [ref[log.names[i]] for i in dense], atol=1e-6, rtol=0)


def test_shadow_pre_state_after_reset(tmp_path):
    kw: dict[str, Any] = {"max_episode_steps": 10}
    venv = DummyVecEnv([lambda: make_env(ENV, **kw) for _ in range(N_ENVS)])
    tracker = GradientTracker(ENV, tmp_path / "log.npz", env_kwargs=kw)
    recorder = StateRecorder()
    _learn(venv, [tracker, recorder])
    log = tracker.log
    ends = np.argwhere(log.truncated[:-1])
    assert len(ends) > 0
    fresh = make_env(ENV)
    fresh.reset(seed=0)
    u: Any = fresh.unwrapped
    space: Any = fresh.action_space
    zero = np.zeros(space.shape, dtype=space.dtype)
    dcon = consecutive_abs_df(log)
    for t, e in ends:
        assert np.isnan(dcon[t + 1, e]).all()
        # The state recorded at the end of row t is the pre-state of row t + 1: the post-reset state.
        mj_setState(u.model, u.data, recorder.states[t + 1][e], STATE_SPEC)
        assert u.data.time == 0.0
        _, _, _, _, info = fresh.step(zero)
        want = np.array([info["darb_components"][n] for n in log.names], dtype=np.float32)
        np.testing.assert_array_equal(log.f0[t + 1, e], want)


def test_tracker_log_saved_and_replay_equals_live(tmp_path, store):
    exp = get_or_create_experiment("tracker_test", store)
    out = tmp_path / "log.npz"
    tracker = GradientTracker(ENV, out, half_life=50, analytic_csv=ANALYTIC_CSV)
    with mlflow.start_run(experiment_id=exp) as run:
        train_ppo(
            ENV,
            None,
            seed=0,
            total_timesteps=STEPS,
            out_dir=tmp_path / "run",
            n_envs=N_ENVS,
            ppo_kwargs=PPO_KW,
            callbacks=[tracker],
        )
    log = load_log(out)
    T = log.f.shape[0]
    assert T == STEPS // N_ENVS
    ranges = {c: v["range"] for c, v in analytic_reference(ANALYTIC_CSV, ENV).items()}
    want = summarize(log, upto=T, half_life=50, analytic_ranges=ranges, rollout_start=T - PPO_KW["n_steps"])
    client = MlflowClient()
    got_run = client.get_run(run.info.run_id)
    assert got_run.data.tags["analytic_csv_sha256"] == _sha256(ANALYTIC_CSV)
    for key, value in want.items():
        hist = client.get_metric_history(run.info.run_id, key)
        last = max(hist, key=lambda m: m.step)
        assert last.step == STEPS
        assert (math.isnan(value) and math.isnan(last.value)) or last.value == value, key


def test_tracker_rejects_mismatched_model(tmp_path):
    venv = DummyVecEnv([lambda: make_env("Walker2d-v5")])
    tracker = GradientTracker(ENV, tmp_path / "log.npz")
    with pytest.raises(ValueError):
        fake: Any = SimpleNamespace(get_env=lambda: venv, logger=None)
        tracker.init_callback(fake)


def test_tracker_rejects_non_dummy_vec_env(tmp_path):
    tracker = GradientTracker(ENV, tmp_path / "log.npz")
    fake: Any = SimpleNamespace(get_env=lambda: SimpleNamespace(unwrapped=object()), logger=None)
    with pytest.raises(TypeError):
        tracker.init_callback(fake)


def _read_curve(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_eval_is_passive(tmp_path):
    a = train_ppo(ENV, None, seed=3, total_timesteps=STEPS, out_dir=tmp_path / "a", n_envs=N_ENVS, ppo_kwargs=PPO_KW)
    cbs = [
        GradientTracker(ENV, tmp_path / "log.npz"),
        LearningCurveEval(ENV, tmp_path / "curve.csv", eval_every=128, eval_episodes=1),
    ]
    b = train_ppo(
        ENV, None, seed=3, total_timesteps=STEPS, out_dir=tmp_path / "b", n_envs=N_ENVS, ppo_kwargs=PPO_KW,
        callbacks=cbs,
    )  # fmt: skip
    pa = PPO.load(a / "model.zip", device="cpu").policy.state_dict()
    pb = PPO.load(b / "model.zip", device="cpu").policy.state_dict()
    assert pa.keys() == pb.keys()
    for k in pa:
        assert torch.equal(pa[k], pb[k]), k
    na = VecNormalize.load(str(a / "vecnormalize.pkl"), DummyVecEnv([lambda: make_env(ENV)]))
    nb = VecNormalize.load(str(b / "vecnormalize.pkl"), DummyVecEnv([lambda: make_env(ENV)]))
    ra: Any = na.obs_rms
    rb: Any = nb.obs_rms
    np.testing.assert_array_equal(ra.mean, rb.mean)
    np.testing.assert_array_equal(ra.var, rb.var)


def test_eval_points_include_zero_and_end(tmp_path):
    csv_path = tmp_path / "curve.csv"
    train_ppo(
        ENV, None, seed=0, total_timesteps=STEPS, out_dir=tmp_path / "r", n_envs=N_ENVS, ppo_kwargs=PPO_KW,
        callbacks=[LearningCurveEval(ENV, csv_path, eval_every=128, eval_episodes=2)],
    )  # fmt: skip
    rows = _read_curve(csv_path)
    assert set(rows[0]) == {"step", "episode", "seed", "return"}
    steps = [int(r["step"]) for r in rows]
    assert sorted(set(steps)) == [0, 128, 256]
    assert all(steps.count(s) == 2 for s in set(steps))


def test_final_point_uses_final_eval_episodes_on_aligned_budget(tmp_path):
    csv_path = tmp_path / "curve.csv"
    train_ppo(
        ENV, None, seed=0, total_timesteps=STEPS, out_dir=tmp_path / "r", n_envs=N_ENVS, ppo_kwargs=PPO_KW,
        callbacks=[LearningCurveEval(ENV, csv_path, eval_every=128, eval_episodes=1, final_eval_episodes=3)],
    )  # fmt: skip
    steps = [int(r["step"]) for r in _read_curve(csv_path)]
    assert steps == [0, 128, STEPS, STEPS, STEPS]


def _score_saved(run_dir: Path, seeds: list[int]) -> list[float]:
    policy = load_policy(run_dir, deterministic=True)
    env = make_env(ENV)
    out = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            ret += float(r)
            done = term or trunc
        out.append(ret)
    return out


def test_final_point_scores_the_saved_model(tmp_path):
    csv_path = tmp_path / "curve.csv"
    run_dir = train_ppo(
        ENV, None, seed=0, total_timesteps=STEPS, out_dir=tmp_path / "r", n_envs=N_ENVS, ppo_kwargs=PPO_KW,
        callbacks=[LearningCurveEval(ENV, csv_path, eval_every=128, eval_episodes=1, final_eval_episodes=3)],
    )  # fmt: skip
    final = [r for r in _read_curve(csv_path) if int(r["step"]) == STEPS]
    want = _score_saved(run_dir, [int(r["seed"]) for r in final])
    assert [float(r["return"]) for r in final] == pytest.approx(want, rel=1e-9)


def test_eval_rejects_non_positive_interval(tmp_path):
    with pytest.raises(ValueError):
        LearningCurveEval(ENV, tmp_path / "c.csv", eval_every=0)


def test_eval_seeds_shared_across_arms(tmp_path):
    curves = []
    for name, w in (("a", {"forward": 1.0, "ctrl": 1.0}), ("b", {"forward": 9.0, "ctrl": 0.1})):
        path = tmp_path / f"{name}.csv"
        train_ppo(
            ENV, w, seed=0, total_timesteps=128, out_dir=tmp_path / name, n_envs=N_ENVS, ppo_kwargs=PPO_KW,
            callbacks=[LearningCurveEval(ENV, path, eval_every=128, eval_episodes=2, eval_seed_base=500)],
        )  # fmt: skip
        curves.append([r for r in _read_curve(path) if r["step"] == "0"])
    a, b = curves
    assert [r["seed"] for r in a] == [r["seed"] for r in b] == ["500", "501"]
    assert [r["return"] for r in a] == [r["return"] for r in b]


def test_eval_scores_raw_reward(tmp_path):
    path = tmp_path / "curve.csv"
    train_ppo(
        ENV, {"forward": 9.0, "ctrl": 0.1}, seed=0, total_timesteps=128, out_dir=tmp_path / "r", n_envs=N_ENVS,
        ppo_kwargs=PPO_KW,
        callbacks=[LearningCurveEval(ENV, path, eval_every=10_000, eval_episodes=2, eval_seed_base=700)],
    )  # fmt: skip
    step0 = [r for r in _read_curve(path) if r["step"] == "0"]
    # Step-0 policy and obs stats are those of a fresh model: rebuild them with the same seed and no updates.
    venv = VecNormalize(
        DummyVecEnv([lambda: make_env(ENV, {"forward": 9.0, "ctrl": 0.1}) for _ in range(N_ENVS)]),
        norm_obs=True,
        norm_reward=True,
    )
    venv.seed(0)
    model = PPO("MlpPolicy", venv, seed=0, device="cpu", verbose=0, **PPO_KW)
    venv.reset()
    obs_rms: Any = venv.obs_rms
    env = make_env(ENV)
    for i, row in enumerate(step0):
        obs, _ = env.reset(seed=700 + i)
        ret, done = 0.0, False
        while not done:
            z = np.clip(
                (obs - obs_rms.mean) / np.sqrt(obs_rms.var + venv.epsilon), -venv.clip_obs, venv.clip_obs
            ).astype(np.float32)
            action, _ = model.predict(z, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ret += float(r)
            done = term or trunc
        assert float(row["return"]) == pytest.approx(ret, rel=1e-9)


def _locked_for(n_failures: float, real: Any) -> Any:
    calls = {"n": 0}

    def write(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= n_failures:
            raise mlflow.exceptions.MlflowException("(sqlite3.OperationalError) database is locked")
        return real(*args, **kwargs)

    return write


def _tracked_eval_run(tmp_path: Path, store: Path) -> str:
    exp = get_or_create_experiment("lock_test", store)
    cbs = [
        GradientTracker(ENV, tmp_path / "log.npz", analytic_csv=ANALYTIC_CSV),
        LearningCurveEval(ENV, tmp_path / "curve.csv", eval_every=128, eval_episodes=1),
    ]
    with mlflow.start_run(experiment_id=exp) as run:
        train_ppo(
            ENV, None, seed=0, total_timesteps=STEPS, out_dir=tmp_path / "r", n_envs=N_ENVS, ppo_kwargs=PPO_KW,
            callbacks=cbs,
        )  # fmt: skip
    return run.info.run_id


def test_callback_mlflow_writes_retry_when_locked(tmp_path, store, monkeypatch):
    monkeypatch.setattr("darb.tracking._LOCK_BACKOFF_S", 0.0)
    monkeypatch.setattr(mlflow, "log_metric", _locked_for(2, mlflow.log_metric))
    monkeypatch.setattr(mlflow, "log_metrics", _locked_for(2, mlflow.log_metrics))
    monkeypatch.setattr(mlflow, "set_tag", _locked_for(2, mlflow.set_tag))
    run_id = _tracked_eval_run(tmp_path, store)
    run = MlflowClient().get_run(run_id)
    assert run.data.tags["analytic_csv_sha256"] == _sha256(ANALYTIC_CSV)
    assert [m.step for m in MlflowClient().get_metric_history(run_id, "eval/mean_return")] == [0, 128, STEPS]
    assert "tracker/consecutive/all/max/forward" in run.data.metrics


def test_callback_mlflow_failure_warns_and_training_continues(tmp_path, store, monkeypatch):
    monkeypatch.setattr("darb.tracking._LOCK_BACKOFF_S", 0.0)
    for name in ("log_metric", "log_metrics", "set_tag"):
        monkeypatch.setattr(mlflow, name, _locked_for(math.inf, getattr(mlflow, name)))
    with pytest.warns(RuntimeWarning, match="MLflow write failed"):
        _tracked_eval_run(tmp_path, store)
    assert (tmp_path / "log.npz").exists()
    assert sorted({int(r["step"]) for r in _read_curve(tmp_path / "curve.csv")}) == [0, 128, STEPS]


class _SmallBufferTracker(GradientTracker):
    """Starts with a one-row buffer, so every later row exercises the growth path."""

    def _on_training_start(self) -> None:
        super()._on_training_start()
        self._allocate(1)


def test_tracker_buffers_preallocated_from_budget_and_grow_exactly(tmp_path):
    venv_a = DummyVecEnv([lambda: make_env(ENV) for _ in range(N_ENVS)])
    venv_b = DummyVecEnv([lambda: make_env(ENV) for _ in range(N_ENVS)])
    full = GradientTracker(ENV, tmp_path / "a.npz")
    small = _SmallBufferTracker(ENV, tmp_path / "b.npz")
    _learn(venv_a, [full])
    _learn(venv_b, [small])
    assert full._f.shape[0] == STEPS // N_ENVS + PPO_KW["n_steps"]
    assert full.log.f.base is full._f
    a, b = load_log(tmp_path / "a.npz"), load_log(tmp_path / "b.npz")
    assert a.f.shape[0] == b.f.shape[0] == STEPS // N_ENVS
    for name in ("f", "f0", "terminated", "truncated"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def _fresh_model(seed: int = 0) -> PPO:
    return build_model(ENV, None, seed, N_ENVS, {}, PPO_KW)


def test_value_diagnostics_has_every_update(tmp_path):
    model = _fresh_model()
    captured: list[float] = []
    train = model.train

    def train_and_capture() -> None:
        train()
        captured.append(float(model.logger.name_to_value["train/explained_variance"]))

    model.train = train_and_capture  # type: ignore[method-assign]
    rollout = PPO_KW["n_steps"] * N_ENVS
    model.learn(3 * rollout, callback=ValueDiagnostics(tmp_path / VALUE_DIAGNOSTICS))
    df = pd.read_csv(tmp_path / VALUE_DIAGNOSTICS)
    assert list(df.columns) == ["update", "step", "explained_variance"]
    assert df["update"].tolist() == [1, 2, 3]
    assert df["step"].tolist() == [rollout, 2 * rollout, 3 * rollout]
    np.testing.assert_array_equal(df["explained_variance"].to_numpy(), np.array(captured))


def test_value_diagnostics_is_passive(tmp_path):
    plain = _fresh_model()
    plain.learn(STEPS)
    watched = _fresh_model()
    watched.learn(STEPS, callback=ValueDiagnostics(tmp_path / VALUE_DIAGNOSTICS))
    pa, pb = plain.policy.state_dict(), watched.policy.state_dict()
    for k in pa:
        assert torch.equal(pa[k], pb[k]), k
