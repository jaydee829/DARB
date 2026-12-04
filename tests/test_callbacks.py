import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import mlflow
import numpy as np
import pytest
import torch
from mlflow.tracking import MlflowClient
from mujoco import mj_getState, mj_setState, mj_stateSize, mjtState  # ty: ignore[missing-module-member]
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from darb.analytic.tightness import _OneStep
from darb.callbacks import GradientTracker
from darb.provenance import _sha256
from darb.tracker_log import analytic_reference, consecutive_abs_df, load_log, summarize
from darb.tracking import get_or_create_experiment, tracking_uri
from darb.training import make_env, train_ppo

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
