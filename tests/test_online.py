"""Tests for the online DARB callback, its warm-up and the weight schedule."""

import dataclasses
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from darb.callbacks import GradientTracker
from darb.online import (
    SCHEDULE_FILE,
    OnlineConfig,
    OnlineWeights,
    WeightSchedule,
    load_schedule,
    recompute_schedule,
    run_warmup,
    save_schedule,
)
from darb.online_rule import RunningStats, target_weights
from darb.tracker_log import TrackerLog, load_log
from darb.training import build_model

ENV = "Hopper-v5"
N_STEPS = 256
PPO_KW: dict[str, Any] = {"n_steps": N_STEPS, "batch_size": 64}
CONFIG = OnlineConfig(warmup_steps=256)


def _model(env_id: str = ENV, weights: Mapping[str, float] | None = None, seed: int = 0, n_envs: int = 1) -> PPO:
    return build_model(env_id, weights, seed, n_envs, {}, PPO_KW)


def _venv(model: PPO) -> VecNormalize:
    venv = model.get_vec_normalize_env()
    assert venv is not None
    return venv


def _train(
    path: Path,
    config: OnlineConfig = CONFIG,
    n_envs: int = 1,
    rollouts: int = 2,
    extra: list[BaseCallback] | None = None,
) -> tuple[PPO, OnlineWeights]:
    model = _model(weights={}, n_envs=n_envs)
    online = OnlineWeights(ENV, 0, path, config)
    model.learn(rollouts * N_STEPS * n_envs, callback=[online, *(extra or [])])
    return model, online


def _assert_schedules_equal(a: WeightSchedule, b: WeightSchedule) -> None:
    assert a.names == b.names
    for field in dataclasses.fields(WeightSchedule):
        if field.name != "names":
            np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name), err_msg=field.name)


def _assert_rms_equal(a: Any, b: Any) -> None:
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.var, b.var)
    assert a.count == b.count


class RewardRecorder(BaseCallback):
    """Records every env's unnormalized reward and components per step."""

    def __init__(self) -> None:
        super().__init__()
        self.rewards: list[np.ndarray] = []
        self.components: list[list[dict[str, float]]] = []

    def _on_step(self) -> bool:
        self.rewards.append(_venv(self.model).get_original_reward())  # ty: ignore[invalid-argument-type]
        self.components.append([info["darb_components"] for info in self.locals["infos"]])
        return True


class KeepDefaultWeights(OnlineWeights):
    """Runs the warm-up and every update but leaves the env's default weights in place."""

    def _apply_weights(self, weights: Mapping[str, float]) -> None:
        pass


def test_warmup_leaves_everything_untouched() -> None:
    model, twin = _model(), _model()
    action = np.full((1, 3), 0.1, dtype=np.float32)
    for m in (model, twin):
        _venv(m).reset()
        for _ in range(5):
            _venv(m).step(action)
    model.policy.set_training_mode(True)
    base: Any = _venv(model).unwrapped
    qpos = base.envs[0].unwrapped.data.qpos.copy()
    py, npy, th = random.getstate(), np.random.get_state(), torch.get_rng_state()

    run_warmup(model, ENV, {}, CONFIG, seed=0)

    assert random.getstate() == py
    after: Any = np.random.get_state()
    assert after[0] == npy[0] and np.array_equal(after[1], npy[1]) and after[2:] == npy[2:]
    assert torch.equal(torch.get_rng_state(), th)
    assert model.policy.training
    for k, v in twin.policy.state_dict().items():
        assert torch.equal(model.policy.state_dict()[k], v), k
    _assert_rms_equal(_venv(model).obs_rms, _venv(twin).obs_rms)
    np.testing.assert_array_equal(base.envs[0].unwrapped.data.qpos, qpos)
    got, want = _venv(model).step(action), _venv(twin).step(action)
    for a, b in zip(got[:3], want[:3], strict=True):
        np.testing.assert_array_equal(a, b)


def test_warmup_is_deterministic_and_depends_on_seed() -> None:
    model = _model()
    a = run_warmup(model, ENV, {}, CONFIG, seed=0)
    np.random.seed(123)
    torch.manual_seed(123)
    b = run_warmup(model, ENV, {}, CONFIG, seed=0)
    c = run_warmup(model, ENV, {}, CONFIG, seed=1)
    for name in ("f_min", "f_max", "max_abs_df"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert not np.array_equal(getattr(a, name), getattr(c, name))


@pytest.mark.parametrize("env_id", [ENV, "Ant-v5"])
def test_forced_default_weights_reproduce_default_arm(tmp_path: Path, env_id: str) -> None:
    plain = _model(env_id, None, seed=3)
    plain.learn(1024)
    forced = _model(env_id, {}, seed=3)
    forced.learn(1024, callback=KeepDefaultWeights(env_id, 3, tmp_path / SCHEDULE_FILE, CONFIG))
    a, b = plain.policy.state_dict(), forced.policy.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    _assert_rms_equal(_venv(plain).obs_rms, _venv(forced).obs_rms)
    _assert_rms_equal(_venv(plain).ret_rms, _venv(forced).ret_rms)


def test_even_weights_used_for_first_rollout_only(tmp_path: Path) -> None:
    rec = RewardRecorder()
    _, online = _train(tmp_path / SCHEDULE_FILE, extra=[rec])
    s = online.schedule
    np.testing.assert_array_equal(s.step, [0, N_STEPS, 2 * N_STEPS])
    shares = s.applied[0] * (s.f_max[0] - s.f_min[0])
    assert shares == pytest.approx(np.full(2, shares.mean()))
    assert not np.allclose(s.applied[0], s.applied[1])
    for t, (reward, comps) in enumerate(zip(rec.rewards, rec.components, strict=True)):
        w = dict(zip(s.names, s.applied[t // N_STEPS], strict=True))
        want = sum(w[n] * comps[0][n] for n in s.names) + comps[0]["survive"]
        assert reward[0] == pytest.approx(want, abs=1e-5), t


@pytest.mark.parametrize("n_envs", [1, 2])
@pytest.mark.parametrize("half_life", [None, 20_000])
def test_schedule_matches_offline_recompute(tmp_path: Path, half_life: int | None, n_envs: int) -> None:
    config = OnlineConfig(smoothing_half_life=half_life, warmup_steps=256)
    path = tmp_path / SCHEDULE_FILE
    _, online = _train(path, config, n_envs, rollouts=4, extra=[GradientTracker(ENV, tmp_path / "tracker.npz")])
    saved = load_schedule(path)
    _assert_schedules_equal(saved, online.schedule)
    assert saved.applied.shape == (5, 2)
    assert np.array_equal(saved.applied[1:], saved.target[1:]) == (half_life is None)
    # The statistics must move during training, else the comparison only checks the start row.
    assert (saved.max_abs_df[-1] > saved.max_abs_df[0]).any()
    log = load_log(tmp_path / "tracker.npz")
    _assert_schedules_equal(recompute_schedule(log, saved, config, N_STEPS), saved)


def test_recompute_rejects_partial_rollouts(tmp_path: Path) -> None:
    _, online = _train(tmp_path / SCHEDULE_FILE, extra=[GradientTracker(ENV, tmp_path / "tracker.npz")])
    with pytest.raises(ValueError, match="rollout"):
        recompute_schedule(load_log(tmp_path / "tracker.npz"), online.schedule, CONFIG, N_STEPS - 1)


def test_all_envs_get_the_same_weights(tmp_path: Path) -> None:
    rec = RewardRecorder()
    _, online = _train(tmp_path / SCHEDULE_FILE, n_envs=2, extra=[rec])
    s = online.schedule
    for t, (reward, comps) in enumerate(zip(rec.rewards, rec.components, strict=True)):
        w = dict(zip(s.names, s.applied[t // N_STEPS], strict=True))
        want = [sum(w[n] * c[n] for n in s.names) + c["survive"] for c in comps]
        assert reward == pytest.approx(want, abs=1e-5), t


def test_schedule_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    s = WeightSchedule(["forward", "ctrl"], np.array([1.0, 1e-3]), np.array([0, 256]), *rng.normal(size=(5, 2, 2)))
    save_schedule(s, tmp_path / SCHEDULE_FILE)
    _assert_schedules_equal(load_schedule(tmp_path / SCHEDULE_FILE), s)


def test_missing_reweight_wrapper_raises(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="ReweightWrapper"):
        _model().learn(N_STEPS, callback=OnlineWeights(ENV, 0, tmp_path / SCHEDULE_FILE, CONFIG))


def test_unknown_rule_rejected() -> None:
    with pytest.raises(ValueError, match="p99"):
        OnlineConfig(rule="p99")


@pytest.mark.parametrize("bad", [{"smoothing_half_life": 0}, {"smoothing_half_life": -1}, {"warmup_steps": 0}])
def test_non_positive_settings_rejected(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        OnlineConfig(**bad)  # ty: ignore[invalid-argument-type]


def test_weights_logged_to_active_mlflow_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logged: dict[int, dict[str, float]] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(mlflow, "log_metrics", lambda metrics, step: logged.update({step: metrics}))
    _, online = _train(tmp_path / SCHEDULE_FILE)
    s = online.schedule
    assert list(logged) == s.step.tolist()
    for row, metrics in enumerate(logged.values()):
        want = {f"online/target/{n}": s.target[row, i] for i, n in enumerate(s.names)}
        want |= {f"online/applied/{n}": s.applied[row, i] for i, n in enumerate(s.names)}
        assert metrics == want


@pytest.mark.parametrize("seed", [0, 1, 2, 6, 7, 9])
def test_recompute_equals_the_live_rule_exactly_with_three_dense_components(seed: int) -> None:
    # sum() over plain floats is compensated in Python 3.12 and over np.float64 it is not, so with three or more
    # components the two paths disagreed in the last place.
    names, kinds = ["a", "b", "c", "s"], ["dense", "dense", "dense", "sparse"]
    rows, n_envs, n = 64, 2, 3
    k_gym = np.array([0.7, 1.3, 0.37])
    rng = np.random.default_rng(seed)
    f = (rng.normal(size=(rows * 4, n_envs, 4)) * rng.uniform(0.1, 10, size=4)).astype(np.float32)
    f[..., 3] = 0.0
    log = TrackerLog(
        names=names,
        kinds=kinds,
        f=f,
        f0=f.copy(),
        terminated=np.zeros(f.shape[:2], dtype=bool),
        truncated=np.zeros(f.shape[:2], dtype=bool),
        dt=0.01,
        timestep0=100,
    )
    live = RunningStats(names, kinds)
    live.f_min, live.f_max, live.max_abs_df = np.full(n, -0.1), np.full(n, 0.1), np.full(n, 0.01)
    start = WeightSchedule(
        names=names[:n],
        k_gym=k_gym,
        step=np.array([0]),
        f_min=live.f_min[None].copy(),
        f_max=live.f_max[None].copy(),
        max_abs_df=live.max_abs_df[None].copy(),
        target=np.ones((1, n)),
        applied=np.ones((1, n)),
    )
    got = recompute_schedule(log, start, OnlineConfig(smoothing_half_life=None), rows)
    for r in range(1, 5):
        for t in range((r - 1) * rows, r * rows):
            live.push(f[t], np.zeros(n_envs, dtype=bool))
        w = target_weights(live, dict(zip(names[:n], k_gym.tolist(), strict=True)))
        want = np.array([w[name] for name in names[:n]])
        np.testing.assert_array_equal(got.target[r], want)
