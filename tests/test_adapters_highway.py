from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  (registers the highway envs)
import pytest

from darb.adapters.highway import HIGHWAY_GATE_KEY, HighwayDarbRewards
from darb.components import ComponentRewardWrapper, ReweightWrapper


def make(**config):
    config = {"normalize_reward": False, **config}
    env = HighwayDarbRewards(gym.make("highway-fast-v0", config=config))
    return ComponentRewardWrapper(env, gate_key=HIGHWAY_GATE_KEY)


def test_components_reconstruct_reward():
    env = make()
    env.reset(seed=0)
    for _ in range(200):
        _, _, term, trunc, _ = env.step(env.action_space.sample())  # raises on mismatch
        if term or trunc:
            env.reset()


def test_actual_env_weights_used():
    env = make(high_speed_reward=0.7)
    assert next(s for s in env.specs if s.name == "high_speed").weight == 0.7
    env.reset(seed=0)
    for _ in range(50):
        env.step(env.action_space.sample())


def test_collision_is_only_sparse():
    assert [s.name for s in make().specs if s.kind == "sparse"] == ["collision"]


def test_normalized_reward_refused():
    with pytest.raises(ValueError, match="normalize_reward"):
        HighwayDarbRewards(gym.make("highway-fast-v0"))


def test_unwrapped_env_raises_clear_error():
    with pytest.raises(ValueError, match="HighwayDarbRewards"):
        ComponentRewardWrapper(gym.make("highway-fast-v0"))


class _GateZero(gym.Wrapper):
    """Forces the on-road gate to 0 and the env reward to match, as an off-road step would."""

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        info[HIGHWAY_GATE_KEY] = 0.0
        return obs, 0.0, term, trunc, info


def test_gate_zero_step_reconstructs_and_reports_ungated_components():
    env = ComponentRewardWrapper(
        _GateZero(HighwayDarbRewards(gym.make("highway-fast-v0", config={"normalize_reward": False}))),
        gate_key=HIGHWAY_GATE_KEY,
    )
    env.reset(seed=0)
    _, r, *_, info = env.step(1)
    assert r == 0.0 and info["darb_gate"] == 0.0
    assert info["darb_components"]["high_speed"] > 0


def test_reweighted_reward_is_gated():
    base = ComponentRewardWrapper(
        _GateZero(HighwayDarbRewards(gym.make("highway-fast-v0", config={"normalize_reward": False}))),
        gate_key=HIGHWAY_GATE_KEY,
    )
    env = ReweightWrapper(base, {"right_lane": 2.0, "high_speed": 3.0})
    env.reset(seed=0)
    _, r, *_ = env.step(1)
    assert r == 0.0


def test_reweight_ungated_step_matches_formula():
    env = ReweightWrapper(make(), {"right_lane": 2.0, "high_speed": 3.0})
    env.reset(seed=0)
    _, r, *_, info = env.step(1)
    f = info["darb_components"]
    assert r == pytest.approx(
        info["darb_gate"] * (2.0 * f["right_lane"] + 3.0 * f["high_speed"] - 1.0 * f["collision"])
    )


def test_default_constructor_resolves_gate_from_registry():
    from darb.adapters import prepare_env

    raw = gym.make("highway-fast-v0", config={"normalize_reward": False})
    env = ComponentRewardWrapper(_GateZero(prepare_env(raw)))
    env.reset(seed=0)
    _, r, *_, info = env.step(1)
    assert r == 0.0 and info["darb_gate"] == 0.0


def test_missing_gate_key_error_names_key():
    env = ComponentRewardWrapper(gym.make("Hopper-v5"), gate_key="nope")
    env.reset(seed=0)
    with pytest.raises(KeyError, match="nope"):
        env.step(env.action_space.sample())


def test_prepare_env_cartpole_relaxes_thresholds():
    from darb.adapters import prepare_env
    from darb.adapters.cartpole import CartpoleDarbRewards

    env = prepare_env(gym.make("CartPole-v1"))
    assert isinstance(env, CartpoleDarbRewards)
    u: Any = env.unwrapped
    assert u.x_threshold == 3.0
    assert prepare_env(env) is env


def test_prepare_env_hopper_is_noop():
    from darb.adapters import prepare_env

    env = gym.make("Hopper-v5")
    assert prepare_env(env) is env


def test_highway_bounds():
    assert {s.name: s.bounds for s in make().specs} == {
        "collision": (0.0, 1.0),
        "right_lane": (0.0, 1.0),
        "high_speed": (0.0, 1.0),
    }
