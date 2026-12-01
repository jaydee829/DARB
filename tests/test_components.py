import gymnasium as gym
import pytest

from darb.components import ComponentRewardWrapper, ReweightWrapper


@pytest.mark.parametrize("env_id", ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"])
def test_components_reconstruct_reward(env_id):
    env = ComponentRewardWrapper(gym.make(env_id))
    env.reset(seed=0)
    for _ in range(200):
        _, _, term, trunc, _ = env.step(env.action_space.sample())  # raises on mismatch
        if term or trunc:
            env.reset()
    assert {s.name for s in env.specs if s.kind == "dense"} >= {"forward", "ctrl"}


def test_components_reconstruct_when_unhealthy_and_not_terminating():
    env = ComponentRewardWrapper(gym.make("Hopper-v5", terminate_when_unhealthy=False))
    env.reset(seed=0)
    for _ in range(300):
        env.step(env.action_space.sample())


def test_actual_env_weights_used():
    env = ComponentRewardWrapper(gym.make("Hopper-v5", ctrl_cost_weight=0.5))
    assert next(s for s in env.specs if s.name == "ctrl").weight == 0.5


def test_hopper_survive_is_sparse_and_only_sparse():
    env = ComponentRewardWrapper(gym.make("Hopper-v5"))
    assert [s.name for s in env.specs if s.kind == "sparse"] == ["survive"]


def test_zero_weight_raises_naming_component():
    with pytest.raises(ValueError, match="ctrl"):
        ComponentRewardWrapper(gym.make("Hopper-v5", ctrl_cost_weight=0.0))


def test_unknown_env_raises_keyerror():
    with pytest.raises(KeyError):
        ComponentRewardWrapper(gym.make("Pendulum-v1"))


def test_reweight_keeps_sparse_at_default():
    base = ComponentRewardWrapper(gym.make("Hopper-v5"))
    env = ReweightWrapper(base, {"forward": 2.0, "ctrl": 1.0})
    env.reset(seed=0)
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(2.0 * f["forward"] + 1.0 * f["ctrl"] + 1.0 * f["survive"])


def test_reweight_rejects_sparse_and_unknown_keys():
    base = ComponentRewardWrapper(gym.make("Hopper-v5"))
    with pytest.raises(KeyError):
        ReweightWrapper(base, {"survive": 2.0})
    with pytest.raises(KeyError):
        ReweightWrapper(base, {"nope": 2.0})
