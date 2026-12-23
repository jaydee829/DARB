import gymnasium as gym
import numpy as np
import pytest

from darb.components import ComponentMismatchError, ComponentRewardWrapper, ComponentSpec, ReweightWrapper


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
    # healthy_reward=3.0 differs from the equal arm's 1.0, so overwriting sparse weights to 1.0 would be caught.
    base = ComponentRewardWrapper(gym.make("Hopper-v5", healthy_reward=3.0))
    assert next(s for s in base.specs if s.name == "survive").weight == 3.0
    env = ReweightWrapper(base, {"forward": 1.0, "ctrl": 1.0})
    env.reset(seed=0)
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(f["forward"] + f["ctrl"] + 3.0 * f["survive"])


def test_reweight_rejects_sparse_and_unknown_keys():
    base = ComponentRewardWrapper(gym.make("Hopper-v5"))
    with pytest.raises(KeyError):
        ReweightWrapper(base, {"survive": 2.0})
    with pytest.raises(KeyError):
        ReweightWrapper(base, {"nope": 2.0})


def _bounds(env_id, **kw):
    return {s.name: s.bounds for s in ComponentRewardWrapper(gym.make(env_id, **kw)).specs}


def test_hopper_ctrl_bounds_from_action_space():
    b = _bounds("Hopper-v5")
    assert b["ctrl"] == pytest.approx((-3.0, 0.0))  # 3 actuators in [-1, 1]
    assert b["forward"] is None
    assert b["survive"] == (0.0, 1.0)


def test_ant_contact_bounds_follow_force_clip():
    # The cost sums all 14 rows of cfrc_ext, but row 0 is the world body, which is always 0; 13 bodies x 6 = 78 entries.
    assert _bounds("Ant-v5")["contact"] == pytest.approx((-78.0, 0.0))
    assert _bounds("Ant-v5", contact_force_range=(-2.0, 0.5))["contact"] == pytest.approx((-78 * 4.0, 0.0))
    assert _bounds("Ant-v5")["ctrl"] == pytest.approx((-8.0, 0.0))


def test_nan_reward_fails_reconstruction_check():
    class NanEnv(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (1,))
        action_space = gym.spaces.Box(-1, 1, (1,))

        def reset(self, *, seed=None, options=None):
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), float("nan"), False, False, {"reward_a": 1.0}

    env = ComponentRewardWrapper(NanEnv(), specs=[ComponentSpec("a", "reward_a", 1.0, "dense")])
    env.reset()
    with pytest.raises(ComponentMismatchError):
        env.step(env.action_space.sample())


def test_set_weights_changes_reward_and_rejects_sparse():
    env = ReweightWrapper(ComponentRewardWrapper(gym.make("Hopper-v5", healthy_reward=3.0)), {})
    env.reset(seed=0)
    env.set_weights({"forward": 2.0, "ctrl": 5.0})
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(2.0 * f["forward"] + 5.0 * f["ctrl"] + 3.0 * f["survive"])
    # A name left out goes back to the env default (forward 1.0), not to its previous weight.
    env.set_weights({"ctrl": 5.0})
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(f["forward"] + 5.0 * f["ctrl"] + 3.0 * f["survive"])
    for bad in ("survive", "nope"):
        with pytest.raises(KeyError, match=bad):
            env.set_weights({bad: 2.0})
