from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from darb.adapters import get_components
from darb.adapters.cartpole import CartpoleDarbRewards
from darb.components import ComponentRewardWrapper


def test_cartpole_components_reconstruct_and_bounds():
    env = ComponentRewardWrapper(CartpoleDarbRewards(gym.make("CartPole-v1")))
    env.reset(seed=0)
    u: Any = env.unwrapped
    assert u.theta_threshold_radians == pytest.approx(np.radians(45))
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(f["angle"] + f["position"])


def _step_from(env: gym.Env, state: list[float]) -> tuple[bool, dict]:
    env.reset(seed=0)
    u: Any = env.unwrapped
    u.state = np.array(state)
    _, _, terminated, _, info = env.step(1)
    return terminated, info


def test_relaxed_bounds_do_not_terminate_past_gym_defaults():
    # 0.5 rad and 2.6 m are past Gymnasium's 12 deg / 2.4 m but inside 45 deg / 3 m.
    env = CartpoleDarbRewards(gym.make("CartPole-v1"))
    terminated, _ = _step_from(env, [2.6, 0.0, 0.5, 0.0])
    assert not terminated


def test_reward_values_at_known_states():
    env = CartpoleDarbRewards(gym.make("CartPole-v1"), pos_tolerance=0.5)
    env.reset(seed=0)
    u: Any = env.unwrapped
    u.state = np.array([0.5, 0.0, 0.0, 0.0])
    obs, _, _, _, info = env.step(1)
    x, theta = float(obs[0]), float(obs[2])
    assert info["reward_angle"] == pytest.approx(0.5 * (np.cos(theta) + 1))
    assert info["reward_position"] == pytest.approx(1 / (1 + (abs(x) / 0.5) ** 2))
    # The sigmoid is 0.5 at the tolerance (x_dot = 0, so x stays 0.5) and 1 at the origin (no divide-by-zero).
    assert info["reward_position"] == pytest.approx(0.5)
    _, info = _step_from(env, [0.0, 0.0, 0.0, 0.0])
    assert info["reward_position"] == pytest.approx(1.0)


def test_registry_rejects_cartpole_without_darb_rewards():
    with pytest.raises(ValueError, match="CartpoleDarbRewards"):
        get_components(gym.make("CartPole-v1"))
