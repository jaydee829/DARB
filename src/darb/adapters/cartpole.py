"""Cartpole with the dissertation-era two-component DARB reward (pole angle and cart position).

Mirrors the reference ``dubins-waypoint`` cartpole rewards: a positive cosine decay on the pole angle and a
polynomial sigmoid on the cart position. Gymnasium's 12 deg / 2.4 m termination bounds are far tighter than the
reference's 45 deg / 3 m swing-up bounds, so they are relaxed to match.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from darb.adapters import register_components
from darb.components import ComponentSpec


class CartpoleDarbRewards(gym.Wrapper):
    """Replaces CartPole's +1 survival reward with ``reward_angle + reward_position``.

    ``info["reward_angle"] = 0.5 * (cos(theta) + 1)`` and
    ``info["reward_position"] = 1 - 1 / ((|x| / tol) ** -p + 1)``, both on [0, 1].
    """

    def __init__(
        self,
        env: gym.Env,
        angle_max: float = np.radians(45),
        x_max: float = 3.0,
        pos_tolerance: float = 0.5,
        pos_power: int = 2,
    ) -> None:
        """Wraps a Gymnasium ``CartPoleEnv`` and relaxes its termination bounds.

        Args:
            env: A ``CartPole-v1`` environment (possibly wrapped).
            angle_max: Pole angle (rad) beyond which the episode terminates.
            x_max: Cart position (m) beyond which the episode terminates.
            pos_tolerance: Cart offset at which the position reward is 0.5.
            pos_power: Sigmoid exponent ``p``.
        """
        super().__init__(env)
        u: Any = env.unwrapped
        u.theta_threshold_radians = float(angle_max)
        u.x_threshold = float(x_max)
        # CartPoleEnv sizes its observation box from the thresholds at construction; keep it consistent.
        high = np.array([2 * x_max, np.inf, 2 * angle_max, np.inf], dtype=np.float32)
        u.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.observation_space = u.observation_space
        self.pos_tolerance = pos_tolerance
        self.pos_power = pos_power

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Steps the env and returns the two-component reward."""
        obs, _, terminated, truncated, info = self.env.step(action)
        x, theta = float(obs[0]), float(obs[2])
        r_angle = 0.5 * (np.cos(theta) + 1.0)
        # 1 - 1/(u**-p + 1) rewritten as 1/(1 + u**p) so x = 0 needs no infinite intermediate.
        r_position = 1.0 / (1.0 + (abs(x) / self.pos_tolerance) ** self.pos_power)
        info["reward_angle"] = float(r_angle)
        info["reward_position"] = float(r_position)
        return obs, float(r_angle + r_position), terminated, truncated, info


def cartpole_components() -> list[ComponentSpec]:
    """Returns the cartpole component specs: dense angle and position, weight 1.0 each."""
    return [
        ComponentSpec("angle", "reward_angle", 1.0, "dense"),
        ComponentSpec("position", "reward_position", 1.0, "dense"),
    ]


def _registered_components(env: gym.Env) -> list[ComponentSpec]:
    # CartPole-v1 by itself reports no components, so fail here with a fix rather than later with a KeyError.
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, CartpoleDarbRewards):
            return cartpole_components()
        e = e.env
    raise ValueError("CartPole-v1 has reward components only when wrapped in CartpoleDarbRewards")


def _prepare(env: gym.Env) -> gym.Env:
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, CartpoleDarbRewards):
            return env
        e = e.env
    return CartpoleDarbRewards(env)


register_components("CartPole-v1", _registered_components, prepare=_prepare)
