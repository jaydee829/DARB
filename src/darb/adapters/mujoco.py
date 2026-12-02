"""Component adapter for Gymnasium MuJoCo v5 environments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from darb.adapters import register_components
from darb.analytic.bounds import contact_range
from darb.components import ComponentSpec

_IDS = ("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5")


def mujoco_components(env: gym.Env) -> list[ComponentSpec]:
    """Builds component specs from the env's actual (possibly non-default) weights.

    Args:
        env: A Hopper, Walker2d, HalfCheetah or Ant v5 environment.

    Returns:
        Dense forward/ctrl (and contact for Ant) specs, plus a sparse survive spec where the env has one.
    """
    u: Any = env.unwrapped
    specs = [
        ComponentSpec("forward", "reward_forward", u._forward_reward_weight, "dense"),
        ComponentSpec("ctrl", "reward_ctrl", u._ctrl_cost_weight, "dense", _ctrl_bounds(u)),
    ]
    if hasattr(u, "_contact_cost_weight"):
        specs.append(ComponentSpec("contact", "reward_contact", u._contact_cost_weight, "dense", _contact_bounds(u)))
    if hasattr(u, "_healthy_reward"):
        # reward_survive = is_healthy * healthy_reward, so f is 0 or 1.
        specs.append(ComponentSpec("survive", "reward_survive", u._healthy_reward, "sparse", (0.0, 1.0)))
    return specs


def _ctrl_bounds(u: Any) -> tuple[float, float]:
    """f_ctrl = -sum(a^2) over the action box, so its minimum is at the largest-magnitude corner."""
    space = u.action_space
    peak = np.maximum(np.abs(space.low), np.abs(space.high))
    return (-float(np.sum(peak**2)), 0.0)


def _contact_bounds(u: Any) -> tuple[float, float]:
    return contact_range(u)


for _id in _IDS:
    register_components(_id, mujoco_components)
