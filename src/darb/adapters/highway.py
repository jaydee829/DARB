"""highway-env (``highway-fast-v0``) adapter.

With ``normalize_reward=False`` the scalar reward is ``on_road * (w_c*collision + w_r*right_lane + w_h*high_speed)``
(``HighwayEnv._reward``), so the config weights are the true per-term multipliers. ``on_road`` is a multiplicative
gate, reported through ``info["reward_gate"]`` and passed to ``ComponentRewardWrapper(gate_key=HIGHWAY_GATE_KEY)``.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym

from darb.adapters import register_components
from darb.components import ComponentSpec

HIGHWAY_GATE_KEY = "reward_gate"

# (component name, key in info["rewards"], config weight key, kind). Collision is the lone sparse term.
_TERMS = (
    ("collision", "collision_reward", "collision_reward", "sparse"),
    ("right_lane", "right_lane_reward", "right_lane_reward", "dense"),
    ("high_speed", "high_speed_reward", "high_speed_reward", "dense"),
)


class HighwayDarbRewards(gym.Wrapper):
    """Flattens highway-env's nested ``info["rewards"]`` into top-level weighted component keys.

    Writes ``info["reward_<name>"] = weight * f`` for each term, using the live env config, and
    ``info["reward_gate"]`` for the on-road gate.
    """

    def __init__(self, env: gym.Env) -> None:
        """Wraps a ``highway-fast-v0`` env.

        Args:
            env: The environment, built with ``config={"normalize_reward": False}``.

        Raises:
            ValueError: If ``normalize_reward`` is True, since the scalar is then an affine map of the weighted
                sum and no longer ``gate * sum(w_i f_i)``.
        """
        super().__init__(env)
        if self.config["normalize_reward"]:
            raise ValueError('highway-env must be built with config={"normalize_reward": False} for DARB components')

    @property
    def config(self) -> dict[str, Any]:
        """The live highway-env config (read at use time, so weight changes are honored)."""
        u: Any = self.env.unwrapped
        return u.config

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Steps the env and adds flat weighted component keys to ``info``."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        cfg = self.config
        for name, rkey, wkey, _ in _TERMS:
            info[f"reward_{name}"] = float(cfg[wkey]) * float(info["rewards"][rkey])
        info[HIGHWAY_GATE_KEY] = float(info["rewards"]["on_road_reward"])
        return obs, reward, terminated, truncated, info


def highway_components(env: gym.Env) -> list[ComponentSpec]:
    """Returns highway component specs with weights read from the env's live config.

    Raises:
        ValueError: If ``env`` is not wrapped in ``HighwayDarbRewards``.
    """
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, HighwayDarbRewards):
            cfg = e.config
            # All three terms are in [0, 1]: crashed flag, lane / (lanes - 1), and speed clipped to [0, 1].
            return [
                ComponentSpec(n, f"reward_{n}", float(cfg[wkey]), kind, (0.0, 1.0))  # type: ignore[arg-type]
                for n, _, wkey, kind in _TERMS
            ]
        e = e.env
    raise ValueError("highway-fast-v0 has reward components only when wrapped in HighwayDarbRewards")


def prepare_highway(env: gym.Env) -> gym.Env:
    """Wraps in ``HighwayDarbRewards`` unless already wrapped."""
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, HighwayDarbRewards):
            return env
        e = e.env
    return HighwayDarbRewards(env)


register_components("highway-fast-v0", highway_components, gate_key=HIGHWAY_GATE_KEY, prepare=prepare_highway)
