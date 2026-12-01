"""Per-environment adapters that describe reward components."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym

from darb.components import ComponentSpec

_REGISTRY: dict[str, Callable[[gym.Env], list[ComponentSpec]]] = {}


def register_components(env_id: str, fn: Callable[[gym.Env], list[ComponentSpec]]) -> None:
    """Registers a component-spec factory for an environment id."""
    _REGISTRY[env_id] = fn


def get_components(env: gym.Env) -> list[ComponentSpec]:
    """Returns the component specs for ``env``, dispatching on ``env.spec.id``.

    Raises:
        KeyError: If the environment id has no registered adapter.
    """
    spec = env.spec
    env_id = spec.id if spec is not None else None
    if env_id not in _REGISTRY:
        raise KeyError(f"no component adapter registered for env id {env_id!r}")
    return _REGISTRY[env_id](env)


from darb.adapters import cartpole as _cartpole  # noqa: F401  (registers the cartpole adapter)
from darb.adapters import highway as _highway  # noqa: F401  (registers the highway-env adapter)
from darb.adapters import mujoco as _mujoco  # noqa: F401  (registers MuJoCo adapters)
