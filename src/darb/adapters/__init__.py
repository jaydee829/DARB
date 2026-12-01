"""Per-environment adapters that describe reward components."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import gymnasium as gym

from darb.components import ComponentSpec


@dataclass(frozen=True)
class _Entry:
    components: Callable[[gym.Env], list[ComponentSpec]]
    gate_key: str | None
    prepare: Callable[[gym.Env], gym.Env] | None


_REGISTRY: dict[str, _Entry] = {}


def register_components(
    env_id: str,
    fn: Callable[[gym.Env], list[ComponentSpec]],
    *,
    gate_key: str | None = None,
    prepare: Callable[[gym.Env], gym.Env] | None = None,
) -> None:
    """Registers an adapter for an environment id.

    Args:
        env_id: The Gymnasium env id.
        fn: Component-spec factory.
        gate_key: ``info`` key of a multiplicative reward gate, if the env has one.
        prepare: Applies the family's required pre-wrapper (idempotent); identity when None.
    """
    _REGISTRY[env_id] = _Entry(fn, gate_key, prepare)


def _entry(env: gym.Env) -> _Entry:
    spec = env.spec
    env_id = spec.id if spec is not None else None
    if env_id not in _REGISTRY:
        raise KeyError(f"no component adapter registered for env id {env_id!r}")
    return _REGISTRY[env_id]


def get_components(env: gym.Env) -> list[ComponentSpec]:
    """Returns the component specs for ``env``, dispatching on ``env.spec.id``.

    Raises:
        KeyError: If the environment id has no registered adapter.
    """
    return _entry(env).components(env)


def get_gate_key(env: gym.Env) -> str | None:
    """Returns the registered reward-gate ``info`` key for ``env``, or None if it has no gate."""
    return _entry(env).gate_key


def prepare_env(env: gym.Env) -> gym.Env:
    """Applies the family's required pre-wrapper so a bare ``gym.make`` env reports its components.

    Raises:
        KeyError: If the environment id has no registered adapter.
    """
    entry = _entry(env)
    return entry.prepare(env) if entry.prepare is not None else env


from darb.adapters import cartpole as _cartpole  # noqa: F401  (registers the cartpole adapter)
from darb.adapters import highway as _highway  # noqa: F401  (registers the highway-env adapter)
from darb.adapters import mujoco as _mujoco  # noqa: F401  (registers MuJoCo adapters)
