"""Wrappers exposing per-component, unweighted rewards from environments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, SupportsFloat

import gymnasium as gym


@dataclass(frozen=True)
class ComponentSpec:
    """Describes one reward component recoverable from ``info``.

    Attributes:
        name: Component name, e.g. ``"forward"``.
        info_key: Key in ``info`` holding the weighted component value ``weight * f``.
        weight: The environment's weight for this component.
        kind: ``"dense"`` or ``"sparse"``.
        bounds: Analytic ``(min, max)`` of the unweighted ``f`` over the reward function's domain, or None when
            it is unbounded or not derivable (the range then comes from observed rollouts).
    """

    name: str
    info_key: str
    weight: float
    kind: Literal["dense", "sparse"]
    bounds: tuple[float, float] | None = None


class ComponentMismatchError(RuntimeError):
    """Raised when the components do not sum to the environment reward."""


class ComponentRewardWrapper(gym.Wrapper):
    """Adds ``info["darb_components"]``, the unweighted component values ``f_i``, to each step.

    Attributes:
        specs: The component specifications in use.
    """

    def __init__(
        self,
        env: gym.Env,
        specs: Sequence[ComponentSpec] | None = None,
        check_atol: float = 1e-6,
        gate_key: str | None = None,
    ) -> None:
        """Wraps ``env``.

        Args:
            env: Environment whose ``info`` carries weighted components.
            specs: Component specs; looked up with ``get_components`` when None.
            check_atol: Tolerance for the reward reconstruction check.
            gate_key: Optional ``info`` key (resolved from the adapter registry when ``specs`` is None and this is None) holding a multiplicative gate ``g`` (e.g. highway-env's on-road flag).
                When set, the env reward is ``g * sum(w_i f_i)``, ``info["darb_gate"]`` records ``g``, and
                ``darb_components`` still reports the ungated ``f_i``.

        Raises:
            ValueError: If a component weight is zero, since ``f`` is then unrecoverable from ``info``.
        """
        super().__init__(env)
        if specs is None:
            # Imported lazily because the adapters package imports ComponentSpec from this module.
            from darb.adapters import get_components, get_gate_key

            specs = get_components(env)
            if gate_key is None:
                gate_key = get_gate_key(env)
        self.specs: list[ComponentSpec] = list(specs)
        for s in self.specs:
            if s.weight == 0:
                raise ValueError(f"component {s.name!r} has weight 0, so its unweighted value cannot be recovered")
        self._atol = check_atol
        self._gate_key = gate_key

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Steps the env and attaches unweighted components to ``info``.

        Raises:
            ComponentMismatchError: If the weighted components do not reconstruct the reward.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        f = {s.name: float(info[s.info_key]) / s.weight for s in self.specs}
        if self._gate_key is not None and self._gate_key not in info:
            raise KeyError(f"gate key {self._gate_key!r} missing from info; is the family pre-wrapper applied?")
        gate = float(info[self._gate_key]) if self._gate_key is not None else 1.0
        recon = gate * sum(s.weight * f[s.name] for s in self.specs)
        # Negated <= so a NaN reward (where > is False) still fails.
        if not abs(recon - float(reward)) <= self._atol:
            raise ComponentMismatchError(f"components sum to {recon} but env reward is {reward}")
        info["darb_components"] = f
        if self._gate_key is not None:
            info["darb_gate"] = gate
        return obs, reward, terminated, truncated, info


class ReweightWrapper(gym.Wrapper):
    """Replaces the reward with a reweighted sum of components.

    Sparse components always keep their default weight, and so do dense ones not named in ``weights``.
    """

    def __init__(self, env: ComponentRewardWrapper, weights: Mapping[str, float]) -> None:
        """Wraps a component-reporting env.

        Args:
            env: The wrapped component env.
            weights: New weights for dense components, by name.

        Raises:
            KeyError: If ``weights`` names an unknown or sparse component.
        """
        super().__init__(env)
        self._specs = env.specs
        self.set_weights(weights)

    def set_weights(self, weights: Mapping[str, float]) -> None:
        """Replaces the weights from the next step on.

        Args:
            weights: New weights for dense components, by name; any component not named goes back to its default.

        Raises:
            KeyError: If ``weights`` names an unknown or sparse component.
        """
        dense = {s.name for s in self._specs if s.kind == "dense"}
        bad = set(weights) - dense
        if bad:
            raise KeyError(f"cannot reweight unknown or sparse components: {sorted(bad)}")
        self._weights = {s.name: weights.get(s.name, s.weight) for s in self._specs}

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Steps the env and returns the reweighted reward."""
        obs, _, terminated, truncated, info = self.env.step(action)
        f = info["darb_components"]
        # The gate is outside the balance and must scale every arm identically.
        reward = info.get("darb_gate", 1.0) * sum(w * f[name] for name, w in self._weights.items())
        return obs, reward, terminated, truncated, info
