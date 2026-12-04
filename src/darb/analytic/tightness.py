"""Numerical check of the analytic action-driven bounds, by direct one-step simulation.

Reported only; it never feeds the DARB weights. Rollouts are used just to reach physically valid states.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

import darb.adapters.mujoco  # noqa: F401  # registers the MuJoCo component adapters
from darb.components import ComponentRewardWrapper

State = tuple[np.ndarray, np.ndarray]


def sample_states(env_id: str, n_states: int, seed: int, warmup: int = 20, every: int = 5) -> list[State]:
    """Collects ``(qpos, qvel)`` pairs from seeded random-action rollouts.

    Episode ``k`` resets with ``seed + k``; actions come from one Generator seeded with ``seed``. The first
    ``warmup`` steps of each episode are skipped, then every ``every``-th state is kept.

    Args:
        env_id: Gymnasium id of a MuJoCo v5 env.
        n_states: Number of states to return.
        seed: Seed for resets and actions.
        warmup: Steps to skip at the start of each episode.
        every: Keep one state per this many steps after warmup.

    Returns:
        The sampled states, as copies.
    """
    env = gym.make(env_id)
    u: Any = env.unwrapped
    rng = np.random.default_rng(seed)
    low, high = u.action_space.low, u.action_space.high
    states: list[State] = []
    episode = 0
    while len(states) < n_states:
        env.reset(seed=seed + episode)
        episode += 1
        step = 0
        done = False
        while not done and len(states) < n_states:
            _, _, terminated, truncated, _ = env.step(rng.uniform(low, high))
            done = terminated or truncated
            step += 1
            if step > warmup and (step - warmup) % every == 0:
                states.append((u.data.qpos.copy(), u.data.qvel.copy()))
    env.close()
    return states


def _vertices(low: np.ndarray, high: np.ndarray) -> Iterator[np.ndarray]:
    for signs in itertools.product((False, True), repeat=low.size):
        yield np.where(signs, high, low)


class _OneStep:
    """Evaluates the unweighted dense components after one env step from a restored state."""

    def __init__(self, env_id: str, components: Sequence[str]) -> None:
        self.env = ComponentRewardWrapper(gym.make(env_id))
        dense = {s.name for s in self.env.specs if s.kind == "dense"}
        bad = set(components) - dense
        if bad:
            raise KeyError(f"not dense components of {env_id}: {sorted(bad)}")
        self.components = list(components)
        self.u: Any = self.env.unwrapped
        self.env.reset(seed=0)

    def f(self, state: State, action: np.ndarray) -> dict[str, float]:
        self.u.set_state(*state)
        # Solver warm-start and time carry over between steps and would make repeated evaluations differ.
        self.u.data.qacc_warmstart[:] = 0.0
        self.u.data.time = 0.0
        # The f in info is valid even if this step terminates or truncates.
        _, _, _, _, info = self.env.step(action)
        return {c: info["darb_components"][c] for c in self.components}

    def outcomes(self, states: Sequence[State]) -> Iterator[tuple[dict[str, float], dict[str, float]]]:
        """Yields ``(f at zero action, f at a vertex)`` for every state and vertex."""
        space: Any = self.u.action_space
        zero = np.zeros(space.shape, dtype=np.float32)
        for state in states:
            f0 = self.f(state, zero)
            for a in _vertices(space.low, space.high):
                yield f0, self.f(state, a)


def action_driven_df(env_id: str, states: Sequence[State], components: Sequence[str]) -> dict[str, float]:
    """Largest one-step change in f caused by the action, relative to zero action.

    Args:
        env_id: Gymnasium id.
        states: ``(qpos, qvel)`` pairs from ``sample_states``.
        components: Dense component names.

    Returns:
        Per component, the max over states and action-box vertices of ``|f(s, a) - f(s, 0)|``.
    """
    ev = _OneStep(env_id, components)
    out = dict.fromkeys(ev.components, 0.0)
    for f0, fa in ev.outcomes(states):
        for c in ev.components:
            out[c] = max(out[c], abs(fa[c] - f0[c]))
    ev.env.close()
    return out


def observed_f_range(env_id: str, states: Sequence[State], components: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Min and max of f over the zero-action and vertex one-step outcomes.

    Args:
        env_id: Gymnasium id.
        states: ``(qpos, qvel)`` pairs from ``sample_states``.
        components: Dense component names.

    Returns:
        Per component, ``(min, max)``.
    """
    ev = _OneStep(env_id, components)
    lo = dict.fromkeys(ev.components, np.inf)
    hi = dict.fromkeys(ev.components, -np.inf)
    for f0, fa in ev.outcomes(states):
        for c in ev.components:
            lo[c] = min(lo[c], f0[c], fa[c])
            hi[c] = max(hi[c], f0[c], fa[c])
    ev.env.close()
    return {c: (float(lo[c]), float(hi[c])) for c in ev.components}


def numerical_estimates(env_id: str, n_states: int, seed: int) -> dict[str, dict[str, float]]:
    """Numerical action-driven change and observed range for each dense component.

    Args:
        env_id: Gymnasium id.
        n_states: Number of sampled states.
        seed: Sampling seed.

    Returns:
        ``{component: {"max_abs_df", "range_min", "range_max"}}``.
    """
    probe = ComponentRewardWrapper(gym.make(env_id))
    dense = [s.name for s in probe.specs if s.kind == "dense"]
    probe.close()
    states = sample_states(env_id, n_states, seed)
    df = action_driven_df(env_id, states, dense)
    rng = observed_f_range(env_id, states, dense)
    return {c: {"max_abs_df": df[c], "range_min": rng[c][0], "range_max": rng[c][1]} for c in dense}
