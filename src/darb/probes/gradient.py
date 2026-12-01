"""Empirical per-component reward gradient probe.

Rolls out an environment and measures how much each reward component changes per step, so DARB weights can be
computed from data. Changes are never taken across an episode boundary: the jump at a reset reflects the
initial-state distribution, not the dynamics, and would dominate the max.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from darb.balancing import calculate_c_gain, calculate_gain, calculate_weights
from darb.components import ComponentRewardWrapper

_STATS = ("max", "p99", "p95", "decayed_max")


@dataclass
class ProbeData:
    """Per-step component trace from a probe rollout.

    Attributes:
        names: Component names, matching the columns of ``f`` and ``abs_df``.
        f: Unweighted component values, shape ``(T, n)``.
        abs_df: ``|f[t] - f[t-1]|`` within an episode, shape ``(T, n)``; NaN at each episode's first step.
        episode: Episode index of each step, shape ``(T,)``.
        dt: Environment time step in seconds.
    """

    names: list[str]
    f: np.ndarray
    abs_df: np.ndarray
    episode: np.ndarray
    dt: float


def collect(
    env: ComponentRewardWrapper,
    n_steps: int,
    seed: int,
    policy: Callable[[np.ndarray], np.ndarray] | None = None,
) -> ProbeData:
    """Rolls out ``env`` for ``n_steps`` env steps, spanning episode resets.

    Args:
        env: Component-reporting environment.
        n_steps: Total env steps to record across all episodes.
        seed: Seeds the first reset and, when ``policy`` is None, the random action stream. Later resets are
            unseeded so episodes differ while the whole run stays reproducible.
        policy: Maps an observation to an action. Random actions when None.

    Returns:
        The recorded trace.
    """
    names = [s.name for s in env.specs]
    rng = np.random.default_rng(seed)

    def reset(**kwargs: Any) -> np.ndarray:
        obs, _ = env.reset(**kwargs)
        if policy is None:
            # Some envs (highway-env) rebuild action_space on every reset, which would discard a one-time seed.
            env.action_space.seed(int(rng.integers(2**32)))
        return obs

    obs = reset(seed=seed)
    f = np.empty((n_steps, len(names)))
    episode = np.empty(n_steps, dtype=int)
    ep = 0
    for t in range(n_steps):
        action = env.action_space.sample() if policy is None else policy(obs)
        obs, _, terminated, truncated, info = env.step(action)
        comps = info["darb_components"]
        f[t] = [comps[n] for n in names]
        episode[t] = ep
        if terminated or truncated:
            obs = reset()
            ep += 1

    abs_df = np.full_like(f, np.nan)
    same_episode = episode[1:] == episode[:-1]
    abs_df[1:][same_episode] = np.abs(np.diff(f, axis=0))[same_episode]
    dt = float(getattr(env.unwrapped, "dt", 1.0))
    return ProbeData(names, f, abs_df, episode, dt)


def drop_sparse_event_steps(data: ProbeData, sparse: Sequence[str]) -> ProbeData:
    """Blanks every component's ``|Δf|`` on steps where a sparse term changes value.

    A sparse term's discontinuity (a crash, or a Hopper falling over) is a terminal event, not dynamics, yet the
    dense terms jump on the same step (highway clips acceleration once crashed), so such a step can set a dense
    term's max by itself. "Fires" means the sparse value differs from the previous step within the episode, which
    covers highway ``collision`` 0 -> 1 and MuJoCo ``survive`` 1 -> 0 on the falling step but not the many steps
    where survive stays 1. Episode-start steps are already NaN and so never count.

    Args:
        data: Probe trace.
        sparse: Names of the sparse components.

    Returns:
        A copy whose ``abs_df`` is NaN on event steps; ``f`` and the rest are unchanged.
    """
    if not sparse:
        return data
    cols = [data.names.index(n) for n in sparse]
    with np.errstate(invalid="ignore"):
        event = np.any(data.abs_df[:, cols] > 0, axis=1)
    abs_df = data.abs_df.copy()
    abs_df[event] = np.nan
    return ProbeData(data.names, data.f, abs_df, data.episode, data.dt)


def gradient_stats(abs_df: np.ndarray, half_life: int = 10_000) -> dict[str, float]:
    """Summarizes a 1-D series of per-step absolute changes.

    Args:
        abs_df: Absolute per-step changes; NaNs (episode starts) are ignored.
        half_life: Steps for the decayed max to halve, so one early spike is eventually forgotten.

    Returns:
        ``max``, ``p99``, ``p95`` and ``decayed_max``, where ``m_t = max(x_t, m_{t-1} * 0.5**(1/half_life))``
        and the final ``m_T`` is reported. NaN steps still age the running max.

    Raises:
        ValueError: If there are no finite values.
    """
    x = np.asarray(abs_df, dtype=float)
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        raise ValueError("no finite per-step changes (all episodes have length 1?)")
    decay = 0.5 ** (1.0 / half_life)
    m = 0.0
    for v in x:
        m *= decay
        if not np.isnan(v) and v > m:
            m = float(v)
    return {
        "max": float(valid.max()),
        "p99": float(np.percentile(valid, 99)),
        "p95": float(np.percentile(valid, 95)),
        "decayed_max": m,
    }


def running_max(abs_df: np.ndarray) -> np.ndarray:
    """Cumulative max along the time axis, ignoring NaN (leading NaNs stay NaN).

    Args:
        abs_df: Absolute changes, time on axis 0.

    Returns:
        Array of the same shape.
    """
    return np.fmax.accumulate(np.asarray(abs_df, dtype=float), axis=0)


def observed_range(f: np.ndarray) -> float:
    """Returns ``max(f) - min(f)`` over the observed values, ignoring NaN."""
    return float(np.nanmax(f) - np.nanmin(f))


def darb_from_probe(
    data: ProbeData,
    components: Sequence[str],
    stat: str = "max",
    k_p: Mapping[str, float] | None = None,
    max_reward: float = 1.0,
    half_life: int = 10_000,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Computes DARB weights and gains from probe data.

    Args:
        data: Probe trace.
        components: Components to balance; sparse terms should be excluded by the caller.
        stat: Gradient statistic, one of ``max``, ``p99``, ``p95``, ``decayed_max``.
        k_p: Component priorities; equal when None.
        max_reward: Total reward scale K.
        half_life: Half-life in steps for the ``decayed_max`` statistic.
        bounds: Analytic ``(min, max)`` per component. Eq. 15's range is the reward function's range, so declared
            bounds take precedence; components without one fall back to the observed range.

    Returns:
        ``{"w", "k_c", "k", "range", "range_source"}``, each keyed by component; ``range_source`` is
        ``"analytic"`` or ``"observed"``. ``w_i = stat(|df_i|) / range(f_i)``, which is Eq. 15 because the change
        over one step equals ``max|f_dot|*dt``.

    Raises:
        ValueError: On an unknown ``stat``, fewer than 2 components, a component with zero range, or all-zero
            weights. These cases would otherwise yield inf or NaN gains.
    """
    if stat not in _STATS:
        raise ValueError(f"unknown stat {stat!r}; expected one of {_STATS}")
    if len(components) < 2:
        raise ValueError(f"DARB needs at least 2 components to balance, got {len(components)}")
    cols = {name: data.names.index(name) for name in components}
    bounds = bounds or {}
    ranges = {
        name: float(bounds[name][1] - bounds[name][0]) if name in bounds else observed_range(data.f[:, i])
        for name, i in cols.items()
    }
    source = {name: "analytic" if name in bounds else "observed" for name in cols}
    max_grads = {name: float(gradient_stats(data.abs_df[:, i], half_life)[stat]) for name, i in cols.items()}
    f_space = {name: [0.0, r] for name, r in ranges.items()}
    w = calculate_weights(f_space, max_grads, list(components), del_t=1.0)
    w = {k: float(v) for k, v in w.items()}
    if sum(w.values()) == 0:
        raise ValueError("all component weights are zero (no component changes within an episode)")
    k_c = {k: float(v) for k, v in calculate_c_gain(w).items()}
    k = {name: float(v) for name, v in calculate_gain(max_reward, k_c, k_p).items()}
    return {"w": w, "k_c": k_c, "k": k, "range": ranges, "range_source": source}


def save(data: ProbeData, path: Path) -> None:
    """Writes ``data`` to an npz file."""
    np.savez(path, names=np.array(data.names), f=data.f, abs_df=data.abs_df, episode=data.episode, dt=data.dt)


def load(path: Path) -> ProbeData:
    """Reads probe data written by ``save``."""
    with np.load(path) as z:
        return ProbeData([str(n) for n in z["names"]], z["f"], z["abs_df"], z["episode"], float(z["dt"]))
