"""Online DARB rule: running statistics and weights computed from observed changes and ranges.

Pure numpy; no environment, tracker or analytic-bounds dependency. The change signal and range follow the
conventions of ``darb.tracker_log`` (consecutive change within an episode, sparse-event steps excluded from
changes but not from ranges) so that online statistics equal the offline tracker's ``max`` statistic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from darb.balancing import calculate_c_gain, calculate_gain, calculate_weights


class DegenerateComponentError(ValueError):
    """A dense component has no usable range or no observed change, so no weight can be set."""


class RunningStats:
    """Running extremes and largest per-step change of the dense components over vectorized steps.

    Attributes:
        names: Every component name.
        dense: Dense component names, in order.
        f_min: Smallest value seen per dense component, ``+inf`` before data.
        f_max: Largest value seen per dense component, ``-inf`` before data.
        max_abs_df: Largest ``|f[t] - f[t-1]|`` per dense component within an episode, ``0.0`` before data.
    """

    def __init__(self, names: Sequence[str], kinds: Sequence[str]) -> None:
        """Sets up empty statistics.

        Args:
            names: Component names, matching the last axis of the rows passed to ``push``.
            kinds: ``"dense"`` or ``"sparse"`` per component.

        Raises:
            ValueError: If fewer than two components are dense (k_c needs n - 1 > 0).
        """
        if len(names) != len(kinds):
            raise ValueError("names and kinds differ in length")
        self.names = list(names)
        self._dense_cols = [i for i, k in enumerate(kinds) if k == "dense"]
        self._sparse_cols = [i for i, k in enumerate(kinds) if k == "sparse"]
        if len(self._dense_cols) < 2:
            raise ValueError("online DARB needs at least two dense components")
        self.dense = [self.names[i] for i in self._dense_cols]
        n = len(self.dense)
        self.f_min = np.full(n, np.inf)
        self.f_max = np.full(n, -np.inf)
        self.max_abs_df = np.zeros(n)
        self._prev: np.ndarray | None = None
        self._has_prev: np.ndarray | None = None

    def push(self, f: np.ndarray, done: np.ndarray) -> None:
        """Adds one vectorized step.

        Args:
            f: Component values after the step, shape ``(E, n_all)``; cast to float32 (as the tracker stores
                them) and then float64.
            done: Whether each env's episode ended at this step, shape ``(E,)``.
        """
        f = np.asarray(f).astype(np.float32).astype(np.float64)
        dense = f[:, self._dense_cols]
        self.f_min = np.minimum(self.f_min, dense.min(axis=0))
        self.f_max = np.maximum(self.f_max, dense.max(axis=0))
        if self._prev is not None and self._has_prev is not None:
            valid = self._has_prev
            change = np.abs(f - self._prev)
            if self._sparse_cols:
                valid = valid & ~np.any(change[:, self._sparse_cols] > 0, axis=1)
            if valid.any():
                self.max_abs_df = np.maximum(self.max_abs_df, change[valid][:, self._dense_cols].max(axis=0))
        self._prev = f
        self._has_prev = ~np.asarray(done, dtype=bool)

    def continue_from(self, other: RunningStats) -> None:
        """Merges ``other``'s statistics; the next ``push`` starts new episodes, so no change bridges the join."""
        if other.names != self.names or other.dense != self.dense:
            raise ValueError("cannot continue from statistics over different components")
        self.f_min = np.minimum(self.f_min, other.f_min)
        self.f_max = np.maximum(self.f_max, other.f_max)
        self.max_abs_df = np.maximum(self.max_abs_df, other.max_abs_df)
        self._prev = None
        self._has_prev = None


def _ranges(stats: RunningStats) -> dict[str, float]:
    out = {}
    for name, lo, hi in zip(stats.dense, stats.f_min, stats.f_max, strict=True):
        if not hi - lo > 0:
            raise DegenerateComponentError(f"component {name!r} has no observed range (min {lo}, max {hi})")
        out[name] = float(hi - lo)
    return out


def _total(stats: RunningStats, k_gym: Mapping[str, float], ranges: Mapping[str, float]) -> float:
    """Maximum total reward K = sum k_gym * range over the dense components."""
    return sum(k_gym[n] * ranges[n] for n in stats.dense)


def _checked(weights: Mapping[str, float]) -> dict[str, float]:
    for name, w in weights.items():
        if not np.isfinite(w):
            raise DegenerateComponentError(f"component {name!r} got a non-finite weight {w}")
    return dict(weights)


def even_weights(stats: RunningStats, k_gym: Mapping[str, float]) -> dict[str, float]:
    """Weights that give every dense component the same share ``K / n`` of the total reward range.

    Args:
        stats: Running statistics.
        k_gym: The environment's default weight per dense component, used only to size ``K``.

    Returns:
        Applied weight ``K / (n * range)`` per dense component.

    Raises:
        DegenerateComponentError: If a component has no observed range.
    """
    ranges = _ranges(stats)
    total = _total(stats, k_gym, ranges)
    n = len(stats.dense)
    return _checked({name: total / (n * ranges[name]) for name in stats.dense})


def target_weights(stats: RunningStats, k_gym: Mapping[str, float]) -> dict[str, float]:
    """DARB weights from the observed largest changes and ranges, with equal priorities.

    Args:
        stats: Running statistics.
        k_gym: The environment's default weight per dense component, used only to size ``K``.

    Returns:
        Applied weight ``k_i / range_i`` per dense component.

    Raises:
        DegenerateComponentError: If a component has no observed range, no change was observed at all, or a
            weight is non-finite.
    """
    ranges = _ranges(stats)
    if not stats.max_abs_df.any():
        raise DegenerateComponentError("no change observed in any dense component")
    w = calculate_weights(
        {n: [0.0, r] for n, r in ranges.items()},
        dict(zip(stats.dense, stats.max_abs_df.tolist(), strict=True)),
    )
    k = calculate_gain(_total(stats, k_gym, ranges), calculate_c_gain(w))
    return _checked({name: k[name] / ranges[name] for name in stats.dense})


def smoothing_factor(rollout_steps: int, half_life: int | None) -> float:
    """Fraction ``1 - 0.5 ** (rollout_steps / half_life)`` of the gap closed per update; 1.0 for no half-life."""
    if half_life is None:
        return 1.0
    return 1.0 - 0.5 ** (rollout_steps / half_life)


def step_towards(applied: Mapping[str, float], target: Mapping[str, float], factor: float) -> dict[str, float]:
    """Moves ``applied`` the fraction ``factor`` of the way to ``target``; factor 1.0 returns ``target`` exactly."""
    if factor == 1.0:
        return dict(target)
    return {name: applied[name] + factor * (t - applied[name]) for name, t in target.items()}
