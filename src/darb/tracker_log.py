"""Passive-tracker log format and gradient statistics.

One code path for both the live tracker summaries and offline replay, so metric keys and conventions are identical
in both. The log stores raw per-step component values; every statistic is derived from it.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from darb.balancing import calculate_c_gain

STATS = ("max", "p99", "p95", "decayed_max")
KINDS = ("consecutive", "action")
VARIANTS = ("all", "exclude_sparse_events")


@dataclass
class TrackerLog:
    """Raw component trace from a vectorized rollout.

    Attributes:
        names: Component names, matching the last axis of ``f``.
        kinds: ``"dense"`` or ``"sparse"`` per component.
        f: Component values after the step, float32, shape ``(T, E, n)``.
        f0: Component values for the same step with a zero action, same shape.
        terminated: Episode terminated at this step, shape ``(T, E)``.
        truncated: Episode truncated at this step, shape ``(T, E)``.
        dt: Environment time step in seconds.
        timestep0: Global training timestep of row 0.
    """

    names: list[str]
    kinds: list[str]
    f: np.ndarray
    f0: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    dt: float
    timestep0: int


def save_log(log: TrackerLog, path: Path) -> None:
    """Writes ``log`` to a compressed npz file."""
    np.savez_compressed(
        path,
        names=np.array(log.names),
        kinds=np.array(log.kinds),
        f=log.f,
        f0=log.f0,
        terminated=log.terminated,
        truncated=log.truncated,
        dt=log.dt,
        timestep0=log.timestep0,
    )


def load_log(path: Path) -> TrackerLog:
    """Reads a log written by ``save_log``."""
    with np.load(path) as z:
        return TrackerLog(
            names=[str(n) for n in z["names"]],
            kinds=[str(k) for k in z["kinds"]],
            f=z["f"],
            f0=z["f0"],
            terminated=z["terminated"],
            truncated=z["truncated"],
            dt=float(z["dt"]),
            timestep0=int(z["timestep0"]),
        )


def consecutive_abs_df(log: TrackerLog) -> np.ndarray:
    """Returns ``|f[t] - f[t-1]|`` per env, shape ``(T, E, n)``.

    NaN at row 0 and at the row after any termination or truncation: the jump at a reset reflects the
    initial-state distribution, not the dynamics.
    """
    f = log.f.astype(np.float64)
    out = np.full(f.shape, np.nan)
    out[1:] = np.abs(f[1:] - f[:-1])
    done = log.terminated | log.truncated
    out[1:][done[:-1]] = np.nan
    return out


def action_abs_df(log: TrackerLog) -> np.ndarray:
    """Returns ``|f - f0|``, the change attributable to the action, shape ``(T, E, n)``."""
    return np.abs(log.f.astype(np.float64) - log.f0.astype(np.float64))


def sparse_event_mask(log: TrackerLog) -> np.ndarray:
    """Returns a ``(T, E)`` mask of steps where any sparse component changes value.

    Same rule as ``drop_sparse_event_steps``; all False when the task has no sparse component.
    """
    cols = [i for i, k in enumerate(log.kinds) if k == "sparse"]
    if not cols:
        return np.zeros(log.f.shape[:2], dtype=bool)
    with np.errstate(invalid="ignore"):
        return np.any(consecutive_abs_df(log)[..., cols] > 0, axis=-1)


def pooled(x: np.ndarray) -> np.ndarray:
    """Flattens ``(T, E, ...)`` to ``(T*E, ...)`` in step-major, then env order."""
    return x.reshape(-1, *x.shape[2:])


def decayed_max(x: np.ndarray, half_life: int) -> float:
    """Decayed max of a 1-D series, ``max_t x_t * 0.5**((N-1-t)/half_life)``.

    Equivalent to the recursive ``m_t = max(x_t, m_{t-1} * 0.5**(1/half_life))`` for non-negative ``x``. NaN
    entries are ignored but still age earlier values. Returns NaN when no entry is finite.
    """
    x = np.asarray(x, dtype=np.float64)
    ok = ~np.isnan(x)
    if not ok.any():
        return float("nan")
    age = (x.size - 1 - np.arange(x.size))[ok]
    return float(np.max(x[ok] * 0.5 ** (age / half_life)))


def _stats(series: np.ndarray, half_life: int) -> dict[str, float]:
    valid = series[~np.isnan(series)]
    if valid.size == 0:
        return dict.fromkeys(STATS, float("nan"))
    return {
        "max": float(valid.max()),
        "p99": float(np.percentile(valid, 99)),
        "p95": float(np.percentile(valid, 95)),
        "decayed_max": decayed_max(series, half_life),
    }


def _kc(stats: Mapping[str, float], ranges: Mapping[str, float]) -> dict[str, float]:
    """Controllability gains from ``w = stat / range``; all NaN if any dense component is degenerate."""
    names = list(stats)
    nan = dict.fromkeys(names, float("nan"))
    if len(names) < 2 or any(not r > 0 for r in ranges.values()):
        return nan
    w = {n: stats[n] / ranges[n] for n in names}
    if not all(np.isfinite(v) for v in w.values()) or sum(w.values()) == 0:
        return nan
    return calculate_c_gain(w)


def summarize(
    log: TrackerLog,
    upto: int,
    half_life: int,
    analytic_ranges: Mapping[str, float] | None,
    rollout_start: int = 0,
) -> dict[str, float]:
    """Summarizes rows ``[0, upto)`` of ``log`` as flat metric keys.

    Keys: ``tracker/{kind}/{variant}/{stat}/{component}``, ``tracker/{kind}/{variant}/rollout_max/{component}``
    (rows ``[rollout_start, upto)``), ``tracker/range/{component}`` (observed range over every row), and for dense
    components ``tracker/{kind}/{variant}/{stat}/kc_observed/{component}`` plus ``.../kc_analytic/...`` when
    ``analytic_ranges`` is given.

    Args:
        log: Tracker log.
        upto: Number of leading rows to include.
        half_life: Half-life in steps for the decayed max.
        analytic_ranges: Analytic ``max f - min f`` per dense component, or None.
        rollout_start: First row of the current rollout, for ``rollout_max``.

    Returns:
        Flat metric dict. A component with no finite values yet gets NaN statistics.
    """
    sub = TrackerLog(
        log.names,
        log.kinds,
        log.f[:upto],
        log.f0[:upto],
        log.terminated[:upto],
        log.truncated[:upto],
        log.dt,
        log.timestep0,
    )
    changes = {"consecutive": consecutive_abs_df(sub), "action": action_abs_df(sub)}
    event = sparse_event_mask(sub)
    dense = [i for i, k in enumerate(log.kinds) if k == "dense"]
    f = sub.f.astype(np.float64)
    out: dict[str, float] = {}

    observed = {}
    for i, name in enumerate(log.names):
        col = pooled(f[..., i])
        observed[name] = float(col.max() - col.min()) if col.size else float("nan")
        out[f"tracker/range/{name}"] = observed[name]

    for kind in KINDS:
        for variant in VARIANTS:
            x = changes[kind]
            if variant == "exclude_sparse_events":
                x = x.copy()
                x[event] = np.nan
            per_comp = {}
            for i, name in enumerate(log.names):
                per_comp[name] = _stats(pooled(x[..., i]), half_life)
                for stat in STATS:
                    out[f"tracker/{kind}/{variant}/{stat}/{name}"] = per_comp[name][stat]
                tail = x[rollout_start:, :, i]
                finite = tail[~np.isnan(tail)]
                out[f"tracker/{kind}/{variant}/rollout_max/{name}"] = (
                    float(finite.max()) if finite.size else float("nan")
                )
            dense_names = [log.names[i] for i in dense]
            for stat in STATS:
                stat_vals = {n: per_comp[n][stat] for n in dense_names}
                gains = {"kc_observed": _kc(stat_vals, {n: observed[n] for n in dense_names})}
                if analytic_ranges is not None:
                    gains["kc_analytic"] = _kc(stat_vals, {n: analytic_ranges[n] for n in dense_names})
                for label, kc in gains.items():
                    for n, v in kc.items():
                        out[f"tracker/{kind}/{variant}/{stat}/{label}/{n}"] = v
    return out


def percentile_sorted(s: np.ndarray, q: float) -> float:
    """``np.percentile(s, q)`` (default ``"linear"`` method) for an ascending float64 ``s`` without NaN, in O(1).

    ``np.percentile`` partitions a copy of its input, which is linear in its size. On an already sorted array the
    two neighbouring order statistics are just ``s[k]`` and ``s[k + 1]``, so this repeats numpy's index and
    interpolation arithmetic (``_quantile``, ``_get_indexes`` and ``_lerp`` in numpy 2.x) in the same order to get
    the same float64 result bit for bit. ``test_percentile_sorted_equals_numpy`` pins that against ``np.percentile``.

    Args:
        s: Non-empty ascending float64 values, no NaN.
        q: Percentile in ``[0, 100]``, as passed to ``np.percentile``.

    Returns:
        The percentile as a Python float.
    """
    n = s.size
    v = (n - 1) * (q / 100)
    prev = math.floor(v)
    if v >= n - 1:
        prev = nxt = -1
    else:
        nxt = prev + 1
    gamma = v - prev
    a, b = s[prev], s[nxt]
    diff = b - a
    return float(b - diff * (1 - gamma) if gamma >= 0.5 else a + diff * gamma)


class DecayedMaxFront:
    """Running state for ``decayed_max`` over a growing series, reproducing the closed form bit for bit.

    A recursive decay would round differently from ``decayed_max``'s closed form, so this keeps the entries that
    can still be the closed form's argmax and evaluates the closed form over just those. Entry ``(t, x_t)`` is
    dropped once a later entry has ``x >= x_t``: the later one is never older, its weight ``0.5**(age/half_life)``
    is never smaller (``pow`` is monotone at any practical half-life: neighbouring ages differ in weight by about
    ``ln 2 / half_life`` relative, far above one ulp) and rounded multiplication is monotone, so the later product
    is at least as large. The kept values are strictly decreasing in time, so on stationary data the front stays
    small (about ``ln N`` entries for i.i.d. values); a steadily falling series keeps every entry (still exact).

    Values must be non-negative (NaN allowed), as the tracker's absolute changes are: for negative values a later,
    equal entry is not the larger product. An ``inf`` whose weight underflows to 0 (age beyond about
    ``1075 * half_life``) gives NaN in the closed form but ``inf`` here; unreachable at the tracker's half-lives.
    """

    def __init__(self) -> None:
        """Starts with an empty series."""
        self._idx = np.empty(0, dtype=np.int64)
        self._x = np.empty(0, dtype=np.float64)

    def __len__(self) -> int:
        """Number of entries kept."""
        return self._x.size

    def push(self, x: np.ndarray, start: int) -> None:
        """Appends ``x`` (1-D float64, NaN allowed) as series positions ``start, start + 1, ...``."""
        ok = ~np.isnan(x)
        if not ok.any():
            return
        vals = x[ok]
        idx = np.flatnonzero(ok).astype(np.int64) + start
        later = np.empty_like(vals)
        later[-1] = -np.inf
        later[:-1] = np.maximum.accumulate(vals[:0:-1])[::-1]
        keep = vals > later
        older = self._x > vals.max()
        self._idx = np.concatenate([self._idx[older], idx[keep]])
        self._x = np.concatenate([self._x[older], vals[keep]])

    def value(self, n: int, half_life: int) -> float:
        """``decayed_max`` of the first ``n`` pushed positions (``n`` = every position pushed so far)."""
        if not self._x.size:
            return float("nan")
        age = n - 1 - self._idx
        return float(np.max(self._x * 0.5 ** (age / half_life)))


class _Series:
    """Running ``_stats`` for one pooled change series."""

    def __init__(self) -> None:
        self.max = float("nan")
        self.sorted = np.empty(0, dtype=np.float64)
        self.front = DecayedMaxFront()

    def push(self, x: np.ndarray, start: int) -> None:
        valid = x[~np.isnan(x)]
        if valid.size:
            m = float(valid.max())
            self.max = m if np.isnan(self.max) else max(self.max, m)
            new = np.sort(valid)
            self.sorted = np.insert(self.sorted, np.searchsorted(self.sorted, new), new)
        self.front.push(x, start)

    def stats(self, n: int, half_life: int) -> dict[str, float]:
        if not self.sorted.size:
            return dict.fromkeys(STATS, float("nan"))
        return {
            "max": self.max,
            "p99": percentile_sorted(self.sorted, 99),
            "p95": percentile_sorted(self.sorted, 95),
            "decayed_max": self.front.value(n, half_life),
        }


def _window_changes(log: TrackerLog, lo: int, hi: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Change arrays and sparse-event mask for rows ``[lo, hi)``, equal to rows ``lo:hi`` of the full-log ones.

    Row ``lo - 1`` is included in the computation so the window's first consecutive change (and its done flags)
    match the full log; it is then dropped.
    """
    first = max(lo - 1, 0)
    sub = TrackerLog(
        log.names,
        log.kinds,
        log.f[first:hi],
        log.f0[first:hi],
        log.terminated[first:hi],
        log.truncated[first:hi],
        log.dt,
        log.timestep0,
    )
    skip = lo - first
    changes = {"consecutive": consecutive_abs_df(sub)[skip:], "action": action_abs_df(sub)[skip:]}
    return changes, sparse_event_mask(sub)[skip:]


def _finite_max(x: np.ndarray) -> float:
    finite = x[~np.isnan(x)]
    return float(finite.max()) if finite.size else float("nan")


class IncrementalSummary:
    """``summarize`` for a growing log, updated per call from the new rows only.

    Successive ``update(log, upto, rollout_start)`` calls with non-decreasing ``upto`` on the same growing log
    return dicts equal key for key and bit for bit to ``summarize(log, upto, half_life, analytic_ranges,
    rollout_start)``. Max and ranges are running extremes; the decayed max uses ``DecayedMaxFront``; percentiles
    keep every finite value of each series sorted and read the order statistics with ``percentile_sorted``.

    Memory: the sorted series hold one float64 per finite pooled value, so about ``2 kinds x 2 variants x n
    components x 8`` bytes per pooled step (``n_envs`` per row); without a sparse component both variants are the
    same series and share storage, halving that. Per call, merging new values into a sorted series copies it once,
    so the work is linear in rows so far but only as a memory copy; everything else is proportional to the new rows.

    ``rollout_max`` is read from the new rows when ``rollout_start`` is at or past the previous ``upto`` (the
    callback's case) and from the running max when it is 0 (``plots.tracker_curves``); any other start recomputes
    over rows ``[rollout_start, upto)``, still exact.
    """

    def __init__(
        self,
        names: Sequence[str],
        kinds: Sequence[str],
        half_life: int,
        analytic_ranges: Mapping[str, float] | None,
    ) -> None:
        """Sets up empty running state.

        Args:
            names: Component names, as in the log.
            kinds: ``"dense"`` or ``"sparse"`` per component, as in the log.
            half_life: Half-life in pooled steps for the decayed max.
            analytic_ranges: Analytic ``max f - min f`` per dense component, or None.
        """
        self.names = list(names)
        self.kinds = list(kinds)
        self.half_life = half_life
        self.analytic_ranges = analytic_ranges
        self._has_sparse = "sparse" in self.kinds
        self._upto = 0
        self._n_envs: int | None = None
        n = len(self.names)
        self._series: dict[tuple[str, str], list[_Series]] = {}
        for kind in KINDS:
            self._series[(kind, "all")] = [_Series() for _ in range(n)]
            # With no sparse component the event mask is all False, so the two variants are the same series.
            self._series[(kind, "exclude_sparse_events")] = (
                [_Series() for _ in range(n)] if self._has_sparse else self._series[(kind, "all")]
            )
        self._fmin = np.full(n, np.inf)
        self._fmax = np.full(n, -np.inf)

    def update(self, log: TrackerLog, upto: int, rollout_start: int = 0) -> dict[str, float]:
        """Adds rows ``[previous upto, upto)`` of ``log`` and returns ``summarize``'s dict for rows ``[0, upto)``.

        Args:
            log: The growing log; rows before the previous ``upto`` must be unchanged since the last call.
            upto: Number of leading rows to include; never less than the previous call's.
            rollout_start: First row of the current rollout, for ``rollout_max``.

        Returns:
            The same flat metric dict as ``summarize``.

        Raises:
            ValueError: If ``upto`` decreases or exceeds the log, ``rollout_start`` is negative, or the log's names,
                kinds or env count differ from earlier calls.
        """
        if log.names != self.names:
            raise ValueError(f"log names {log.names} differ from {self.names}")
        if log.kinds != self.kinds:
            raise ValueError(f"log kinds {log.kinds} differ from {self.kinds}")
        if upto < self._upto or upto > len(log.f):
            raise ValueError(f"upto={upto} must be in [{self._upto}, {len(log.f)}]")
        if rollout_start < 0:
            raise ValueError(f"rollout_start={rollout_start} must be non-negative")
        n_envs = log.f.shape[1]
        if self._n_envs is None:
            self._n_envs = n_envs
        elif n_envs != self._n_envs:
            raise ValueError(f"log has {n_envs} envs, earlier calls had {self._n_envs}")

        lo = self._upto
        changes, event = _window_changes(log, lo, upto)
        variants = {}
        for kind in KINDS:
            x = changes[kind]
            if self._has_sparse:
                y = x.copy()
                y[event] = np.nan
            else:
                y = x
            variants[(kind, "all")], variants[(kind, "exclude_sparse_events")] = x, y
        if upto > lo:
            for key, x in variants.items():
                if key[1] == "exclude_sparse_events" and not self._has_sparse:
                    continue
                for i, series in enumerate(self._series[key]):
                    series.push(pooled(x[..., i]), lo * n_envs)
            f = pooled(log.f[lo:upto].astype(np.float64))
            self._fmin = np.minimum(self._fmin, f.min(axis=0))
            self._fmax = np.maximum(self._fmax, f.max(axis=0))
        self._upto = upto

        tails = self._rollout_tails(log, variants, lo, upto, rollout_start)
        return self._assemble(upto * n_envs, tails)

    def _rollout_tails(
        self,
        log: TrackerLog,
        variants: dict[tuple[str, str], np.ndarray],
        lo: int,
        upto: int,
        rollout_start: int,
    ) -> dict[tuple[str, str], np.ndarray | None]:
        """Change arrays for rows ``[rollout_start, upto)`` per series key, or None to use the running max."""
        if rollout_start == 0:
            return dict.fromkeys(variants)
        if rollout_start >= lo:
            return {k: x[rollout_start - lo :] for k, x in variants.items()}
        changes, event = _window_changes(log, rollout_start, upto)
        out: dict[tuple[str, str], np.ndarray | None] = {}
        for kind in KINDS:
            y = changes[kind].copy()
            y[event] = np.nan
            out[(kind, "all")], out[(kind, "exclude_sparse_events")] = changes[kind], y
        return out

    def _assemble(self, n_pooled: int, tails: Mapping[tuple[str, str], np.ndarray | None]) -> dict[str, float]:
        """Builds the metric dict in ``summarize``'s key order."""
        out: dict[str, float] = {}
        observed = {}
        for i, name in enumerate(self.names):
            observed[name] = float(self._fmax[i] - self._fmin[i]) if n_pooled else float("nan")
            out[f"tracker/range/{name}"] = observed[name]
        dense_names = [n for n, k in zip(self.names, self.kinds, strict=True) if k == "dense"]
        for kind in KINDS:
            for variant in VARIANTS:
                series = self._series[(kind, variant)]
                tail = tails[(kind, variant)]
                per_comp = {}
                for i, name in enumerate(self.names):
                    per_comp[name] = series[i].stats(n_pooled, self.half_life)
                    for stat in STATS:
                        out[f"tracker/{kind}/{variant}/{stat}/{name}"] = per_comp[name][stat]
                    rollout_max = per_comp[name]["max"] if tail is None else _finite_max(tail[..., i])
                    out[f"tracker/{kind}/{variant}/rollout_max/{name}"] = rollout_max
                for stat in STATS:
                    stat_vals = {n: per_comp[n][stat] for n in dense_names}
                    gains = {"kc_observed": _kc(stat_vals, {n: observed[n] for n in dense_names})}
                    if self.analytic_ranges is not None:
                        gains["kc_analytic"] = _kc(stat_vals, {n: self.analytic_ranges[n] for n in dense_names})
                    for label, kc in gains.items():
                        for n, v in kc.items():
                            out[f"tracker/{kind}/{variant}/{stat}/{label}/{n}"] = v
        return out


def analytic_reference(csv_path: Path, task: str) -> dict[str, dict[str, float]]:
    """Reads per-dense-component analytic ``range``, ``max_abs_df`` and ``k_c`` for ``task`` from the spec-1 CSV."""
    out: dict[str, dict[str, float]] = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["task"] != task:
                continue
            out[row["component"]] = {
                "range": float(row["range_max"]) - float(row["range_min"]),
                "max_abs_df": float(row["max_abs_df"]),
                "k_c": float(row["k_c"]),
            }
    return out
