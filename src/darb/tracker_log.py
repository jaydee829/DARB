"""Passive-tracker log format and gradient statistics.

One code path for both the live tracker summaries and offline replay, so metric keys and conventions are identical
in both. The log stores raw per-step component values; every statistic is derived from it.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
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
