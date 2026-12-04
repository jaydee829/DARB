"""Figures for arm comparisons and passive-tracker diagnostics (spec 2).

Each function returns a matplotlib ``Figure``; the caller saves it with a sidecar.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from darb.analysis import curve_band
from darb.tracker_log import STATS, load_log, summarize


def _iqm_over_runs(x: np.ndarray) -> np.ndarray:
    """IQM across runs (axis 0) per point, ignoring NaN runs; NaN where no run is finite."""
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        col = x[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            out[j] = stats.trim_mean(col, 0.25)
    return out


def plot_learning_curves(steps: np.ndarray, curves_by_arm: Mapping[str, np.ndarray], title: str) -> Figure:
    """IQM eval return per arm with a bootstrap band.

    Args:
        steps: Eval steps, shape ``(P,)``.
        curves_by_arm: Arm name to returns of shape ``(n_seeds, P)``.
        title: Axes title.
    """
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    for arm, curves in curves_by_arm.items():
        mid, lo, hi = curve_band(curves)
        ax.plot(steps, mid, label=arm)
        ax.fill_between(steps, lo, hi, alpha=0.25)
    ax.set(title=title, xlabel="env steps", ylabel="eval return (IQM)")
    ax.legend()
    return fig


def tracker_curves(
    log_paths: Sequence[Path],
    half_life: int,
    analytic_ranges: Mapping[str, float] | None,
    every: int,
) -> dict[str, np.ndarray]:
    """Replays ``summarize`` at every ``every`` rows of each run's tracker log.

    Rows are per-env steps, so the returned ``steps`` are ``timestep0 + rows * n_envs`` and line up with eval
    steps. The final row is always included.

    Returns:
        ``{"steps": (P,), <metric key>: (n_runs, P)}``.

    Raises:
        ValueError: If the runs differ in length, env count or timestep0.
    """
    logs = [load_log(p) for p in log_paths]
    T, E = logs[0].f.shape[:2]
    if any(lg.f.shape[:2] != (T, E) or lg.timestep0 != logs[0].timestep0 for lg in logs):
        raise ValueError("tracker logs must share length, env count and timestep0")
    rows = list(range(every, T, every)) + [T]
    per_run = [[summarize(lg, r, half_life, analytic_ranges) for r in rows] for lg in logs]
    out: dict[str, np.ndarray] = {"steps": logs[0].timestep0 + np.array(rows) * E}
    for key in per_run[0][0]:
        out[key] = np.array([[pt[key] for pt in run] for run in per_run])
    return out


def _line(ax: Axes, steps: np.ndarray, y: np.ndarray, label: str, **kw) -> None:
    ax.plot(steps, y, label=label, **kw)


def plot_shadow_kc(curves: dict[str, np.ndarray], analytic_kc: Mapping[str, float], kind: str, variant: str) -> Figure:
    """Tracker-implied ``k_c`` per statistic (IQM across runs), with the analytic ``k_c`` dashed.

    Uses the ``kc_analytic`` series (tracked statistic over the analytic range) when present, which is like for
    like with the analytic ``k_c``; otherwise ``kc_observed``.
    """
    label = "kc_analytic" if any("/kc_analytic/" in k for k in curves) else "kc_observed"
    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True).ravel()
    for ax, stat in zip(axes, STATS, strict=True):
        for comp in analytic_kc:
            _line(ax, curves["steps"], _iqm_over_runs(curves[f"tracker/{kind}/{variant}/{stat}/{label}/{comp}"]), comp)
        for line, (comp, kc) in zip(list(ax.get_lines()), analytic_kc.items(), strict=True):
            ax.axhline(kc, linestyle="--", color=line.get_color(), label=f"{comp} analytic")
        ax.set(title=stat, xlabel="env steps", ylabel="k_c")
    axes[0].legend()
    fig.suptitle(f"{kind} / {variant}")
    return fig


def plot_gradient_match(curves: dict[str, np.ndarray], analytic_max_df: Mapping[str, float], variant: str) -> Figure:
    """Tracked action-driven max |df| over the analytic max |df| per dense component; 1 is a tight bound."""
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    for comp, bound in analytic_max_df.items():
        _line(ax, curves["steps"], _iqm_over_runs(curves[f"tracker/action/{variant}/max/{comp}"] / bound), comp)
    ax.axhline(1.0, linestyle="--", color="k")
    ax.set(title=f"gradient match ({variant})", xlabel="env steps", ylabel="tracked max / analytic max")
    ax.legend()
    return fig


def plot_consecutive_vs_action(curves: dict[str, np.ndarray], variant: str) -> Figure:
    """Ratio consecutive over action-driven per statistic (top row) and of ``kc_observed`` (bottom row)."""
    prefix = f"tracker/consecutive/{variant}/max/kc_observed/"
    comps = [k.removeprefix(prefix) for k in curves if k.startswith(prefix)]
    fig = Figure(figsize=(14, 6), layout="constrained")
    axes = fig.subplots(2, len(STATS), sharex=True)
    for col, stat in enumerate(STATS):
        for row, mid in enumerate((f"{stat}", f"{stat}/kc_observed")):
            ax = axes[row, col]
            for comp in comps:
                num = curves[f"tracker/consecutive/{variant}/{mid}/{comp}"]
                den = curves[f"tracker/action/{variant}/{mid}/{comp}"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    _line(ax, curves["steps"], _iqm_over_runs(num / den), comp)
            ax.axhline(1.0, linestyle="--", color="k")
            ax.set(
                title=f"{stat}" + (" k_c observed" if row else ""), xlabel="env steps", ylabel="consecutive / action"
            )
    axes[0, 0].legend()
    return fig
