"""Figures for arm comparisons and passive-tracker diagnostics (spec 2).

Each function returns a matplotlib ``Figure``; the caller saves it with a sidecar. Figures follow one house style:
plain-language labels, step axes from 0 (tracker figures from the tick at or below the first summary), shared bounds for panels of one metric, one legend below multi-panel
figures, faint dashed grey grids.
"""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter
from matplotlib.typing import LineStyleType
from scipy import stats

from darb.analysis import CI, curve_band
from darb.tracker_log import STATS, IncrementalSummary, load_log

COMPONENT_LABELS = {
    "forward": "Forward Progress",
    "ctrl": "Control Cost",
    "survive": "Survival",
    "contact": "Contact Cost",
    "angle": "Pole Angle",
    "position": "Cart Position",
    "right_lane": "Right Lane",
    "high_speed": "High Speed",
    "collision": "Collision",
}
ARM_LABELS = {
    "default": "Default Weights",
    "analytic": "Analytic DARB",
    "online": "Online DARB",
    "online_averaged": "Online DARB (Averaged)",
}
# One color per arm in every figure. Purple rather than the cycle's red for the fourth, which is hard to tell from
# green with red-green color blindness.
ARM_COLORS = {"default": "C0", "analytic": "C1", "online": "C2", "online_averaged": "C4"}
REFERENCE_STYLES: dict[str, LineStyleType] = {"analytic": "--", "default": ":"}
STAT_LABELS = {"max": "Max", "p99": "99th Percentile", "p95": "95th Percentile", "decayed_max": "Decayed Max"}
KIND_LABELS = {"action": "Action-Driven", "consecutive": "Consecutive"}
VARIANT_LABELS = {"all": "All Steps", "exclude_sparse_events": "Sparse-Event Steps Excluded"}
STAT_STYLES: dict[str, LineStyleType] = dict(zip(STATS, ("-", "--", ":", "-."), strict=True))
KIND_STYLES: dict[str, LineStyleType] = {"action": "-", "consecutive": "--"}
STEPS_LABEL = "Environment Steps"
KINDS = ("action", "consecutive")


def label(name: str, table: Mapping[str, str]) -> str:
    """Display name for a config identifier, falling back to title case."""
    return table.get(name, name.replace("_", " ").title())


def _stat_label(stat: str, half_life: int | None) -> str:
    text = label(stat, STAT_LABELS)
    if stat == "decayed_max" and half_life is not None:
        text += f" (Half-Life {EngFormatter(sep='')(half_life)} Steps)"
    return text


def _style(ax: Axes, x0: float = 0.0) -> None:
    ax.grid(True, color="0.8", linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set(visible=True, color="black", linewidth=0.8)
    ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    # Start at the nearest major tick at or below the first data point, so the left edge is labeled; the tick
    # spacing can change once the limit moves, so settle it.
    left = x0
    for _ in range(3):
        ax.set_xlim(left=left)
        below = [t for t in ax.get_xticks() if t <= x0]
        if not below or below[-1] == left:
            break
        left = below[-1]


def _reference(ax: Axes, y: float) -> None:
    ax.axhline(y, color="black", linestyle=(0, (1, 1.5)), linewidth=1.0, zorder=1.5)


def _legend_below(fig: Figure, handles: list[Line2D]) -> None:
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 4), frameon=False)


def _arm_colors(arms: Iterable[str]) -> dict[str, str]:
    """Fixed colors when every arm has one, else the color cycle in order, so no two arms share a color."""
    arms = list(arms)
    if set(arms) <= set(ARM_COLORS):
        return {arm: ARM_COLORS[arm] for arm in arms}
    return {arm: f"C{i}" for i, arm in enumerate(arms)}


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
    """IQM evaluation return per arm with a percentile-bootstrap band.

    Args:
        steps: Eval steps, shape ``(P,)``.
        curves_by_arm: Arm name to returns of shape ``(n_seeds, P)``.
        title: Axes title (the task).
    """
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    colors = _arm_colors(curves_by_arm)
    for arm, curves in curves_by_arm.items():
        mid, lo, hi = curve_band(curves)
        ax.plot(steps, mid, color=colors[arm], label=label(arm, ARM_LABELS))
        ax.fill_between(steps, lo, hi, alpha=0.2, color=colors[arm], linewidth=0)
    ax.set(title=title, xlabel=STEPS_LABEL, ylabel=f"Evaluation Return (IQM, {CI:.0%} Bootstrap CI)")
    _style(ax)
    ax.legend(frameon=False)
    return fig


def plot_weight_trajectories(
    steps: np.ndarray,
    applied_by_arm: Mapping[str, np.ndarray],
    names: Sequence[str],
    references: Mapping[str, Mapping[str, float]],
    title: str,
) -> Figure:
    """Reward weights set during training, one panel per dense component, with fixed-weight arms as reference lines.

    Weights are drawn as steps because each one holds until the next update.

    Args:
        steps: Training steps at which weights were set, shape ``(P,)``. Bands resample every point at once, so thin
            long schedules first (``darb.weight_analysis.load_applied_weights``).
        applied_by_arm: Online arm name to weights of shape ``(n_seeds, P, n)``.
        names: Dense component names, in the order of the last axis.
        references: Fixed-weight arm (``analytic`` or ``default``) to its weight per component.
        title: The task.
    """
    fig = Figure(figsize=(max(4.5 * len(names), 8), 4.2), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(names), sharex=True, sharey=True))
    colors = _arm_colors([*applied_by_arm, *references])
    for i, (ax, name) in enumerate(zip(axes, names, strict=True)):
        for arm, applied in applied_by_arm.items():
            mid, lo, hi = curve_band(applied[..., i])
            ax.plot(steps, mid, color=colors[arm], drawstyle="steps-post")
            ax.fill_between(steps, lo, hi, step="post", alpha=0.2, color=colors[arm], linewidth=0)
        for arm, weights in references.items():
            ax.axhline(weights[name], color=colors[arm], linestyle=REFERENCE_STYLES[arm])
        ax.set(title=label(name, COMPONENT_LABELS), xlabel=STEPS_LABEL)
        _style(ax)
    axes[0].set_ylabel(f"Reward Weight (IQM, {CI:.0%} Bootstrap CI)")
    fig.suptitle(f"{title}: Reward Weights During Training")
    handles = [Line2D([], [], color=colors[a], label=label(a, ARM_LABELS)) for a in applied_by_arm]
    handles += [
        Line2D([], [], color=colors[a], linestyle=REFERENCE_STYLES[a], label=label(a, ARM_LABELS)) for a in references
    ]
    _legend_below(fig, handles)
    return fig


def tracker_curves(
    log_paths: Sequence[Path],
    half_life: int,
    analytic_ranges: Mapping[str, float] | None,
    every: int,
) -> dict[str, np.ndarray]:
    """Summarizes each run's tracker log at every ``every`` rows, as ``summarize`` would.

    The replay uses one ``IncrementalSummary`` per log, which returns ``summarize``'s values bit for bit. Rows are
    per-env steps, so the returned ``steps`` are ``timestep0 + rows * n_envs`` and line up with eval steps. The final
    row is always included.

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
    per_run = []
    for lg in logs:
        inc = IncrementalSummary(lg.names, lg.kinds, half_life, analytic_ranges)
        per_run.append([inc.update(lg, r) for r in rows])
    out: dict[str, np.ndarray] = {"steps": logs[0].timestep0 + np.array(rows) * E}
    for key in per_run[0][0]:
        out[key] = np.array([[pt[key] for pt in run] for run in per_run])
    return out


def plot_df_vs_bound(
    curves: dict[str, np.ndarray],
    analytic_max_df: Mapping[str, float],
    variant: str,
    title: str,
    half_life: int | None = None,
) -> Figure:
    """Tracked per-step reward change over the analytic bound, one panel per dense component.

    Color is the statistic, line style the kind of change (action-driven solid, consecutive dashed); 1 means the
    tracked statistic reaches the spec-1 bound. IQM across runs.
    """
    comps = list(analytic_max_df)
    fig = Figure(figsize=(4.5 * len(comps), 4.2), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(comps), sharex=True, sharey=True))
    colors = {stat: f"C{i}" for i, stat in enumerate(STATS)}
    for ax, comp in zip(axes, comps, strict=True):
        _reference(ax, 1.0)
        for kind in KINDS:
            for stat in STATS:
                y = _iqm_over_runs(curves[f"tracker/{kind}/{variant}/{stat}/{comp}"] / analytic_max_df[comp])
                ax.plot(curves["steps"], y, color=colors[stat], linestyle=KIND_STYLES[kind])
        ax.set(title=label(comp, COMPONENT_LABELS), xlabel=STEPS_LABEL)
        _style(ax, curves["steps"][0])
    axes[0].set_ylabel(r"Tracked / Analytic Max $|\Delta f|$")
    fig.suptitle(f"{title}: Per-Step Reward Change vs Analytic Bound ({label(variant, VARIANT_LABELS)}, IQM)")
    handles = [Line2D([], [], color=colors[s], label=_stat_label(s, half_life)) for s in STATS]
    handles += [Line2D([], [], color="0.3", linestyle=KIND_STYLES[k], label=label(k, KIND_LABELS)) for k in KINDS]
    handles.append(Line2D([], [], color="black", linestyle=(0, (1, 1.5)), label="Analytic Bound"))
    _legend_below(fig, handles)
    return fig


def plot_kc_error(
    curves: dict[str, np.ndarray],
    analytic_kc: Mapping[str, float],
    variant: str,
    title: str,
    half_life: int | None = None,
) -> Figure:
    """Tracker-implied ``k_c`` minus the analytic ``k_c``; columns are the kind of change, rows the range basis.

    Color is the component, line style the statistic. The analytic-range row isolates the tracked change statistic;
    the observed-range row also estimates the range, as a black-box method must. IQM across runs.
    """
    bases = [("kc_analytic", "Analytic Range"), ("kc_observed", "Observed Range")]
    fig = Figure(figsize=(10, 7.5), layout="constrained")
    axes = fig.subplots(len(bases), len(KINDS), sharex=True, sharey=True, squeeze=False)
    colors = {comp: f"C{i}" for i, comp in enumerate(analytic_kc)}
    for r, (basis, basis_label) in enumerate(bases):
        for c, kind in enumerate(KINDS):
            ax = axes[r, c]
            _reference(ax, 0.0)
            for comp, kc in analytic_kc.items():
                for stat in STATS:
                    y = _iqm_over_runs(curves[f"tracker/{kind}/{variant}/{stat}/{basis}/{comp}"]) - kc
                    ax.plot(curves["steps"], y, color=colors[comp], linestyle=STAT_STYLES[stat])
            ax.set_title(f"{label(kind, KIND_LABELS)} Change, {basis_label}")
            _style(ax, curves["steps"][0])
        axes[r, 0].set_ylabel(r"Tracked − Analytic $k_c$")
    for ax in axes[-1]:
        ax.set_xlabel(STEPS_LABEL)
    fig.suptitle(f"{title}: Tracker-Implied Controllability Gain Error ({label(variant, VARIANT_LABELS)}, IQM)")
    handles = [Line2D([], [], color=colors[c], label=label(c, COMPONENT_LABELS)) for c in analytic_kc]
    handles += [Line2D([], [], color="0.3", linestyle=STAT_STYLES[s], label=_stat_label(s, half_life)) for s in STATS]
    _legend_below(fig, handles)
    return fig
