"""Pre-registered pairwise arm comparisons: per-task measures, pooled equivalence, and stability (spec 4).

Statistics come from ``darb.analysis``; this module only chooses which per-seed scores to compare. Per-seed arrays
are paired by row, and every difference is ``arm - reference``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from darb.analysis import (
    CI,
    default_improved,
    iqm,
    normalization_points,
    normalize,
    paired_bootstrap_iqm_diff,
    paired_stratified_bootstrap_iqm_diff,
    per_seed_scores,
    rolling_mean,
    signed_rank,
    steps_to_convergence,
    steps_to_threshold,
    threshold,
)
from darb.callbacks import VALUE_DIAGNOSTICS

EQUIVALENCE_CI = 0.90
MEASURES = ("auc", "final", "steps_to_threshold", "steps_to_convergence", "norm_auc")
STABILITY_MEASURES = ("largest_fall", "explained_variance")
_NAN = float("nan")


@dataclass(frozen=True)
class Comparison:
    """One configured pairwise comparison.

    Attributes:
        arm: Arm under test.
        reference: Arm it is compared against.
        equivalence_margin: Half-width of the equivalence region on the normalized-AUC scale, or None for no test.
        stability: Whether to also report the stability measures.
    """

    arm: str
    reference: str
    equivalence_margin: float | None = None
    stability: bool = False


@dataclass(frozen=True)
class TaskCurves:
    """Eval curves for every arm on one task.

    Attributes:
        steps: Eval steps shared by all arms.
        curves: Arm to ``(n_seeds, P)`` eval returns, row ``i`` being the same seed in every arm.
        budget: Training budget in environment steps.
        explained_variance: Arm to ``(n_seeds,)`` per-run mean value explained variance, for arms that logged it.
    """

    steps: np.ndarray
    curves: Mapping[str, np.ndarray]
    budget: int
    explained_variance: Mapping[str, np.ndarray] = field(default_factory=dict)


def largest_fall(curve: np.ndarray) -> float:
    """Largest drop of the rolling-mean curve below its best value so far (0 for a curve that never falls)."""
    smooth = rolling_mean(curve)
    return float(np.max(np.maximum.accumulate(smooth) - smooth))


def load_explained_variance(run_dirs: Sequence[Path]) -> np.ndarray:
    """Per-run mean of the logged value explained variance, ignoring NaN updates.

    SB3 reports NaN when the returns are constant, so a few NaN updates are expected.

    Raises:
        ValueError: If a run's updates are all NaN; the message names the run directory.
    """
    out = []
    for d in run_dirs:
        ev = pd.read_csv(Path(d) / VALUE_DIAGNOSTICS)["explained_variance"].to_numpy(dtype=float)
        if np.isnan(ev).all():
            raise ValueError(f"explained variance is NaN at every update in {d}")
        out.append(float(np.nanmean(ev)))
    return np.array(out)


def _seed_values(data: TaskCurves, arm: str, default_arm: str) -> dict[str, np.ndarray | None]:
    """Per-seed value of every measure for one arm; None where it is undefined (no scale, default did not improve)."""
    default = np.asarray(data.curves[default_arm], dtype=float)
    curves = np.asarray(data.curves[arm], dtype=float)
    scores = per_seed_scores(curves, data.steps, data.budget)
    stc = np.array([steps_to_convergence(data.steps, row, data.budget)[0] for row in curves])
    stt = None
    if default_improved(default):
        thr = threshold(default)
        stt = np.array([steps_to_threshold(data.steps, row, thr, data.budget)[0] for row in curves])
    points = normalization_points(data.curves, default_arm)
    norm_auc = largest = None
    if points is not None:
        norm_auc = normalize(scores["auc"], *points)
        largest = np.array([largest_fall(normalize(row, *points)) for row in curves])
    return {
        "auc": scores["auc"],
        "final": scores["final"],
        "steps_to_threshold": stt,
        "steps_to_convergence": stc,
        "norm_auc": norm_auc,
        "largest_fall": largest,
    }


def _defined(v: np.ndarray | None) -> np.ndarray:
    assert v is not None  # callers pass only measures that exist whenever the task has a scale
    return v


def _require_explained_variance(task: str, data: TaskCurves, comparison: Comparison) -> None:
    for arm in (comparison.arm, comparison.reference):
        if arm not in data.explained_variance:
            raise ValueError(f"explained variance is missing for task {task!r}, arm {arm!r}")


def _pair_row(
    task: str, comparison: Comparison, measure: str, ref: np.ndarray | None, arm: np.ndarray | None, n_seeds: int
) -> dict:
    row = {"task": task, "arm": comparison.arm, "reference": comparison.reference, "measure": measure}
    if ref is None or arm is None:
        return (
            row
            | dict.fromkeys(("arm_iqm", "reference_iqm", "diff", "diff_low", "diff_high", "wilcoxon_p"), _NAN)
            | {"n_seeds": n_seeds}
        )
    diff, lo, hi = paired_bootstrap_iqm_diff(ref, arm)
    return row | {
        "arm_iqm": iqm(arm),
        "reference_iqm": iqm(ref),
        "diff": diff,
        "diff_low": lo,
        "diff_high": hi,
        "wilcoxon_p": signed_rank(ref, arm)[1],
        "n_seeds": n_seeds,
    }


def pairwise_rows(task: str, data: TaskCurves, comparison: Comparison, default_arm: str) -> list[dict]:
    """One row per measure comparing ``comparison.arm`` with ``comparison.reference`` on one task (95% interval).

    The threshold and the normalization scale always come from ``default_arm``, whatever the reference is.
    Steps to threshold is NaN when the default arm did not improve, and the normalized measures (``norm_auc``,
    ``largest_fall``) are NaN when the task has no scale; the other measures are still reported.
    ``explained_variance`` is as logged.
    """
    if comparison.stability:
        _require_explained_variance(task, data, comparison)
    arm_vals = _seed_values(data, comparison.arm, default_arm)
    ref_vals = _seed_values(data, comparison.reference, default_arm)
    n = len(data.curves[comparison.arm])
    rows = [_pair_row(task, comparison, m, ref_vals[m], arm_vals[m], n) for m in MEASURES]
    if comparison.stability:
        rows.append(_pair_row(task, comparison, "largest_fall", ref_vals["largest_fall"], arm_vals["largest_fall"], n))
        ev = data.explained_variance
        rows.append(_pair_row(task, comparison, "explained_variance", ev[comparison.reference], ev[comparison.arm], n))
    return rows


def pooled_rows(
    tasks: Mapping[str, TaskCurves],
    comparison: Comparison,
    default_arm: str,
    unanalyzed: Sequence[str] = (),
) -> list[dict]:
    """Cross-task pooled IQM differences (arm minus reference), with 95% and 90% intervals from the same resamples.

    ``equivalent`` (on the ``norm_auc`` row, when a margin is set) says the 90% interval of the pooled normalized-AUC
    difference lies strictly inside the margin, the two one-sided test at the 5% level. True means the arms are
    shown to be practically equal; False means only "not shown", not "different".

    The test is pre-registered over every configured task, so ``equivalent`` is None unless all of them were pooled:
    tasks with no normalization scale are left out of every measure and listed in ``excluded_tasks``, and configured
    tasks the caller did not analyze (``unanalyzed``) are listed in ``unanalyzed_tasks``. The intervals stay filled.
    ``explained_variance`` pools the same tasks as the other measures.

    Args:
        tasks: Curves of the analyzed tasks.
        comparison: The comparison to pool.
        default_arm: Arm that supplies thresholds and normalization scales.
        unanalyzed: Configured tasks missing from ``tasks`` because the caller left them out.

    Raises:
        ValueError: If no task has a normalization scale, or, with ``stability``, if either arm lacks explained
            variance on any task.
    """
    if comparison.stability:
        for task, data in tasks.items():
            _require_explained_variance(task, data, comparison)
    scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    excluded = []
    for task, data in tasks.items():
        arm_vals = _seed_values(data, comparison.arm, default_arm)
        if arm_vals["norm_auc"] is None:
            excluded.append(task)
            continue
        ref_vals = _seed_values(data, comparison.reference, default_arm)
        points = normalization_points(data.curves, default_arm)
        assert points is not None  # norm_auc exists only when the task has a scale
        ref_auc, arm_auc = _defined(ref_vals["norm_auc"]), _defined(arm_vals["norm_auc"])
        measures: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "norm_auc": (ref_auc, arm_auc),
            "norm_final": (
                normalize(_defined(ref_vals["final"]), *points),
                normalize(_defined(arm_vals["final"]), *points),
            ),
        }
        if comparison.stability:
            measures["largest_fall"] = (_defined(ref_vals["largest_fall"]), _defined(arm_vals["largest_fall"]))
        for measure, pair in measures.items():
            scores.setdefault(measure, {})[task] = pair
    if not scores:
        raise ValueError(f"no task has a normalization scale for {comparison.arm} vs {comparison.reference}")
    if comparison.stability:
        scores["explained_variance"] = {
            t: (d.explained_variance[comparison.reference], d.explained_variance[comparison.arm])
            for t, d in tasks.items()
            if t in scores["norm_auc"]
        }
    margin = comparison.equivalence_margin
    complete = not excluded and not unanalyzed
    rows = []
    for measure, by_task in scores.items():
        ref = {t: v[0] for t, v in by_task.items()}
        arm = {t: v[1] for t, v in by_task.items()}
        diff, lo, hi = paired_stratified_bootstrap_iqm_diff(ref, arm, ci=CI)
        _, lo90, hi90 = paired_stratified_bootstrap_iqm_diff(ref, arm, ci=EQUIVALENCE_CI)
        tested = margin is not None and measure == "norm_auc" and complete
        equivalent = bool(-margin < lo90 and hi90 < margin) if tested else None
        rows.append(
            {
                "arm": comparison.arm,
                "reference": comparison.reference,
                "measure": measure,
                "diff": diff,
                "diff_low": lo,
                "diff_high": hi,
                "diff_low_90": lo90,
                "diff_high_90": hi90,
                "equivalence_margin": margin,
                "equivalent": equivalent,
                "n_tasks": len(by_task),
                "excluded_tasks": ";".join(sorted(excluded)),
                "unanalyzed_tasks": ";".join(sorted(unanalyzed)),
            }
        )
    return rows
