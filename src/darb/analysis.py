"""Pre-registered analysis statistics for arm comparisons (spec 2, ADR-011).

IQM and percentile-bootstrap definitions follow Agarwal et al. (2021), "Deep RL at the Edge of the Statistical
Precipice", reimplemented on numpy and scipy because ``rliable`` does not install here. Inputs have seeds on
axis 0, and row ``i`` of every arm is the same seed (pairing).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

N_RESAMPLES = 10_000
RNG_SEED = 0
CI = 0.95
THRESHOLD_FRACTION = 0.9
CONVERGENCE_WINDOW = 3


def iqm(x: ArrayLike) -> float:
    """Interquartile mean: ``trim_mean(x, 0.25)`` over all values."""
    return float(stats.trim_mean(np.ravel(np.asarray(x, dtype=float)), 0.25))


def auc(steps: np.ndarray, returns: np.ndarray, budget: int) -> float:
    """Trapezoid area under an eval curve over [0, budget], divided by the budget (units: return).

    Raises:
        ValueError: If the curve does not start at step 0 and end at ``budget``.
    """
    if steps[0] != 0 or steps[-1] != budget:
        raise ValueError(f"steps must run from 0 to budget={budget}, got {steps[0]}..{steps[-1]}")
    return float(np.trapezoid(returns, steps) / budget)


def default_improved(default_curves: np.ndarray) -> bool:
    """Whether the default arm's final IQM is above its step-0 IQM.

    Steps to threshold is undefined for a task where it is not: the threshold then sits at or below the start, and
    every seed would "reach" it at step 0.
    """
    return iqm(default_curves[:, -1]) > iqm(default_curves[:, 0])


def threshold(default_curves: np.ndarray, fraction: float = THRESHOLD_FRACTION) -> float:
    """Default arm's step-0 IQM plus ``fraction`` of its step-0 to final IQM gap (sign-agnostic).

    Only meaningful when ``default_improved`` holds.
    """
    start, final = iqm(default_curves[:, 0]), iqm(default_curves[:, -1])
    return start + fraction * (final - start)


def steps_to_threshold(steps: np.ndarray, curve: np.ndarray, thr: float, budget: int) -> tuple[float, bool]:
    """First eval step with return >= ``thr``; unreached seeds count at the budget (conservative)."""
    hit = np.flatnonzero(np.asarray(curve) >= thr)
    if hit.size == 0:
        return float(budget), False
    return float(steps[hit[0]]), True


def rolling_mean(curve: np.ndarray, window: int = CONVERGENCE_WINDOW) -> np.ndarray:
    """Trailing mean over the last ``window`` eval points; the first points average what exists so far."""
    c = np.cumsum(np.asarray(curve, dtype=float))
    out = c.copy()
    out[window:] = c[window:] - c[:-window]
    return out / np.minimum(np.arange(1, len(c) + 1), window)


def steps_to_convergence(
    steps: np.ndarray,
    curve: np.ndarray,
    budget: int,
    fraction: float = THRESHOLD_FRACTION,
    window: int = CONVERGENCE_WINDOW,
) -> tuple[float, bool]:
    """First eval step where a seed's rolling mean reaches ``fraction`` of its own step-0 to best-rolling gain.

    Referenced to the run's own best rolling mean rather than its final value, so a curve that peaks and then sags
    converges at the peak. Defined on every task, unlike steps to threshold, but rewards an early low plateau: read
    it beside final return. A seed whose rolling mean never rises above its step-0 value counts at the budget and
    is reported as not improved.
    """
    smooth = rolling_mean(curve, window)
    gain = smooth.max() - smooth[0]
    if gain <= 0:
        return float(budget), False
    hit = np.flatnonzero(smooth >= smooth[0] + fraction * gain)
    return float(steps[hit[0]]), True


def _interval(stat: np.ndarray, ci: float) -> tuple[np.ndarray, np.ndarray]:
    tail = (1 - ci) / 2 * 100
    lo, hi = np.percentile(stat, [tail, 100 - tail], axis=0)
    return lo, hi


def _draw(n: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=(n_resamples, n))


def _iqm_rows(x: np.ndarray) -> np.ndarray:
    return stats.trim_mean(x, 0.25, axis=1)


def bootstrap_iqm(
    x: ArrayLike, n_resamples: int = N_RESAMPLES, rng_seed: int = RNG_SEED, ci: float = CI
) -> tuple[float, float, float]:
    """IQM with a percentile bootstrap interval, as ``(point, low, high)``."""
    x = np.asarray(x, dtype=float)
    idx = _draw(len(x), n_resamples, np.random.default_rng(rng_seed))
    lo, hi = _interval(_iqm_rows(x[idx]), ci)
    return iqm(x), float(lo), float(hi)


def paired_bootstrap_iqm_diff(
    default: ArrayLike,
    arm: ArrayLike,
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> tuple[float, float, float]:
    """``iqm(arm) - iqm(default)`` with one seed-index draw per resample applied to both arrays."""
    default, arm = np.asarray(default, dtype=float), np.asarray(arm, dtype=float)
    if default.shape != arm.shape:
        raise ValueError(f"paired arrays differ in shape: {default.shape} vs {arm.shape}")
    idx = _draw(len(default), n_resamples, np.random.default_rng(rng_seed))
    lo, hi = _interval(_iqm_rows(arm[idx]) - _iqm_rows(default[idx]), ci)
    return iqm(arm) - iqm(default), float(lo), float(hi)


def normalize(x: ArrayLike, start_iqm: float, final_iqm: float) -> np.ndarray:
    """Map the default arm's step-0 IQM to 0 and its final IQM to 1."""
    return (np.asarray(x, dtype=float) - start_iqm) / (final_iqm - start_iqm)


def _stratified_draws(sizes: Mapping[str, int], n_resamples: int, rng_seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    return {task: _draw(n, n_resamples, rng) for task, n in sizes.items()}


def _pooled_iqm(scores: Mapping[str, np.ndarray], draws: Mapping[str, np.ndarray]) -> np.ndarray:
    return _iqm_rows(np.concatenate([scores[t][draws[t]] for t in scores], axis=1))


def _pooled_point(scores: Mapping[str, np.ndarray]) -> float:
    return iqm(np.concatenate([np.asarray(v, dtype=float) for v in scores.values()]))


def stratified_bootstrap_iqm(
    scores: Mapping[str, np.ndarray],
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> tuple[float, float, float]:
    """Pooled-IQM bootstrap resampling seeds within each task, so every task keeps its seed count."""
    scores = {t: np.asarray(v, dtype=float) for t, v in scores.items()}
    draws = _stratified_draws({t: len(v) for t, v in scores.items()}, n_resamples, rng_seed)
    lo, hi = _interval(_pooled_iqm(scores, draws), ci)
    return _pooled_point(scores), float(lo), float(hi)


def paired_stratified_bootstrap_iqm_diff(
    default: Mapping[str, np.ndarray],
    arm: Mapping[str, np.ndarray],
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> tuple[float, float, float]:
    """Stratified pooled-IQM difference (arm minus default); each task's draw is shared by both arms."""
    if set(default) != set(arm):
        raise ValueError(f"task keys differ: {sorted(default)} vs {sorted(arm)}")
    default = {t: np.asarray(v, dtype=float) for t, v in default.items()}
    arm = {t: np.asarray(arm[t], dtype=float) for t in default}
    for t in default:
        if default[t].shape != arm[t].shape:
            raise ValueError(f"task {t!r}: paired arrays differ in shape")
    draws = _stratified_draws({t: len(v) for t, v in default.items()}, n_resamples, rng_seed)
    lo, hi = _interval(_pooled_iqm(arm, draws) - _pooled_iqm(default, draws), ci)
    return _pooled_point(arm) - _pooled_point(default), float(lo), float(hi)


def normalization_points(curves_by_arm: Mapping[str, np.ndarray], default_arm: str) -> tuple[float, float] | None:
    """``(start, top)`` for per-task normalization, or None when no arm improves on the start.

    ``start`` is the default arm's step-0 IQM. ``top`` is its final IQM when that is above ``start``; otherwise the
    best final IQM over all arms, so a task where the default fails still gets a scale. Uses only IQM levels, never
    the sign or size of an arm difference.
    """
    default = np.asarray(curves_by_arm[default_arm], dtype=float)
    start, default_final = iqm(default[:, 0]), iqm(default[:, -1])
    if default_final > start:
        return start, default_final
    best = max(iqm(np.asarray(c, dtype=float)[:, -1]) for c in curves_by_arm.values())
    return (start, best) if best > start else None


def per_seed_scores(curves: np.ndarray, steps: np.ndarray, budget: int) -> dict[str, np.ndarray]:
    """Per-seed ``auc`` (see ``auc``) and ``final`` (last eval point) scores."""
    curves = np.asarray(curves, dtype=float)
    return {"auc": np.array([auc(steps, row, budget) for row in curves]), "final": curves[:, -1]}


def seed_block_row(
    curves_by_arm: Mapping[str, np.ndarray],
    steps: np.ndarray,
    budget: int,
    default_arm: str,
    arm: str,
    max_width: float,
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> dict:
    """Normalized paired AUC difference for one arm, with the pre-registered extra-seed-block decision.

    ``add_block`` depends only on the CI width (or on no scale existing), never on the sign or size of the
    difference.
    """
    points = normalization_points(curves_by_arm, default_arm)
    nan = float("nan")
    if points is None:
        return {
            "arm": arm,
            "norm_start": nan,
            "norm_top": nan,
            "norm_auc_diff": nan,
            "norm_auc_diff_low": nan,
            "norm_auc_diff_high": nan,
            "norm_auc_ci_width": nan,
            "neither_improved": True,
            "add_block": True,
        }
    start, top = points
    d_auc = normalize(per_seed_scores(curves_by_arm[default_arm], steps, budget)["auc"], start, top)
    a_auc = normalize(per_seed_scores(curves_by_arm[arm], steps, budget)["auc"], start, top)
    diff, lo, hi = paired_bootstrap_iqm_diff(d_auc, a_auc, n_resamples, rng_seed, ci)
    width = hi - lo
    return {
        "arm": arm,
        "norm_start": start,
        "norm_top": top,
        "norm_auc_diff": diff,
        "norm_auc_diff_low": lo,
        "norm_auc_diff_high": hi,
        "norm_auc_ci_width": width,
        "neither_improved": False,
        "add_block": bool(width > max_width),
    }


def aggregate_rows(
    tasks: Mapping[str, tuple[np.ndarray, Mapping[str, np.ndarray], int]],
    default_arm: str,
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> list[dict]:
    """Cross-task pooled IQM of normalized AUC and final return, one row per metric and arm.

    ``tasks`` maps a task to ``(steps, curves_by_arm, budget)``. Tasks with no normalization scale are excluded
    and listed in ``excluded_tasks``. The default arm's ``diff*`` columns are NaN.
    """
    nan = float("nan")
    scores: dict[str, dict[str, dict[str, np.ndarray]]] = {"auc": {}, "final": {}}
    excluded = []
    arms: list[str] = []
    for task, (steps, curves_by_arm, budget) in tasks.items():
        points = normalization_points(curves_by_arm, default_arm)
        if points is None:
            excluded.append(task)
            continue
        arms = list(curves_by_arm)
        for arm, curves in curves_by_arm.items():
            for metric, raw in per_seed_scores(curves, steps, budget).items():
                scores[metric].setdefault(arm, {})[task] = normalize(raw, *points)
    rows = []
    for metric, by_arm in scores.items():
        for arm in arms:
            point, low, high = stratified_bootstrap_iqm(by_arm[arm], n_resamples, rng_seed, ci)
            if arm == default_arm:
                d = d_lo = d_hi = nan
            else:
                d, d_lo, d_hi = paired_stratified_bootstrap_iqm_diff(
                    by_arm[default_arm], by_arm[arm], n_resamples, rng_seed, ci
                )
            rows.append(
                {
                    "metric": metric,
                    "arm": arm,
                    "iqm": point,
                    "low": low,
                    "high": high,
                    "diff": d,
                    "diff_low": d_lo,
                    "diff_high": d_hi,
                    "n_tasks": len(by_arm[arm]),
                    "excluded_tasks": ";".join(sorted(excluded)),
                }
            )
    return rows


def signed_rank(default: ArrayLike, arm: ArrayLike) -> tuple[float, float]:
    """Wilcoxon signed-rank on per-seed paired differences: ``(statistic, p-value)``.

    All-zero differences (common for steps to threshold, whose values are eval steps) give ``(0.0, 1.0)``, scipy's
    own answer, without its divide-by-zero warning.
    """
    diff = np.asarray(arm, dtype=float) - np.asarray(default, dtype=float)
    if diff.size and not diff.any():
        return 0.0, 1.0
    res = stats.wilcoxon(diff)
    return float(res.statistic), float(res.pvalue)


def spearman(default: ArrayLike, arm: ArrayLike) -> float:
    """Spearman correlation of paired per-seed scores."""
    return float(stats.spearmanr(default, arm).statistic)


def curve_band(
    curves: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-point IQM and percentile band; seeds are resampled jointly across points."""
    curves = np.asarray(curves, dtype=float)
    idx = _draw(len(curves), n_resamples, np.random.default_rng(rng_seed))
    lo, hi = _interval(stats.trim_mean(curves[idx], 0.25, axis=1), ci)
    return stats.trim_mean(curves, 0.25, axis=0), lo, hi


def load_eval_curves(run_dirs: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Read each run's ``eval.csv`` into ``(steps, curves)``, curves being mean return per step.

    Raises:
        ValueError: If the runs' eval steps differ.
    """
    steps_ref: np.ndarray | None = None
    rows = []
    for d in run_dirs:
        per_step = pd.read_csv(Path(d) / "eval.csv").groupby("step")["return"].mean().sort_index()
        steps = per_step.index.to_numpy()
        if steps_ref is None:
            steps_ref = steps
        elif not np.array_equal(steps, steps_ref):
            raise ValueError(f"eval steps differ in {d}")
        rows.append(per_step.to_numpy(dtype=float))
    if steps_ref is None:
        raise ValueError("no run directories given")
    return steps_ref, np.stack(rows)


_STT_KEYS = (
    "steps_to_threshold_iqm",
    "default_steps_to_threshold_iqm",
    "n_reached",
    "default_n_reached",
    "steps_to_threshold_diff",
    "steps_to_threshold_diff_low",
    "steps_to_threshold_diff_high",
    "steps_to_threshold_wilcoxon_stat",
    "steps_to_threshold_wilcoxon_p",
)


def _paired_rows(prefix: str, d: np.ndarray, a: np.ndarray, n_resamples: int, rng_seed: int, ci: float) -> dict:
    pt, lo, hi = paired_bootstrap_iqm_diff(d, a, n_resamples, rng_seed, ci)
    w_stat, w_p = signed_rank(d, a)
    return {
        f"{prefix}_diff": pt,
        f"{prefix}_diff_low": lo,
        f"{prefix}_diff_high": hi,
        f"{prefix}_wilcoxon_stat": w_stat,
        f"{prefix}_wilcoxon_p": w_p,
    }


def arm_comparison_rows(
    curves_by_arm: Mapping[str, np.ndarray],
    steps: np.ndarray,
    budget: int,
    default_arm: str,
    n_resamples: int = N_RESAMPLES,
    rng_seed: int = RNG_SEED,
    ci: float = CI,
) -> list[dict]:
    """One row per non-default arm: AUC, final-return, steps-to-threshold and steps-to-convergence comparisons.

    Steps-to-threshold columns are NaN, and ``default_not_improved`` is True, when the default arm's final IQM is
    not above its step-0 IQM (see ``default_improved``). AUC, final return and steps to convergence are unaffected.
    """
    default_curves = np.asarray(curves_by_arm[default_arm], dtype=float)
    improved = default_improved(default_curves)
    thr = threshold(default_curves)
    nan = float("nan")

    def per_seed_auc(c: np.ndarray) -> np.ndarray:
        return np.array([auc(steps, row, budget) for row in c])

    def per_seed_stt(c: np.ndarray) -> tuple[np.ndarray, int]:
        out = [steps_to_threshold(steps, row, thr, budget) for row in c]
        return np.array([v for v, _ in out]), sum(hit for _, hit in out)

    def per_seed_stc(c: np.ndarray) -> tuple[np.ndarray, int]:
        out = [steps_to_convergence(steps, row, budget) for row in c]
        return np.array([v for v, _ in out]), sum(ok for _, ok in out)

    d_auc = per_seed_auc(default_curves)
    d_stt, d_reached = per_seed_stt(default_curves)
    d_stc, d_improved = per_seed_stc(default_curves)
    rows = []
    for name, raw in curves_by_arm.items():
        if name == default_arm:
            continue
        curves = np.asarray(raw, dtype=float)
        a_auc = per_seed_auc(curves)
        a_stt, a_reached = per_seed_stt(curves)
        a_stc, a_improved = per_seed_stc(curves)
        auc_pt, auc_lo, auc_hi = bootstrap_iqm(a_auc, n_resamples, rng_seed, ci)
        dif, dif_lo, dif_hi = paired_bootstrap_iqm_diff(d_auc, a_auc, n_resamples, rng_seed, ci)
        fin, fin_lo, fin_hi = paired_bootstrap_iqm_diff(default_curves[:, -1], curves[:, -1], n_resamples, rng_seed, ci)
        w_stat, w_p = signed_rank(d_auc, a_auc)
        if improved:
            stt = {
                "steps_to_threshold_iqm": iqm(a_stt),
                "default_steps_to_threshold_iqm": iqm(d_stt),
                "n_reached": a_reached,
                "default_n_reached": d_reached,
            }
            stt.update(_paired_rows("steps_to_threshold", d_stt, a_stt, n_resamples, rng_seed, ci))
        else:
            stt = dict.fromkeys(_STT_KEYS, nan)
        rows.append(
            {
                "arm": name,
                "default_arm": default_arm,
                "auc_iqm": auc_pt,
                "auc_low": auc_lo,
                "auc_high": auc_hi,
                "default_auc_iqm": iqm(d_auc),
                "auc_diff": dif,
                "auc_diff_low": dif_lo,
                "auc_diff_high": dif_hi,
                "wilcoxon_stat": w_stat,
                "wilcoxon_p": w_p,
                "spearman": spearman(d_auc, a_auc),
                "final_iqm": iqm(curves[:, -1]),
                "default_final_iqm": iqm(default_curves[:, -1]),
                "final_diff": fin,
                "final_diff_low": fin_lo,
                "final_diff_high": fin_hi,
                **stt,
                "steps_to_convergence_iqm": iqm(a_stc),
                "default_steps_to_convergence_iqm": iqm(d_stc),
                "n_improved": a_improved,
                "default_n_improved": d_improved,
                **_paired_rows("steps_to_convergence", d_stc, a_stc, n_resamples, rng_seed, ci),
                "default_not_improved": not improved,
                "n_seeds": len(curves),
                "default_n_seeds": len(default_curves),
                "threshold": thr,
            }
        )
    return rows
