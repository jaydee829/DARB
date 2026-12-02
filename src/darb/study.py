"""Seed aggregation, spread bootstrap and P4 arm weights for DARB studies.

Probe seeds are combined by averaging each component's ``w_i`` (and range) across seeds, then balancing. ``k_c``
is not linear in ``w``, so this is not the same as averaging per-seed ``k_c``; averaging ``w`` keeps the aggregate
a valid DARB input. The bootstrap resamples independent units (seeds, or the trained policies that several probe
seeds share) and repeats that aggregation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from darb.balancing import calculate_c_gain, calculate_gain, implied_priority
from darb.probes.gradient import ProbeData, darb_from_probe


def seed_mean_darb(
    probes: Sequence[ProbeData],
    components: Sequence[str],
    stat: str,
    half_life: int,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Averages per-seed DARB weights and balances the mean.

    Args:
        probes: One probe trace per seed.
        components: Dense components to balance.
        stat: Gradient statistic passed to ``darb_from_probe``.
        half_life: Half-life for the ``decayed_max`` statistic.
        bounds: Analytic component bounds; observed ranges are used for components without one.

    Returns:
        ``{"w", "k_c", "range", "range_source", "w_per_seed"}``: seed-mean ``w`` and range, ``k_c`` from the
        mean ``w``, where each range came from, and the per-seed ``w`` dicts (the bootstrap input).
    """
    per_seed = [darb_from_probe(p, components, stat=stat, half_life=half_life, bounds=bounds) for p in probes]
    w_per_seed = [d["w"] for d in per_seed]
    w = {c: float(np.mean([ws[c] for ws in w_per_seed])) for c in components}
    ranges = {c: float(np.mean([d["range"][c] for d in per_seed])) for c in components}
    k_c = {c: float(v) for c, v in calculate_c_gain(w).items()}
    source = per_seed[0]["range_source"]
    return {"w": w, "k_c": k_c, "range": ranges, "range_source": source, "w_per_seed": w_per_seed}


def kc_spread(k_c: Mapping[str, float]) -> float:
    """Returns ``max k_c / min k_c``; 1 means DARB is indistinguishable from uniform weighting, inf that some
    component gets ``k_c = 0``."""
    lo = min(k_c.values())
    return max(k_c.values()) / lo if lo > 0 else float("inf")


EXCLUDES_ONE_TOL = 1e-6
"""``ci_excludes_1`` requires ``ci_low > 1 + EXCLUDES_ONE_TOL``, so float noise on a uniform split never counts."""


def _bootstrap_spreads(
    w_per_seed: Sequence[Mapping[str, float]],
    n_resamples: int,
    rng_seed: int,
    groups: Sequence[int] | None = None,
) -> np.ndarray:
    keys = list(w_per_seed[0])
    w = np.array([[ws[k] for k in keys] for ws in w_per_seed], dtype=float)
    n = w.shape[1]
    labels = np.arange(len(w)) if groups is None else np.asarray(groups)
    units = np.unique(labels)
    # Resample whole units (policies); a resample's w is the mean over every seed in the drawn units.
    sums = np.array([w[labels == u].sum(axis=0) for u in units])
    counts = np.array([np.sum(labels == u) for u in units], dtype=float)
    idx = np.random.default_rng(rng_seed).integers(0, len(units), size=(n_resamples, len(units)))
    wm = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
    k_c = (1 - wm / wm.sum(axis=1, keepdims=True)) / (n - 1)
    with np.errstate(divide="ignore"):
        return k_c.max(axis=1) / k_c.min(axis=1)


def bootstrap_kc_spread(
    w_per_seed: Sequence[Mapping[str, float]],
    n_resamples: int,
    rng_seed: int,
    ci: float = 0.95,
    groups: Sequence[int] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``max k_c / min k_c``, resampling independent units with replacement.

    Args:
        w_per_seed: Per-seed DARB weights ``w``, all with the same keys.
        n_resamples: Number of bootstrap resamples.
        rng_seed: Seed for the resampling RNG, so the interval is reproducible.
        ci: Coverage of the interval.
        groups: Unit label per seed. Seeds sharing a label (e.g. probes of the same trained policy) are not
            independent and are resampled together. Each seed is its own unit when None.

    Returns:
        ``(low, high)`` percentiles of the resampled spread; ``high`` is inf when enough resamples leave a
        component with ``k_c = 0``.
    """
    spread = _bootstrap_spreads(w_per_seed, n_resamples, rng_seed, groups)
    tail = (1 - ci) / 2 * 100
    # A resample where one component never changes has k_c = 0 and an infinite spread. Order-statistic
    # percentiles keep that as inf; interpolating ones would turn it into NaN.
    lo, hi = np.percentile(spread, [tail, 100 - tail], method="inverted_cdf")
    return float(lo), float(hi)


def _darb_raw(k_gym: Mapping[str, float], k_c: Mapping[str, float], ranges: Mapping[str, float]) -> dict:
    big_k = sum(k_gym[c] * ranges[c] for c in k_c)
    k = calculate_gain(big_k, k_c)
    return {c: float(k[c] / ranges[c]) for c in k_c}


def darb_arm_weights(
    k_gym: Mapping[str, float], k_c: Mapping[str, float], ranges: Mapping[str, float], label: str = ""
) -> dict[str, float]:
    """Raw env weights for the DARB arm (``k_p = 1``).

    DARB gains act on range-normalized components, so the raw multiplier is ``k_i / range(f_i)``. Setting
    ``K = sum_i k_gym,i * range(f_i)`` keeps the default's total dense reward magnitude.

    Args:
        k_gym: Default env weights of the dense components.
        k_c: Controllability gains for the same components.
        ranges: Range of each component.
        label: Context (task, statistic) for error messages.

    Returns:
        Raw weight per dense component.

    Raises:
        ValueError: If a weight is zero or non-finite. A zero weight silently drops the component from the
            arm's reward, which is a degenerate arm rather than a DARB weighting.
    """
    raw = _darb_raw(k_gym, k_c, ranges)
    bad = [c for c, v in raw.items() if v == 0 or not np.isfinite(v)]
    if bad:
        detail = ", ".join(f"{c!r}: weight {raw[c]}, k_c {k_c[c]}" for c in bad)
        raise ValueError(f"degenerate DARB arm for {label or 'task'} ({detail}); not training it")
    return raw


def equal_arm_weights(dense: Sequence[str]) -> dict[str, float]:
    """The dissertation's "Naive" arm: every dense weight set to 1."""
    return {c: 1.0 for c in dense}


def _implied(k_gym: Mapping[str, float], k_c: Mapping[str, float], ranges: Mapping[str, float] | None) -> dict:
    if any(v == 0 for v in k_c.values()):
        return {c: float("nan") for c in k_gym}
    return {c: float(v) for c, v in implied_priority(k_gym, k_c, ranges).items()}


def _component_rows(agg: Mapping[str, Any], k_gym: Mapping[str, float], stat: str) -> list[dict[str, Any]]:
    dense = list(k_gym)
    k_c, ranges, w = agg["k_c"], agg["range"], agg["w"]
    big_k = sum(k_gym[c] * ranges[c] for c in dense)
    k = calculate_gain(big_k, k_c)
    raw = _darb_raw(k_gym, k_c, ranges)
    corrected = _implied(k_gym, k_c, ranges)
    uncorrected = _implied(k_gym, k_c, None)
    zero_kc = [c for c in dense if k_c[c] == 0]
    reason = ""
    if zero_kc:
        zero_w = [c for c in dense if w[c] == 0]
        reason = f"k_c = 0 for {zero_kc}; w = 0 (no change under {stat}) for {zero_w}"
    return [
        {
            "component": c,
            "w": w[c],
            "k_c": k_c[c],
            "k": float(k[c]),
            "raw_weight": raw[c],
            "range": ranges[c],
            "range_source": agg["range_source"][c],
            "k_gym": float(k_gym[c]),
            "implied_corrected": corrected[c],
            "implied_uncorrected": uncorrected[c],
            "degenerate": bool(zero_kc),
            "degenerate_reason": reason,
        }
        for c in dense
    ]


def weight_rows(
    probes: Sequence[ProbeData],
    k_gym: Mapping[str, float],
    stat: str,
    half_life: int,
    n_resamples: int,
    rng_seed: int,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    groups: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Builds the P3 table rows for one task, policy and statistic.

    Args:
        probes: One probe trace per seed.
        k_gym: Default env weights of the dense components to balance.
        stat: Gradient statistic.
        half_life: Half-life for ``decayed_max``.
        n_resamples: Bootstrap resamples for the spread CI.
        rng_seed: Bootstrap RNG seed.
        bounds: Analytic component bounds; observed ranges are used for components without one.
        groups: Bootstrap unit per probe (see ``bootstrap_kc_spread``).

    Returns:
        Per-component rows (``w``, ``k_c``, DARB ``k`` with the arm's ``K``, ``raw_weight``, range and
        ``range_source``, ``k_gym``, corrected and uncorrected implied priority, ``degenerate`` and
        ``degenerate_reason``) and one spread row (``kc_spread``, ``ci_low``, ``ci_high``, ``ci_excludes_1``,
        ``n_seeds``, ``n_units``). When some ``k_c`` is 0 the implied priorities are NaN (``k_gym / k_c`` is
        unbounded) and every row of the group is flagged degenerate.
    """
    agg = seed_mean_darb(probes, list(k_gym), stat, half_life, bounds)
    rows = _component_rows(agg, k_gym, stat)
    lo, hi = bootstrap_kc_spread(agg["w_per_seed"], n_resamples, rng_seed, groups=groups)
    n_units = len(probes) if groups is None else len(set(groups))
    spread = {
        "kc_spread": kc_spread(agg["k_c"]),
        "ci_low": lo,
        "ci_high": hi,
        "ci_excludes_1": bool(lo > 1 + EXCLUDES_ONE_TOL),
        "n_seeds": len(probes),
        "n_units": n_units,
    }
    return rows, spread


SENSITIVITY_QUANTITIES = ("range", "w", "k_c", "k", "raw_weight", "implied_corrected", "implied_uncorrected")


def range_sensitivity_rows(
    probes: Sequence[ProbeData],
    k_gym: Mapping[str, float],
    stat: str,
    half_life: int,
    bounds: Mapping[str, tuple[float, float]] | None,
) -> list[dict[str, Any]]:
    """Compares DARB outputs with declared analytic bounds against the observed range for every component.

    Eq. 15 wants the reward function's range, which the analytic bound gives; a loose bound (one the dynamics
    never approach) shrinks ``w`` by ``observed / bound`` and moves every downstream gain. This shows how much.

    Args:
        probes: One probe trace per seed.
        k_gym: Default env weights of the dense components.
        stat: Gradient statistic.
        half_life: Half-life for ``decayed_max``.
        bounds: Analytic component bounds, as used for ``weight_rows``.

    Returns:
        One row per component: ``range_source`` (the source on the bound basis), then each of
        ``SENSITIVITY_QUANTITIES`` and ``kc_spread`` and ``degenerate`` with suffix ``_bound`` (bounds where
        declared, observed otherwise: the values in ``weight_rows``) and ``_observed`` (observed range for every
        component). Unbounded components keep their range and ``w`` on both bases; their ``k_c`` and gains still
        shift through the bounded ones.
    """
    bases = {
        "bound": _component_rows(seed_mean_darb(probes, list(k_gym), stat, half_life, bounds), k_gym, stat),
        "observed": _component_rows(seed_mean_darb(probes, list(k_gym), stat, half_life, None), k_gym, stat),
    }
    spreads = {b: kc_spread({r["component"]: r["k_c"] for r in rows}) for b, rows in bases.items()}
    out = []
    for i, c in enumerate(k_gym):
        row: dict[str, Any] = {"component": c, "range_source": bases["bound"][i]["range_source"]}
        for q in (*SENSITIVITY_QUANTITIES, "degenerate"):
            for b, rows in bases.items():
                row[f"{q}_{b}"] = rows[i][q]
        for b in bases:
            row[f"kc_spread_{b}"] = spreads[b]
        out.append(row)
    return out
