"""Seed aggregation, spread bootstrap and P4 arm weights for DARB studies.

Probe seeds are combined by averaging each component's ``w_i`` (and observed range) across seeds, then
balancing. ``k_c`` is not linear in ``w``, so this is not the same as averaging per-seed ``k_c``; averaging ``w``
keeps the aggregate a valid DARB input. The bootstrap resamples whole seeds and repeats that aggregation.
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


def bootstrap_kc_spread(
    w_per_seed: Sequence[Mapping[str, float]],
    n_resamples: int,
    rng_seed: int,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``max k_c / min k_c``, resampling seeds with replacement.

    Args:
        w_per_seed: Per-seed DARB weights ``w``, all with the same keys.
        n_resamples: Number of bootstrap resamples.
        rng_seed: Seed for the resampling RNG, so the interval is reproducible.
        ci: Coverage of the interval.

    Returns:
        ``(low, high)`` percentiles of the resampled spread; ``high`` is inf when enough resamples leave a
        component with ``k_c = 0``.
    """
    keys = list(w_per_seed[0])
    w = np.array([[ws[k] for k in keys] for ws in w_per_seed], dtype=float)
    n_seeds, n = w.shape
    idx = np.random.default_rng(rng_seed).integers(0, n_seeds, size=(n_resamples, n_seeds))
    wm = w[idx].mean(axis=1)
    k_c = (1 - wm / wm.sum(axis=1, keepdims=True)) / (n - 1)
    with np.errstate(divide="ignore"):
        spread = k_c.max(axis=1) / k_c.min(axis=1)
    tail = (1 - ci) / 2 * 100
    # A resample where one component never changes has k_c = 0 and an infinite spread. Order-statistic
    # percentiles keep that as inf; interpolating ones would turn it into NaN.
    lo, hi = np.percentile(spread, [tail, 100 - tail], method="inverted_cdf")
    return float(lo), float(hi)


def darb_arm_weights(k_gym: Mapping[str, float], k_c: Mapping[str, float], ranges: Mapping[str, float]) -> dict:
    """Raw env weights for the DARB arm (``k_p = 1``).

    DARB gains act on range-normalized components, so the raw multiplier is ``k_i / range(f_i)``. Setting
    ``K = sum_i k_gym,i * range(f_i)`` keeps the default's total dense reward magnitude.

    Args:
        k_gym: Default env weights of the dense components.
        k_c: Controllability gains for the same components.
        ranges: Observed range of each component.

    Returns:
        Raw weight per dense component.
    """
    big_k = sum(k_gym[c] * ranges[c] for c in k_c)
    k = calculate_gain(big_k, k_c)
    return {c: float(k[c] / ranges[c]) for c in k_c}


def equal_arm_weights(dense: Sequence[str]) -> dict[str, float]:
    """The dissertation's "Naive" arm: every dense weight set to 1."""
    return {c: 1.0 for c in dense}


def weight_rows(
    probes: Sequence[ProbeData],
    k_gym: Mapping[str, float],
    stat: str,
    half_life: int,
    n_resamples: int,
    rng_seed: int,
    bounds: Mapping[str, tuple[float, float]] | None = None,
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

    Returns:
        Per-component rows (``w``, ``k_c``, DARB ``k`` with the arm's ``K``, ``raw_weight``, range and
        ``range_source``, ``k_gym``,
        corrected and uncorrected implied priority) and one spread row (``kc_spread``, ``ci_low``, ``ci_high``,
        ``n_seeds``).
    """
    dense = list(k_gym)
    agg = seed_mean_darb(probes, dense, stat, half_life, bounds)
    k_c, ranges = agg["k_c"], agg["range"]
    big_k = sum(k_gym[c] * ranges[c] for c in dense)
    k = calculate_gain(big_k, k_c)
    raw = darb_arm_weights(k_gym, k_c, ranges)
    corrected = implied_priority(k_gym, k_c, ranges)
    uncorrected = implied_priority(k_gym, k_c)
    rows = [
        {
            "component": c,
            "w": agg["w"][c],
            "k_c": k_c[c],
            "k": float(k[c]),
            "raw_weight": raw[c],
            "range": ranges[c],
            "range_source": agg["range_source"][c],
            "k_gym": float(k_gym[c]),
            "implied_corrected": float(corrected[c]),
            "implied_uncorrected": float(uncorrected[c]),
        }
        for c in dense
    ]
    lo, hi = bootstrap_kc_spread(agg["w_per_seed"], n_resamples, rng_seed)
    spread = {"kc_spread": kc_spread(k_c), "ci_low": lo, "ci_high": hi, "n_seeds": len(probes)}
    return rows, spread
