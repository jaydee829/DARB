import numpy as np
import pytest

from darb.probes.gradient import ProbeData
from darb.study import (
    bootstrap_kc_spread,
    darb_arm_weights,
    equal_arm_weights,
    kc_spread,
    range_sensitivity_rows,
    seed_mean_darb,
    weight_rows,
)


def probe(a, b):
    f = np.c_[a, b].astype(float)
    abs_df = np.vstack([np.full(2, np.nan), np.abs(np.diff(f, axis=0))])
    return ProbeData(
        ["a", "b", "s"], np.c_[f, np.ones(len(a))], np.c_[abs_df, np.zeros(len(a))], np.zeros(len(a), dtype=int), 1.0
    )


# seed 1: a max|da| 2, range 3 -> w 2/3; b max 1, range 1 -> w 1
# seed 2: a max 3, range 3 -> w 1;     b max 1, range 1 -> w 1
SEEDS = [probe([0, 1, 3], [0, 1, 1]), probe([0, 3, 3], [0, 1, 0])]


def test_seed_mean_darb_averages_w_then_balances():
    out = seed_mean_darb(SEEDS, ["a", "b"], stat="max", half_life=10)
    assert out["w"] == pytest.approx({"a": 5 / 6, "b": 1.0})
    assert out["k_c"] == pytest.approx({"a": 6 / 11, "b": 5 / 11})
    assert out["range"] == pytest.approx({"a": 3.0, "b": 1.0})
    assert out["w_per_seed"] == [pytest.approx({"a": 2 / 3, "b": 1.0}), pytest.approx({"a": 1.0, "b": 1.0})]


def test_darb_arm_weights_keep_default_dense_magnitude():
    # K = 1*2 + 0.1*10 = 3; k = 3 * k_c = (0.75, 2.25); raw = k / range = (0.375, 0.225)
    w = darb_arm_weights({"a": 1.0, "b": 0.1}, {"a": 0.25, "b": 0.75}, {"a": 2.0, "b": 10.0})
    assert w == pytest.approx({"a": 0.375, "b": 0.225})
    assert w["a"] * 2.0 + w["b"] * 10.0 == pytest.approx(1.0 * 2.0 + 0.1 * 10.0)


def test_equal_arm_is_all_ones():
    assert equal_arm_weights(["a", "b"]) == {"a": 1.0, "b": 1.0}


def test_kc_spread():
    assert kc_spread({"a": 0.25, "b": 0.75}) == pytest.approx(3.0)


def test_bootstrap_spans_the_resample_extremes():
    # Resamples of two seeds: {1,1} -> k_c (.5,.5) spread 1; {2,2}: w (1,3) -> k_c (.75,.25) spread 3; mixed -> 2.
    w = [{"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 3.0}]
    lo, hi = bootstrap_kc_spread(w, n_resamples=2000, rng_seed=0)
    assert (lo, hi) == pytest.approx((1.0, 3.0))
    assert bootstrap_kc_spread(w, n_resamples=2000, rng_seed=0) == (lo, hi)


def test_bootstrap_collapses_for_identical_seeds():
    w = [{"a": 1.0, "b": 3.0}] * 4
    assert bootstrap_kc_spread(w, n_resamples=100, rng_seed=0) == pytest.approx((3.0, 3.0))


def test_weight_rows_implied_priority_hand_values():
    rows, spread = weight_rows(SEEDS, {"a": 1.0, "b": 0.1}, stat="max", half_life=10, n_resamples=200, rng_seed=0)
    by = {r["component"]: r for r in rows}
    # corrected: k_gym*range/k_c = (1*3/(6/11), 0.1*1/(5/11)) = (5.5, 0.22), mean-1 normalized
    assert by["a"]["implied_corrected"] == pytest.approx(5.5 / 2.86)
    assert by["b"]["implied_corrected"] == pytest.approx(0.22 / 2.86)
    # uncorrected: k_gym/k_c = (11/6, 0.22)
    mean_u = (11 / 6 + 0.22) / 2
    assert by["a"]["implied_uncorrected"] == pytest.approx((11 / 6) / mean_u)
    # DARB k with K = sum k_gym*range = 3.1; raw arm weight = k / range
    assert by["a"]["k"] == pytest.approx(3.1 * 6 / 11)
    assert by["b"]["raw_weight"] == pytest.approx(3.1 * 5 / 11 / 1.0)
    assert spread["kc_spread"] == pytest.approx(6 / 5)
    assert spread["n_seeds"] == 2
    assert spread["ci_low"] <= spread["kc_spread"] <= spread["ci_high"]


def test_bootstrap_unbounded_spread_is_inf_not_nan():
    # A seed where component b never changes gives k_c(a) = 0 for resamples drawing only that seed.
    w = [{"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}]
    lo, hi = bootstrap_kc_spread(w, n_resamples=500, rng_seed=0)
    assert lo == pytest.approx(1.0) and hi == np.inf


def test_kc_spread_zero_gain_is_inf():
    assert kc_spread({"a": 0.0, "b": 1.0}) == np.inf


def test_weight_rows_use_declared_bounds_and_record_source():
    # b declared on (0, 2): range 2 instead of observed 1, so w_b = 1/2 on both seeds; a stays observed (5/6).
    rows, _ = weight_rows(
        SEEDS, {"a": 1.0, "b": 0.1}, stat="max", half_life=10, n_resamples=50, rng_seed=0, bounds={"b": (0.0, 2.0)}
    )
    by = {r["component"]: r for r in rows}
    assert by["a"]["range_source"] == "observed" and by["b"]["range_source"] == "analytic"
    assert by["b"]["range"] == 2.0 and by["b"]["w"] == pytest.approx(0.5)
    # k_c from w = (5/6, 1/2): a = 1 - (5/6)/(4/3) = 3/8; raw_b = K * k_c_b / range_b, K = 1*3 + 0.1*2
    assert by["b"]["raw_weight"] == pytest.approx(3.2 * (5 / 8) / 2.0)


def test_weight_rows_record_observed_source_without_bounds():
    rows, _ = weight_rows(SEEDS, {"a": 1.0, "b": 0.1}, stat="max", half_life=10, n_resamples=50, rng_seed=0)
    assert {r["range_source"] for r in rows} == {"observed"}


# a never changes within an episode (w_a = 0) but has a declared range; b: max 1, range 1 -> w_b = 1.
# k_c = ((1 - 0)/1, (1 - 1)/1) = (1, 0).
FLAT_A = [probe([0, 0, 0], [0, 1, 0]), probe([0, 0, 0], [0, 1, 1])]


def test_weight_rows_flag_zero_gain_instead_of_crashing():
    rows, spread = weight_rows(
        FLAT_A, {"a": 1.0, "b": 0.1}, stat="max", half_life=10, n_resamples=50, rng_seed=0, bounds={"a": (0.0, 1.0)}
    )
    by = {r["component"]: r for r in rows}
    assert by["a"]["w"] == 0.0 and by["b"]["w"] == pytest.approx(1.0)
    assert by["a"]["k_c"] == pytest.approx(1.0) and by["b"]["k_c"] == pytest.approx(0.0)
    assert all(r["degenerate"] for r in rows)
    assert "b" in by["b"]["degenerate_reason"] and "a" in by["b"]["degenerate_reason"]
    assert np.isnan(by["a"]["implied_corrected"]) and np.isnan(by["b"]["implied_uncorrected"])
    assert spread["kc_spread"] == np.inf


def test_weight_rows_not_degenerate_normally():
    rows, _ = weight_rows(SEEDS, {"a": 1.0, "b": 0.1}, stat="max", half_life=10, n_resamples=50, rng_seed=0)
    assert not any(r["degenerate"] for r in rows) and {r["degenerate_reason"] for r in rows} == {""}


def test_darb_arm_refuses_zero_weight_naming_context():
    # w = (0, 1) -> k_c = (1, 0) -> DARB raw weight of b is exactly 0: training that arm would drop b entirely.
    with pytest.raises(ValueError, match=r"Hopper-v5/max.*'b'"):
        darb_arm_weights({"a": 1.0, "b": 0.1}, {"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}, label="Hopper-v5/max")


def test_cluster_bootstrap_resamples_policies_not_seeds():
    # Seeds 0,1 share policy 0 (w_b 1, 1) and seeds 2,3 share policy 1 (w_b 3, 3); w_a = 1 everywhere.
    # Resampling policies gives only the three values 1, 2, 3 as in the two-seed case.
    w = [{"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 3.0}, {"a": 1.0, "b": 3.0}]
    lo, hi = bootstrap_kc_spread(w, n_resamples=2000, rng_seed=0, groups=[0, 0, 1, 1])
    assert (lo, hi) == pytest.approx((1.0, 3.0))
    # Seed-level resampling of the same data would produce intermediate values like 1.5 that clustering cannot.
    from darb.study import _bootstrap_spreads

    spreads = _bootstrap_spreads(w, 2000, 0, [0, 0, 1, 1])
    assert set(np.round(spreads, 9)) <= {1.0, 2.0, 3.0}


def test_spread_row_reports_unit_and_tolerant_exclusion():
    _, spread = weight_rows(SEEDS, {"a": 1.0, "b": 0.1}, "max", 10, 50, 0, groups=[0, 0])
    assert spread["n_units"] == 1 and spread["n_seeds"] == 2
    assert spread["ci_excludes_1"] is (spread["ci_low"] > 1 + 1e-6)


def test_range_sensitivity_swaps_declared_bound_for_observed_range():
    # b declared on (0, 2) but observed over 1: w_b goes from 1/2 (bound, as in weights.csv) to 1 (observed), the
    # inverse of the range ratio. a has no bound, so both bases use its observed range and w_a = 5/6.
    k_gym = {"a": 1.0, "b": 0.1}
    rows = range_sensitivity_rows(SEEDS, k_gym, stat="max", half_life=10, bounds={"b": (0.0, 2.0)})
    by = {r["component"]: r for r in rows}
    assert by["b"]["range_source"] == "analytic" and by["a"]["range_source"] == "observed"
    assert (by["b"]["range_bound"], by["b"]["range_observed"]) == pytest.approx((2.0, 1.0))
    assert by["b"]["w_observed"] / by["b"]["w_bound"] == pytest.approx(2.0)
    assert by["a"]["w_bound"] == by["a"]["w_observed"] == pytest.approx(5 / 6)
    # Each basis matches weight_rows with the same bounds, so the bound columns reproduce weights.csv.
    for bounds, suffix in (({"b": (0.0, 2.0)}, "bound"), (None, "observed")):
        ref, spread = weight_rows(SEEDS, k_gym, "max", 10, n_resamples=10, rng_seed=0, bounds=bounds)
        for r in ref:
            for q in ("w", "k_c", "k", "raw_weight", "implied_corrected", "implied_uncorrected"):
                assert by[r["component"]][f"{q}_{suffix}"] == pytest.approx(r[q])
        assert by["a"][f"kc_spread_{suffix}"] == pytest.approx(spread["kc_spread"])
