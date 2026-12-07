import warnings
from pathlib import Path

import numpy as np
import pytest

from darb.balancing import calculate_c_gain
from darb.probes.gradient import ProbeData, drop_sparse_event_steps, gradient_stats
from darb.tracker_log import (
    KINDS,
    STATS,
    VARIANTS,
    TrackerLog,
    action_abs_df,
    analytic_reference,
    consecutive_abs_df,
    decayed_max,
    load_log,
    pooled,
    save_log,
    sparse_event_mask,
    summarize,
)

NAMES = ["a", "b", "survive"]
KINDS_ = ["dense", "dense", "sparse"]
CSV = Path(__file__).parents[1] / "studies/analytic_gradients/results/analytic_bounds.csv"


def make_log(T: int = 6, seed: int = 0) -> TrackerLog:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(T, 2, 3)).astype(np.float32)
    f[..., 2] = 1.0
    f[1:, 0, 2] = 0.0  # env 0 falls at row 1 and stays down
    f0 = f + rng.normal(scale=0.1, size=f.shape).astype(np.float32)
    term = np.zeros((T, 2), bool)
    trunc = np.zeros((T, 2), bool)
    term[2, 0] = True
    trunc[3, 1] = True
    return TrackerLog(list(NAMES), list(KINDS_), f, f0, term, trunc, 0.01, 100)


def test_consecutive_nan_at_starts_and_after_done():
    log = make_log()
    d = consecutive_abs_df(log)
    assert d.dtype == np.float64
    assert np.isnan(d[0]).all()
    assert np.isnan(d[3, 0]).all()
    assert np.isnan(d[4, 1]).all()
    nan_rows = {(0, 0), (0, 1), (3, 0), (4, 1)}
    for t in range(6):
        for e in range(2):
            if (t, e) not in nan_rows:
                np.testing.assert_allclose(d[t, e], np.abs(log.f[t, e].astype(float) - log.f[t - 1, e]))


def test_action_df_is_abs_f_minus_f0():
    log = make_log()
    np.testing.assert_allclose(action_abs_df(log), np.abs(log.f.astype(float) - log.f0.astype(float)))


def test_sparse_event_mask_matches_drop_sparse_event_steps():
    log = make_log()
    d = consecutive_abs_df(log)
    mask = sparse_event_mask(log)
    assert mask.shape == (6, 2)
    for e in range(2):
        data = ProbeData(NAMES, log.f[:, e].astype(float), d[:, e], np.zeros(6, int), 0.01)
        dropped = drop_sparse_event_steps(data, ["survive"])
        np.testing.assert_array_equal(np.isnan(dropped.abs_df[:, 0]) & ~np.isnan(d[:, e, 0]), mask[:, e])
    assert mask[1, 0] and mask.sum() == 1


def test_sparse_event_mask_all_false_without_sparse():
    log = make_log()
    log.kinds = ["dense"] * 3
    assert not sparse_event_mask(log).any()


def test_pooled_is_step_major():
    x = np.arange(12).reshape(3, 2, 2)
    np.testing.assert_array_equal(pooled(x[..., 0]), [0, 2, 4, 6, 8, 10])


def test_decayed_max_matches_gradient_stats():
    rng = np.random.default_rng(1)
    x = np.abs(rng.normal(size=5000))
    x[rng.random(5000) < 0.2] = np.nan
    np.testing.assert_allclose(decayed_max(x, 300), gradient_stats(x, 300)["decayed_max"], rtol=1e-9)


def test_summary_matches_gradient_stats_oracle():
    log = make_log(T=400, seed=3)
    s = summarize(log, upto=400, half_life=50, analytic_ranges=None)
    event = sparse_event_mask(log)
    for kind, x in (("consecutive", consecutive_abs_df(log)), ("action", action_abs_df(log))):
        for variant in VARIANTS:
            y = x.copy()
            if variant == "exclude_sparse_events":
                y[event] = np.nan
            for i, name in enumerate(NAMES):
                ref = gradient_stats(pooled(y[..., i]), 50)
                for stat in STATS:
                    assert s[f"tracker/{kind}/{variant}/{stat}/{name}"] == pytest.approx(ref[stat], rel=1e-9)
    assert "tracker/consecutive/all/max/kc_observed/a" in s
    assert "tracker/consecutive/all/max/kc_analytic/a" not in s
    assert "tracker/consecutive/all/max/kc_observed/survive" not in s
    assert s["tracker/range/a"] == pytest.approx(float(log.f[..., 0].max() - log.f[..., 0].min()))


def test_summary_kc_values_and_rollout_max():
    log = make_log(T=400, seed=3)
    ranges = {"a": 4.0, "b": 5.0}
    s = summarize(log, upto=300, half_life=50, analytic_ranges=ranges, rollout_start=200)
    w = {n: s[f"tracker/action/all/p95/{n}"] / ranges[n] for n in ranges}
    kc = calculate_c_gain(w)
    for n in ranges:
        assert s[f"tracker/action/all/p95/kc_analytic/{n}"] == pytest.approx(kc[n])
    tail = action_abs_df(log)[200:300, :, 0]
    assert s["tracker/action/all/rollout_max/a"] == pytest.approx(tail.max())


def test_summary_zero_range_gives_nan_kc():
    log = make_log()
    log.f[..., 0] = 2.0
    log.f0[..., 0] = 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = summarize(log, upto=6, half_life=10, analytic_ranges={"a": 0.0, "b": 1.0})
    for kind in KINDS:
        for stat in STATS:
            for label in ("kc_observed", "kc_analytic"):
                assert np.isnan(s[f"tracker/{kind}/all/{stat}/{label}/a"])
                assert np.isnan(s[f"tracker/{kind}/all/{stat}/{label}/b"])


def test_summary_no_finite_values_is_nan_not_error():
    log = make_log()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = summarize(log, upto=1, half_life=10, analytic_ranges=None)
    assert np.isnan(s["tracker/consecutive/all/max/a"])
    assert np.isnan(s["tracker/consecutive/all/max/kc_observed/a"])
    assert np.isfinite(s["tracker/action/all/max/a"])


def test_save_load_roundtrip(tmp_path):
    log = make_log()
    save_log(log, tmp_path / "log.npz")
    back = load_log(tmp_path / "log.npz")
    assert back.names == log.names and back.kinds == log.kinds
    assert back.f.dtype == np.float32 and back.f0.dtype == np.float32
    assert back.terminated.dtype == bool and back.truncated.dtype == bool
    np.testing.assert_array_equal(back.f, log.f)
    np.testing.assert_array_equal(back.terminated, log.terminated)
    assert back.dt == log.dt and back.timestep0 == log.timestep0


def test_analytic_reference_hopper():
    ref = analytic_reference(CSV, "Hopper-v5")
    assert ref["forward"]["range"] == pytest.approx(2 * 40.46162765, rel=1e-9)
    assert ref["forward"]["k_c"] == pytest.approx(0.9929372327)
    assert "survive" not in ref
