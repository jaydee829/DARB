import struct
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
    DecayedMaxFront,
    IncrementalSummary,
    TrackerLog,
    action_abs_df,
    analytic_reference,
    consecutive_abs_df,
    decayed_max,
    load_log,
    percentile_sorted,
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


def _same(a: float, b: float) -> bool:
    """Bit-for-bit equality, with NaN equal to NaN."""
    if np.isnan(a) and np.isnan(b):
        return True
    return struct.pack("<d", a) == struct.pack("<d", b)


def assert_dicts_identical(got: dict[str, float], want: dict[str, float], where: str) -> None:
    assert list(got) == list(want), where
    bad = [k for k in want if not _same(got[k], want[k])]
    assert not bad, f"{where}: {[(k, got[k], want[k]) for k in bad[:5]]}"


def random_log(seed: int) -> tuple[TrackerLog, dict[str, float]]:
    """A log with 2-3 dense and 0-1 sparse components, one dense component constant, coarse values for ties."""
    rng = np.random.default_rng(seed)
    T, E = int(rng.integers(40, 160)), int(rng.integers(1, 5))
    n_dense, n_sparse = int(rng.integers(2, 4)), int(rng.integers(0, 2))
    names = [f"d{i}" for i in range(n_dense)] + ["survive"] * n_sparse
    kinds = ["dense"] * n_dense + ["sparse"] * n_sparse
    f = rng.normal(size=(T, E, len(names)))
    f = np.round(f * 4) / 4 if seed % 2 else f  # coarse grid on odd seeds: many ties
    f0 = f + rng.normal(scale=0.1, size=f.shape)
    f[..., 1] = 0.5  # constant dense component: zero range, NaN k_c
    f0[..., 1] = 0.5
    if n_sparse:
        f[..., -1] = (rng.random((T, E)) < 0.9).astype(float)
        f0[..., -1] = f[..., -1]
    term = rng.random((T, E)) < 0.05
    trunc = ~term & (rng.random((T, E)) < 0.03)
    log = TrackerLog(names, kinds, f.astype(np.float32), f0.astype(np.float32), term, trunc, 0.01, 0)
    ranges = {n: float(rng.uniform(0.5, 3.0)) for n in names[:n_dense]}
    return log, ranges


def uneven_uptos(T: int, rng: np.random.Generator) -> list[int]:
    out, u = [1], 1
    while u < T:
        u = min(T, u + int(rng.choice([1, 1, 2, 7, 23])))
        out.append(u)
    return out


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("from_zero", [False, True])
@pytest.mark.parametrize("with_ranges", [False, True])
def test_incremental_summary_equals_summarize(seed, from_zero, with_ranges):
    log, ranges = random_log(seed)
    analytic = ranges if with_ranges else None
    inc = IncrementalSummary(log.names, log.kinds, half_life=17, analytic_ranges=analytic)
    prev = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for upto in uneven_uptos(len(log.f), np.random.default_rng(seed + 100)):
            start = 0 if from_zero else prev
            got = inc.update(log, upto, rollout_start=start)
            want = summarize(log, upto, 17, analytic, rollout_start=start)
            assert_dicts_identical(got, want, f"seed={seed} upto={upto}")
            prev = upto


def test_incremental_summary_at_zero_rows_and_repeated_upto():
    log, _ = random_log(0)
    inc = IncrementalSummary(log.names, log.kinds, half_life=5, analytic_ranges=None)
    for upto in (0, 0, 3, 3, 10):
        assert_dicts_identical(inc.update(log, upto), summarize(log, upto, 5, None), f"upto={upto}")


def test_incremental_summary_rollout_start_inside_earlier_rows():
    log, ranges = random_log(3)
    inc = IncrementalSummary(log.names, log.kinds, half_life=9, analytic_ranges=ranges)
    for upto, start in ((10, 0), (30, 10), (50, 20), (60, 60), (70, 75)):
        assert_dicts_identical(inc.update(log, upto, start), summarize(log, upto, 9, ranges, start), f"{upto}")


def test_incremental_summary_follows_a_growing_buffer():
    """The callback passes a fresh view of a buffer that grows, so each call sees a longer log."""
    log, ranges = random_log(4)
    inc = IncrementalSummary(log.names, log.kinds, half_life=9, analytic_ranges=ranges)
    prev = 0
    for upto in (5, 6, 20, len(log.f)):
        view = TrackerLog(
            log.names, log.kinds, log.f[:upto].copy(), log.f0[:upto].copy(), log.terminated[:upto].copy(),
            log.truncated[:upto].copy(), log.dt, log.timestep0,
        )  # fmt: skip
        assert_dicts_identical(inc.update(view, upto, prev), summarize(log, upto, 9, ranges, prev), f"{upto}")
        prev = upto


def test_incremental_summary_rejects_bad_calls():
    log, _ = random_log(0)
    inc = IncrementalSummary(log.names, log.kinds, half_life=5, analytic_ranges=None)
    inc.update(log, 10)
    with pytest.raises(ValueError, match="upto"):
        inc.update(log, 9)
    with pytest.raises(ValueError, match="upto"):
        inc.update(log, len(log.f) + 1)
    renamed = TrackerLog(["x", *log.names[1:]], log.kinds, log.f, log.f0, log.terminated, log.truncated, 0.01, 0)
    with pytest.raises(ValueError, match="names"):
        inc.update(renamed, 12)
    rekinded = TrackerLog(log.names, ["sparse"] * len(log.kinds), log.f, log.f0, log.terminated, log.truncated, 0.01, 0)
    with pytest.raises(ValueError, match="kinds"):
        inc.update(rekinded, 12)
    narrower = TrackerLog(
        log.names, log.kinds, log.f[:, :1], log.f0[:, :1], log.terminated[:, :1], log.truncated[:, :1], 0.01, 0
    )
    if log.f.shape[1] > 1:
        with pytest.raises(ValueError, match="env"):
            inc.update(narrower, 12)
    with pytest.raises(ValueError, match="rollout_start"):
        inc.update(log, 12, rollout_start=-1)


def _front_matches_closed_form(x: np.ndarray, half_life: int, chunks: list[int]) -> None:
    front = DecayedMaxFront()
    start = 0
    for size in chunks:
        if start >= x.size:
            break
        front.push(x[start : start + size], start)
        start = min(start + size, x.size)
        got, want = front.value(start, half_life), decayed_max(x[:start], half_life)
        assert _same(got, want), (start, got, want)


@pytest.mark.parametrize(
    "x",
    [
        np.array([3.0, 3.0, 3.0, 2.0, 2.0, 3.0, 1.0, 1.0]),  # ties
        np.array([np.nan, np.nan, 1.0, np.nan, np.nan, np.nan, 0.5, np.nan]),  # NaN runs
        np.array([np.nan, np.nan, np.nan]),  # never finite
        np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),  # down then up
        np.array([0.0, 0.0, np.inf, 1.0, np.inf, 0.0]),  # zeros and infinities
    ],
)
@pytest.mark.parametrize("chunk", [1, 2, 5])
def test_decayed_max_front_equals_closed_form(x, chunk):
    _front_matches_closed_form(x, 3, [chunk] * -(-x.size // chunk))


def test_decayed_max_front_random_near_ties():
    rng = np.random.default_rng(7)
    x = 1.0 + rng.integers(0, 4, size=3000) * 1e-12  # many exact ties and near-ties
    x[rng.random(3000) < 0.1] = np.nan
    _front_matches_closed_form(x, 40, list(rng.integers(1, 90, size=200)))


def test_decayed_max_front_stays_small_on_iid_data():
    rng = np.random.default_rng(0)
    front = DecayedMaxFront()
    front.push(rng.random(100_000), 0)
    assert len(front) < 60


@pytest.mark.parametrize("q", [95, 99])
def test_percentile_sorted_equals_numpy(q):
    rng = np.random.default_rng(q)
    sizes = [*range(1, 260), 1_000, 4_097, 65_537]
    for n in sizes:
        x = rng.exponential(size=n) if n % 3 else np.round(rng.exponential(size=n), 1)
        s = np.sort(x)
        assert _same(percentile_sorted(s, q), float(np.percentile(x, q))), n
