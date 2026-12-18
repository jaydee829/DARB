from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from darb import analysis as an


def test_iqm_matches_trim_mean():
    x = np.arange(1, 9)
    assert an.iqm(x) == stats.trim_mean(x, 0.25) == 4.5


def test_auc_constant_curve():
    steps = np.array([0, 50, 100])
    assert an.auc(steps, np.full(3, 3.0), 100) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        an.auc(np.array([50, 100]), np.array([3.0, 3.0]), 100)
    with pytest.raises(ValueError):
        an.auc(np.array([0, 50]), np.array([3.0, 3.0]), 100)


def test_threshold_handles_negative_returns():
    curves = np.array([[-10.0, -2.0]] * 5)
    assert an.threshold(curves) == pytest.approx(-2.8)


def test_steps_to_threshold_unreached_counts_budget():
    steps = np.array([0, 50, 100])
    assert an.steps_to_threshold(steps, np.array([0.0, 1.0, 2.0]), 1.0, 100) == (50, True)
    assert an.steps_to_threshold(steps, np.array([0.0, 1.0, 2.0]), 5.0, 100) == (100, False)


def test_paired_bootstrap_keeps_pairing():
    default = np.random.default_rng(1).normal(0, 100, 15)
    point, lo, hi = an.paired_bootstrap_iqm_diff(default, default + 1, 1000, 0)
    assert point == pytest.approx(1)
    assert lo == pytest.approx(1, abs=1e-12) and hi == pytest.approx(1, abs=1e-12)
    _, ulo, uhi = an.bootstrap_iqm(default, 1000, 0)
    assert uhi - ulo > 10


def test_bootstrap_reproducible():
    x = np.random.default_rng(2).normal(size=15)
    assert an.bootstrap_iqm(x, 500, 7) == an.bootstrap_iqm(x, 500, 7)
    point, lo, hi = an.bootstrap_iqm(x, 500, 7)
    assert lo <= point <= hi


def test_normalize_default_runs_zero_to_one():
    assert an.normalize(np.array([-10.0, -2.0]), -10.0, -2.0).tolist() == [0.0, 1.0]


def test_stratified_resamples_within_task():
    scores = {"a": np.zeros(3), "b": np.ones(15)}
    point, lo, hi = an.stratified_bootstrap_iqm(scores, 1000, 0)
    assert (point, lo, hi) == (1.0, 1.0, 1.0)
    shifted = {"a": np.zeros(3), "b": np.ones(15) * 2}
    _, dlo, dhi = an.paired_stratified_bootstrap_iqm_diff(scores, shifted, 1000, 0)
    assert dlo == dhi == 1.0


def test_signed_rank_and_spearman_match_scipy():
    rng = np.random.default_rng(3)
    d, a = rng.normal(size=15), rng.normal(size=15)
    stat, p = an.signed_rank(d, a)
    ref = stats.wilcoxon(a - d)
    assert (stat, p) == (ref.statistic, ref.pvalue)
    assert an.spearman(d, a) == stats.spearmanr(d, a).statistic


def test_curve_band_shapes():
    curves = np.random.default_rng(4).normal(size=(15, 6))
    mid, lo, hi = an.curve_band(curves, 200, 0)
    assert mid.shape == lo.shape == hi.shape == (6,)
    assert np.all(lo <= hi)


def test_load_eval_curves(tmp_path: Path):
    dirs = []
    for i in range(2):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "eval.csv").write_text("step,episode,seed,return\n0,0,1,1.0\n0,1,2,3.0\n10,0,1,4.0\n10,1,2,6.0\n")
        dirs.append(d)
    steps, curves = an.load_eval_curves(dirs)
    assert steps.tolist() == [0, 10]
    assert curves.tolist() == [[2.0, 5.0], [2.0, 5.0]]
    (dirs[1] / "eval.csv").write_text("step,episode,seed,return\n0,0,1,1.0\n5,0,1,2.0\n")
    with pytest.raises(ValueError):
        an.load_eval_curves(dirs)


def test_arm_comparison_rows_columns():
    rng = np.random.default_rng(5)
    steps = np.array([0, 50, 100])
    base = np.array([0.0, 5.0, 10.0])
    curves = {
        "default": base + rng.normal(size=(5, 3)),
        "darb": base + 1 + rng.normal(size=(5, 3)),
    }
    rows = an.arm_comparison_rows(curves, steps, 100, "default")
    assert len(rows) == 1
    expected = {
        "arm", "auc_iqm", "auc_low", "auc_high", "default_auc_iqm", "auc_diff", "auc_diff_low", "auc_diff_high",
        "wilcoxon_stat", "wilcoxon_p", "spearman", "final_iqm", "default_final_iqm", "final_diff",
        "final_diff_low", "final_diff_high", "steps_to_threshold_iqm", "default_steps_to_threshold_iqm",
        "n_reached", "default_n_reached", "n_seeds", "threshold", "default_not_improved",
        "steps_to_threshold_diff", "steps_to_threshold_diff_low", "steps_to_threshold_diff_high",
        "steps_to_threshold_wilcoxon_stat", "steps_to_threshold_wilcoxon_p",
        "steps_to_convergence_iqm", "default_steps_to_convergence_iqm", "n_improved", "default_n_improved",
        "steps_to_convergence_diff", "steps_to_convergence_diff_low", "steps_to_convergence_diff_high",
        "steps_to_convergence_wilcoxon_stat", "steps_to_convergence_wilcoxon_p",
    }  # fmt: skip
    assert expected <= set(rows[0])
    assert rows[0]["n_seeds"] == 5


def test_paired_functions_reject_mismatched_inputs():
    with pytest.raises(ValueError):
        an.paired_bootstrap_iqm_diff(np.zeros(5), np.zeros(6), 10, 0)
    with pytest.raises(ValueError):
        an.paired_stratified_bootstrap_iqm_diff({"a": np.zeros(3)}, {"b": np.zeros(3)}, 10, 0)
    with pytest.raises(ValueError):
        an.paired_stratified_bootstrap_iqm_diff({"a": np.zeros(3)}, {"a": np.zeros(4)}, 10, 0)
    with pytest.raises(ValueError):
        an.arm_comparison_rows(
            {"default": np.zeros((5, 3)), "x": np.zeros((6, 3))}, np.array([0, 50, 100]), 100, "default"
        )


def test_steps_to_threshold_undefined_when_default_does_not_improve():
    steps = np.array([0, 50, 100])
    # The untrained default stands and banks survive reward, then dips: final IQM below step-0 IQM.
    default = np.array([[10.0, 6.0, 8.0]] * 5) + np.arange(5)[:, None] * 0.1
    arm = default + 1.0
    (row,) = an.arm_comparison_rows({"default": default, "arm": arm}, steps, 100, "default", 200, 0)
    assert row["default_not_improved"] is True
    for key in an._STT_KEYS:
        assert np.isnan(row[key]), key
    assert np.isfinite(row["auc_diff"]) and row["auc_diff"] == pytest.approx(1.0)


def test_steps_to_threshold_paired_interval_and_signed_rank():
    steps = np.array([0, 25, 50, 75, 100])
    n = 9
    jitter = np.random.default_rng(2).normal(0, 0.01, size=(n, 1))
    # Default reaches the threshold at step 75 on every seed, the arm at step 25 on the first six and 50 on the rest.
    default = np.tile([0.0, 2.0, 5.0, 9.5, 10.0], (n, 1)) + jitter
    arm = np.tile([0.0, 9.5, 9.8, 10.0, 10.0], (n, 1)) + jitter
    arm[6:, 1] = 5.0
    (row,) = an.arm_comparison_rows({"default": default, "arm": arm}, steps, 100, "default", 500, 0)
    assert row["default_not_improved"] is False
    d_stt = np.full(n, 75.0)
    a_stt = np.array([25.0] * 6 + [50.0] * 3)
    want = an.paired_bootstrap_iqm_diff(d_stt, a_stt, 500, 0)
    got = (row["steps_to_threshold_diff"], row["steps_to_threshold_diff_low"], row["steps_to_threshold_diff_high"])
    assert got == pytest.approx(want)
    assert row["steps_to_threshold_diff"] == pytest.approx(an.iqm(a_stt) - 75.0)
    res = stats.wilcoxon(a_stt - d_stt)
    assert row["steps_to_threshold_wilcoxon_stat"] == pytest.approx(res.statistic)
    assert row["steps_to_threshold_wilcoxon_p"] == pytest.approx(res.pvalue)
    assert row["n_reached"] == row["default_n_reached"] == n


def test_signed_rank_all_zero_differences():
    assert an.signed_rank(np.ones(4), np.ones(4)) == (0.0, 1.0)


def test_rolling_mean_is_trailing_with_partial_start():
    np.testing.assert_allclose(an.rolling_mean(np.array([0.0, 3.0, 6.0, 9.0]), 3), [0.0, 1.5, 3.0, 6.0])


def test_steps_to_convergence_uses_best_rolling_not_final():
    steps = np.arange(7) * 20
    # Peaks then collapses. Smoothed: 0, 5, 6.67, 10, 6.67, 3.33, 0 -> best 10, target 9, reached at index 3.
    # Against the final value the run would show no improvement at all.
    curve = np.array([0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0])
    assert an.steps_to_convergence(steps, curve, 120) == (60.0, True)


def test_steps_to_convergence_handles_negative_returns():
    steps = np.array([0, 50, 100])
    # Smoothed: -10, -7.5, -6.67 -> improvement 3.33, target -7.0, reached at step 100.
    assert an.steps_to_convergence(steps, np.array([-10.0, -5.0, -5.0]), 100) == (100.0, True)


def test_steps_to_convergence_no_improvement_counts_budget():
    steps = np.array([0, 50, 100])
    assert an.steps_to_convergence(steps, np.array([5.0, 4.0, 3.0]), 100) == (100.0, False)
    assert an.steps_to_convergence(steps, np.array([5.0, 5.0, 5.0]), 100) == (100.0, False)


def test_steps_to_convergence_defined_when_default_does_not_improve():
    steps = np.array([0, 25, 50, 75, 100])
    n = 9
    jitter = np.random.default_rng(3).normal(0, 0.01, size=(n, 1))
    default = np.tile([10.0, 8.0, 6.0, 6.0, 6.0], (n, 1)) + jitter  # never beats its start
    # Smoothed [10, 20, 23.3, 30, 30] -> target 28 at step 75; the last three seeds rise later and converge at 100.
    arm = np.tile([10.0, 30.0, 30.0, 30.0, 30.0], (n, 1)) + jitter
    arm[6:, 1] = 20.0
    (row,) = an.arm_comparison_rows({"default": default, "arm": arm}, steps, 100, "default", 500, 0)
    assert row["default_not_improved"] is True and np.isnan(row["steps_to_threshold_iqm"])
    d = np.array([an.steps_to_convergence(steps, r, 100)[0] for r in default])
    a = np.array([an.steps_to_convergence(steps, r, 100)[0] for r in arm])
    np.testing.assert_array_equal(d, 100.0)
    np.testing.assert_array_equal(a, [75.0] * 6 + [100.0] * 3)
    assert row["n_improved"] == n and row["default_n_improved"] == 0
    assert row["steps_to_convergence_iqm"] == pytest.approx(an.iqm(a))
    assert row["default_steps_to_convergence_iqm"] == pytest.approx(100.0)
    want = an.paired_bootstrap_iqm_diff(d, a, 500, 0)
    got = (
        row["steps_to_convergence_diff"],
        row["steps_to_convergence_diff_low"],
        row["steps_to_convergence_diff_high"],
    )
    assert got == pytest.approx(want)
    res = stats.wilcoxon(a - d)
    assert row["steps_to_convergence_wilcoxon_stat"] == pytest.approx(res.statistic)
    assert row["steps_to_convergence_wilcoxon_p"] == pytest.approx(res.pvalue)


STEPS3 = np.array([0, 50, 100])


def _lin(start, final, n=8):
    return np.tile([start, (start + final) / 2, final], (n, 1)).astype(float)


def test_normalization_points_default_improves():
    assert an.normalization_points({"d": _lin(10, 50), "a": _lin(10, 90)}, "d") == (10.0, 50.0)


def test_normalization_points_guard_uses_better_arm():
    assert an.normalization_points({"d": _lin(10, 8), "a": _lin(10, 30)}, "d") == (10.0, 30.0)


def test_normalization_points_neither_improves():
    assert an.normalization_points({"d": _lin(10, 8), "a": _lin(10, 10)}, "d") is None


def test_seed_block_row_width_rule():
    d = _lin(10, 50)
    const = {"d": d, "a": d + 5.0}
    row = an.seed_block_row(const, STEPS3, 100, "d", "a", max_width=0.25, n_resamples=500)
    d_auc = an.per_seed_scores(d, STEPS3, 100)["auc"]
    a_auc = an.per_seed_scores(const["a"], STEPS3, 100)["auc"]
    expected = an.iqm(an.normalize(a_auc, 10, 50)) - an.iqm(an.normalize(d_auc, 10, 50))
    assert row["norm_auc_diff"] == pytest.approx(expected)
    assert row["norm_auc_ci_width"] == pytest.approx(0.0)
    assert not row["add_block"] and not row["neither_improved"]

    spread = d + np.array([-40, -30, -20, -10, 10, 20, 30, 40.0])[:, None]
    row = an.seed_block_row({"d": d, "a": spread}, STEPS3, 100, "d", "a", max_width=0.25, n_resamples=500)
    assert row["norm_auc_ci_width"] > 0.25
    assert row["add_block"]


def test_seed_block_row_neither_improved_adds_block():
    flat = {"d": _lin(10, 10), "a": _lin(10, 10)}
    row = an.seed_block_row(flat, STEPS3, 100, "d", "a", max_width=0.25, n_resamples=100)
    assert row["neither_improved"] and row["add_block"]
    assert np.isnan(row["norm_auc_ci_width"]) and np.isnan(row["norm_auc_diff"])


def test_aggregate_excludes_tasks_without_scale():
    mid = np.linspace(0.2, 0.8, 8)[:, None]
    d_a = np.hstack([np.zeros((8, 1)), mid, np.ones((8, 1))])
    a_a = d_a + 0.1
    tasks = {
        "A": (STEPS3, {"d": d_a, "a": a_a}, 100),
        "B": (STEPS3, {"d": _lin(5, 5), "a": _lin(5, 4)}, 100),
    }
    rows = an.aggregate_rows(tasks, "d", n_resamples=200)
    assert len(rows) == 4
    assert all(r["n_tasks"] == 1 and r["excluded_tasks"] == "B" for r in rows)
    for metric, scores in (
        ("auc", np.array([an.auc(STEPS3, r, 100) for r in d_a])),
        ("final", d_a[:, -1]),
    ):
        row = next(r for r in rows if r["metric"] == metric and r["arm"] == "d")
        pt, lo, hi = an.stratified_bootstrap_iqm({"A": scores}, n_resamples=200)
        assert (row["iqm"], row["low"], row["high"]) == (pt, lo, hi)
        assert np.isnan(row["diff"])
        assert not np.isnan(next(r for r in rows if r["metric"] == metric and r["arm"] == "a")["diff"])
