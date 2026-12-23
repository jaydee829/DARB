import numpy as np
import pandas as pd
import pytest

from darb import analysis as an
from darb import pairwise as pw
from darb.callbacks import VALUE_DIAGNOSTICS

STEPS = np.array([0, 50, 100])
BUDGET = 100


def _curves(n: int = 8, seed: int = 0) -> np.ndarray:
    offset = np.random.default_rng(seed).normal(0, 0.5, size=(n, 1))
    return np.array([0.0, 5.0, 10.0]) + offset * np.array([0.0, 1.0, 1.0])


def _task(curves: dict[str, np.ndarray], ev: dict[str, np.ndarray] | None = None) -> pw.TaskCurves:
    return pw.TaskCurves(steps=STEPS, curves=curves, budget=BUDGET, explained_variance=ev or {})


def _rows_by_measure(rows: list[dict]) -> dict[str, dict]:
    return {r["measure"]: r for r in rows}


def test_largest_fall_uses_rolling_mean():
    assert pw.largest_fall(np.array([0, 3, 6, 9, 0, 0, 0.0])) == pytest.approx(6.0)
    assert pw.largest_fall(np.arange(6.0)) == 0.0


def test_pairwise_rows_columns_and_diff_sign():
    d = _curves()
    rows = pw.pairwise_rows("T", _task({"d": d, "a": d + 1.0}), pw.Comparison("a", "d"), "d")
    by = _rows_by_measure(rows)
    assert list(by) == list(pw.MEASURES)
    assert set(rows[0]) == {
        "task", "arm", "reference", "measure", "arm_iqm", "reference_iqm", "diff", "diff_low", "diff_high",
        "wilcoxon_p", "n_seeds",
    }  # fmt: skip
    assert by["final"]["diff"] == pytest.approx(1.0)
    assert by["final"]["arm"] == "a" and by["final"]["reference"] == "d" and by["final"]["n_seeds"] == 8


def test_pooled_norm_auc_matches_aggregate_rows():
    tasks = {"A": _task({"d": _curves(8, 0), "a": _curves(8, 1)}), "B": _task({"d": _curves(6, 2), "a": _curves(6, 3)})}
    pooled = _rows_by_measure(pw.pooled_rows(tasks, pw.Comparison("a", "d"), "d"))
    agg = an.aggregate_rows({t: (v.steps, v.curves, v.budget) for t, v in tasks.items()}, "d")
    for measure, metric in (("norm_auc", "auc"), ("norm_final", "final")):
        ref = next(r for r in agg if r["metric"] == metric and r["arm"] == "a")
        for col in ("diff", "diff_low", "diff_high"):
            assert pooled[measure][col] == ref[col]


def test_equivalence_verdict_uses_90_interval(monkeypatch):
    def fake(default, arm, n_resamples=an.N_RESAMPLES, rng_seed=an.RNG_SEED, ci=an.CI):
        return (0.0, -0.2, 0.2) if ci == 0.95 else (0.0, -0.1, 0.1)

    monkeypatch.setattr(pw, "paired_stratified_bootstrap_iqm_diff", fake)
    tasks = {"A": _task({"d": _curves(), "a": _curves()})}
    row = _rows_by_measure(pw.pooled_rows(tasks, pw.Comparison("a", "d", equivalence_margin=0.15), "d"))["norm_auc"]
    assert row["equivalent"] is True
    assert (row["diff_low"], row["diff_high"], row["diff_low_90"], row["diff_high_90"]) == (-0.2, 0.2, -0.1, 0.1)


def test_equivalence_identical_and_shifted_arms():
    d = _curves(10)
    tasks_same = {"A": _task({"d": d, "a": d.copy()})}
    tasks_shift = {"A": _task({"d": d, "a": d + 3.0})}  # 0.3 on the normalized scale
    cmp = pw.Comparison("a", "d", equivalence_margin=0.15)
    same = _rows_by_measure(pw.pooled_rows(tasks_same, cmp, "d"))
    shift = _rows_by_measure(pw.pooled_rows(tasks_shift, cmp, "d"))
    assert same["norm_auc"]["equivalent"] is True
    assert shift["norm_auc"]["equivalent"] is False
    assert same["norm_final"]["equivalent"] is None


def test_equivalent_is_none_without_margin():
    tasks = {"A": _task({"d": _curves(), "a": _curves(8, 1)})}
    rows = pw.pooled_rows(tasks, pw.Comparison("a", "d"), "d")
    assert all(r["equivalent"] is None and r["equivalence_margin"] is None for r in rows)


def test_intervals_95_and_90_share_resamples():
    tasks = {"A": _task({"d": _curves(), "a": _curves(8, 1)})}
    row = _rows_by_measure(pw.pooled_rows(tasks, pw.Comparison("a", "d"), "d"))["norm_auc"]
    assert row["diff_low"] <= row["diff_low_90"] <= row["diff_high_90"] <= row["diff_high"]


def test_threshold_comes_from_default_arm():
    d = np.tile([0.0, 4.0, 10.0], (6, 1))  # threshold 9 at default's 90% of 0..10
    a = np.tile([0.0, 12.0, 20.0], (6, 1))  # its own 90% threshold would be 18
    by = _rows_by_measure(pw.pairwise_rows("T", _task({"d": d, "a": a}), pw.Comparison("a", "d"), "d"))
    assert by["steps_to_threshold"]["arm_iqm"] == 50 and by["steps_to_threshold"]["reference_iqm"] == 100
    # Reference is the other arm: threshold must still be the default's (9), not the reference's own (18).
    by2 = _rows_by_measure(pw.pairwise_rows("T", _task({"d": d, "a": a}), pw.Comparison("d", "a"), "d"))
    assert by2["steps_to_threshold"]["arm_iqm"] == 100 and by2["steps_to_threshold"]["reference_iqm"] == 50


def test_steps_to_threshold_nan_when_default_did_not_improve():
    d = np.tile([5.0, 4.0, 3.0], (6, 1))
    a = np.tile([5.0, 6.0, 7.0], (6, 1))
    by = _rows_by_measure(pw.pairwise_rows("T", _task({"d": d, "a": a}), pw.Comparison("a", "d"), "d"))
    assert np.isnan(by["steps_to_threshold"]["diff"])
    assert not np.isnan(by["auc"]["diff"])
    assert not np.isnan(by["norm_auc"]["diff"])  # arm a gives the task a scale


def test_no_scale_task_pairwise_nan_and_pooled_excluded():
    flat = np.tile([5.0, 4.0, 3.0], (6, 1))
    t_bad = _task({"d": flat, "a": flat - 1}, {"d": np.zeros(6), "a": np.zeros(6)})
    by = _rows_by_measure(pw.pairwise_rows("B", t_bad, pw.Comparison("a", "d", stability=True), "d"))
    assert np.isnan(by["norm_auc"]["diff"]) and np.isnan(by["largest_fall"]["diff"])
    assert not np.isnan(by["auc"]["diff"])
    tasks = {"A": _task({"d": _curves(), "a": _curves(8, 1)}), "B": t_bad}
    rows = pw.pooled_rows(tasks, pw.Comparison("a", "d"), "d")
    assert all(r["n_tasks"] == 1 and r["excluded_tasks"] == "B" for r in rows)


def test_pooled_rows_raises_when_no_task_has_a_scale():
    flat = np.tile([5.0, 4.0, 3.0], (6, 1))
    with pytest.raises(ValueError, match="scale"):
        pw.pooled_rows({"B": _task({"d": flat, "a": flat})}, pw.Comparison("a", "d"), "d")


def test_explained_variance_ignores_nan_and_rejects_all_nan(tmp_path):
    dirs = []
    for i, ev in enumerate(([0.2, np.nan, 0.6], [0.5, 0.5])):
        d = tmp_path / f"r{i}"
        d.mkdir()
        pd.DataFrame({"update": range(len(ev)), "step": 0, "explained_variance": ev}).to_csv(
            d / VALUE_DIAGNOSTICS, index=False
        )
        dirs.append(d)
    np.testing.assert_allclose(pw.load_explained_variance(dirs), [0.4, 0.5])
    bad = tmp_path / "bad"
    bad.mkdir()
    pd.DataFrame({"update": [0, 1], "step": 0, "explained_variance": [np.nan, np.nan]}).to_csv(
        bad / VALUE_DIAGNOSTICS, index=False
    )
    with pytest.raises(ValueError, match="bad"):
        pw.load_explained_variance([dirs[0], bad])


def test_stability_rows_only_when_requested():
    ev = {"d": np.linspace(0.2, 0.6, 8), "a": np.linspace(0.3, 0.7, 8)}
    tasks = {"A": _task({"d": _curves(), "a": _curves(8, 1)}, ev)}
    off = pw.pooled_rows(tasks, pw.Comparison("a", "d"), "d")
    on = pw.pooled_rows(tasks, pw.Comparison("a", "d", stability=True), "d")
    assert [r["measure"] for r in off] == ["norm_auc", "norm_final"]
    assert [r["measure"] for r in on] == ["norm_auc", "norm_final", *pw.STABILITY_MEASURES]
    assert _rows_by_measure(on)["explained_variance"]["diff"] == pytest.approx(0.1)
    p_off = pw.pairwise_rows("A", tasks["A"], pw.Comparison("a", "d"), "d")
    p_on = pw.pairwise_rows("A", tasks["A"], pw.Comparison("a", "d", stability=True), "d")
    assert len(p_on) == len(p_off) + 2


def test_missing_explained_variance_raises_when_stability_requested():
    cmp = pw.Comparison("a", "d", stability=True)
    no_ev = _task({"d": _curves(), "a": _curves(8, 1)}, {"d": np.zeros(8)})
    with pytest.raises(ValueError, match=r"task 'A'.*'a'"):
        pw.pairwise_rows("A", no_ev, cmp, "d")
    with pytest.raises(ValueError, match=r"task 'A'.*'a'"):
        pw.pooled_rows({"A": no_ev}, cmp, "d")
    ok = _task({"d": _curves(), "a": _curves(8, 1)}, {"d": np.zeros(8), "a": np.zeros(8)})
    with pytest.raises(ValueError, match=r"task 'B'.*'d'"):
        pw.pooled_rows({"A": ok, "B": _task({"d": _curves(), "a": _curves()}, {"a": np.zeros(8)})}, cmp, "d")


def test_missing_explained_variance_ignored_without_stability():
    no_ev = _task({"d": _curves(), "a": _curves(8, 1)})
    assert len(pw.pairwise_rows("A", no_ev, pw.Comparison("a", "d"), "d")) == len(pw.MEASURES)
    assert len(pw.pooled_rows({"A": no_ev}, pw.Comparison("a", "d"), "d")) == 2


def test_stability_pool_leaves_out_no_scale_tasks_for_every_measure():
    flat = np.tile([5.0, 4.0, 3.0], (6, 1))
    ev_a = {"d": np.full(8, 0.2), "a": np.full(8, 0.5)}
    ev_b = {"d": np.full(6, 0.9), "a": np.full(6, -0.9)}
    tasks = {"A": _task({"d": _curves(), "a": _curves(8, 1)}, ev_a), "B": _task({"d": flat, "a": flat - 1}, ev_b)}
    rows = pw.pooled_rows(tasks, pw.Comparison("a", "d", stability=True), "d")
    assert [r["measure"] for r in rows] == ["norm_auc", "norm_final", *pw.STABILITY_MEASURES]
    assert all(r["n_tasks"] == 1 and r["excluded_tasks"] == "B" for r in rows)
    assert _rows_by_measure(rows)["explained_variance"]["diff"] == pytest.approx(0.3)
    no_ev_b = {"A": tasks["A"], "B": _task({"d": flat, "a": flat - 1}, {"d": np.zeros(6)})}
    with pytest.raises(ValueError, match="task 'B'"):
        pw.pooled_rows(no_ev_b, pw.Comparison("a", "d", stability=True), "d")


def _pool_tasks(*, no_scale_b: bool = False) -> dict[str, pw.TaskCurves]:
    flat = np.tile([5.0, 4.0, 3.0], (6, 1))
    b = _task({"d": flat, "a": flat - 1}) if no_scale_b else _task({"d": _curves(6, 2), "a": _curves(6, 3)})
    return {"A": _task({"d": _curves(8, 0), "a": _curves(8, 1)}), "B": b}


def _norm_auc(rows: list[dict]) -> dict:
    return _rows_by_measure(rows)["norm_auc"]


def test_full_pool_gives_a_verdict_and_no_unanalyzed_tasks():
    cmp = pw.Comparison("a", "d", equivalence_margin=0.15)
    rows = pw.pooled_rows(_pool_tasks(), cmp, "d")
    assert _norm_auc(rows)["equivalent"] in (True, False)
    assert all(r["excluded_tasks"] == "" and r["unanalyzed_tasks"] == "" for r in rows)


def test_pool_missing_a_configured_task_has_no_verdict_and_names_it():
    cmp = pw.Comparison("a", "d", equivalence_margin=0.15)
    rows = pw.pooled_rows(_pool_tasks(), cmp, "d", unanalyzed=["C"])
    row = _norm_auc(rows)
    assert row["equivalent"] is None and row["unanalyzed_tasks"] == "C"
    assert not np.isnan(row["diff_low_90"]) and not np.isnan(row["diff_high_90"])
    assert all(r["equivalent"] is None for r in rows)


def test_pool_with_an_excluded_task_has_no_verdict_and_names_it():
    cmp = pw.Comparison("a", "d", equivalence_margin=0.15)
    row = _norm_auc(pw.pooled_rows(_pool_tasks(no_scale_b=True), cmp, "d"))
    assert row["equivalent"] is None and row["excluded_tasks"] == "B" and row["unanalyzed_tasks"] == ""
