import numpy as np
import pytest
from arm_study_fakes import write_schedule

from darb.weight_analysis import load_applied_weights, weight_ratio_rows

NAMES = ["forward", "ctrl", "contact"]


def test_load_applied_weights_thins_and_keeps_ends(tmp_path):
    step = np.arange(5000) * 512
    applied = [np.random.default_rng(s).random((5000, 3)) for s in range(2)]
    dirs = [tmp_path / f"seed{s}" for s in range(2)]
    for d, a in zip(dirs, applied, strict=True):
        write_schedule(d, step, NAMES, a)
    steps, names, out = load_applied_weights(dirs)
    assert names == NAMES
    assert len(steps) <= 200 and out.shape == (2, len(steps), 3)
    assert steps[0] == 0 and steps[-1] == step[-1]
    gaps = np.diff(steps) // 512
    assert gaps.max() - gaps.min() <= 1
    # Rows stay matched to their steps and seeds.
    for s in range(2):
        np.testing.assert_array_equal(out[s], applied[s][steps // 512])


def test_load_applied_weights_keeps_every_row_of_a_short_schedule(tmp_path):
    write_schedule(tmp_path, np.arange(5) * 10, NAMES, np.ones((5, 3)))
    steps, _, _ = load_applied_weights([tmp_path])
    np.testing.assert_array_equal(steps, [0, 10, 20, 30, 40])


def test_load_applied_weights_rejects_mismatched_steps(tmp_path):
    write_schedule(tmp_path / "a", np.arange(4) * 10, NAMES, np.ones((4, 3)))
    # Same length and ends, so only a comparison of the full schedule finds it.
    write_schedule(tmp_path / "b", np.array([0, 10, 21, 30]), NAMES, np.ones((4, 3)))
    write_schedule(tmp_path / "c", np.arange(4) * 10, ["forward", "contact", "ctrl"], np.ones((4, 3)))
    with pytest.raises(ValueError, match="steps differ.*b"):
        load_applied_weights([tmp_path / "a", tmp_path / "b"], max_points=2)
    with pytest.raises(ValueError, match="components differ.*c"):
        load_applied_weights([tmp_path / "a", tmp_path / "c"])


def test_weight_ratio_is_one_for_analytic_weights():
    analytic = {"contact": 0.15, "forward": 0.5, "ctrl": 0.6}
    weights = np.array([[analytic[n] for n in NAMES]] * 4)
    # A common factor per seed leaves relative weights unchanged.
    rows = weight_ratio_rows("T", "online", weights * np.array([[1.0], [2.0], [3.0], [4.0]]), NAMES, analytic)
    assert [r["component"] for r in rows] == ["ctrl", "contact"]
    assert list(rows[0]) == ["task", "arm", "component", "ratio_iqm", "ratio_low", "ratio_high", "n_seeds"]
    for r in rows:
        assert (r["task"], r["arm"], r["n_seeds"]) == ("T", "online", 4)
        assert [r["ratio_iqm"], r["ratio_low"], r["ratio_high"]] == pytest.approx([1.0, 1.0, 1.0])


def test_weight_ratio_direction():
    (row,) = weight_ratio_rows("T", "o", np.array([[2.0, 3.0]] * 3), ["forward", "ctrl"], {"forward": 1.0, "ctrl": 0.5})
    assert row["ratio_iqm"] == pytest.approx(3.0)
