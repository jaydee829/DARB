from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from darb.analysis import iqm
from darb.plots import KINDS, plot_df_vs_bound, plot_kc_error, plot_learning_curves, tracker_curves
from darb.tracker_log import STATS, TrackerLog, save_log, summarize

RANGES = {"a": 4.0, "b": 5.0}


def make_log(seed: int, T: int = 40, E: int = 2) -> TrackerLog:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(T, E, 3)).astype(np.float32)
    f[..., 2] = 1.0
    f0 = f + rng.normal(scale=0.1, size=f.shape).astype(np.float32)
    z = np.zeros((T, E), bool)
    return TrackerLog(["a", "b", "survive"], ["dense", "dense", "sparse"], f, f0, z, z.copy(), 0.01, 100)


@pytest.fixture
def logs(tmp_path: Path) -> tuple[list[Path], list[TrackerLog]]:
    made = [make_log(s) for s in range(3)]
    paths = []
    for i, log in enumerate(made):
        p = tmp_path / f"run{i}.npz"
        save_log(log, p)
        paths.append(p)
    return paths, made


@pytest.fixture
def curves(logs) -> dict[str, np.ndarray]:
    return tracker_curves(logs[0], half_life=10, analytic_ranges=RANGES, every=10)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def labels(ax) -> list[str]:
    return [line.get_label() for line in ax.get_lines()]


def test_tracker_curves_last_point_matches_summarize(logs, curves):
    _, made = logs
    assert curves["steps"].shape == (4,)
    np.testing.assert_array_equal(curves["steps"], 100 + np.array([10, 20, 30, 40]) * 2)
    for key, val in curves.items():
        if key == "steps":
            continue
        assert val.shape == (3, 4)
    for r, log in enumerate(made):
        full = summarize(log, len(log.f), 10, RANGES)
        for key, v in full.items():
            np.testing.assert_allclose(curves[key][r, -1], v, equal_nan=True)


def test_tracker_curves_includes_final_row_when_not_multiple(logs):
    out = tracker_curves(logs[0], half_life=10, analytic_ranges=None, every=15)
    np.testing.assert_array_equal(out["steps"], 100 + np.array([15, 30, 40]) * 2)


def legend_labels(fig) -> list[str]:
    (legend,) = fig.legends
    return [t.get_text() for t in legend.get_texts()]


def test_learning_curves_one_line_per_arm_with_readable_labels():
    rng = np.random.default_rng(0)
    steps = np.arange(100, 1100, 100)
    fig = plot_learning_curves(steps, {"default": rng.normal(size=(5, 10)), "darb": rng.normal(size=(5, 10))}, "T")
    (ax,) = fig.axes
    assert labels(ax) == ["Default Weights", "Darb"]
    assert ax.get_xlabel() == "Environment Steps" and "95% Bootstrap CI" in ax.get_ylabel()
    assert ax.get_xlim()[0] == 0


def test_df_vs_bound_panel_per_component_shared_bounds(curves):
    fig = plot_df_vs_bound(curves, {"a": 2.0, "b": 3.0}, "all", "T", half_life=10)
    assert len(fig.axes) == 2 and fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    left = fig.axes[0].get_xlim()[0]
    assert left <= curves["steps"][0] and left in fig.axes[0].get_xticks()
    assert all(ax.get_xlim()[0] == left for ax in fig.axes)
    ax = fig.axes[0]
    data = [ln for ln in ax.get_lines() if np.asarray(ln.get_xdata()).size > 2]
    assert len(data) == len(KINDS) * len(STATS)
    # First data line: action-driven max of component a over its bound.
    np.testing.assert_allclose(
        np.asarray(data[0].get_ydata())[-1], iqm(curves["tracker/action/all/max/a"][:, -1] / 2.0)
    )
    assert "Decayed Max (Half-Life 10 Steps)" in legend_labels(fig)
    assert {"Action-Driven", "Consecutive", "Analytic Bound"} <= set(legend_labels(fig))


def test_kc_error_rows_are_range_bases(curves):
    kc = {"a": 0.4, "b": 0.6}
    fig = plot_kc_error(curves, kc, "all", "T")
    assert len(fig.axes) == 4 and len({ax.get_ylim() for ax in fig.axes}) == 1
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0] == "Action-Driven Change, Analytic Range" and titles[3] == "Consecutive Change, Observed Range"
    data = [ln for ln in fig.axes[0].get_lines() if np.asarray(ln.get_xdata()).size > 2]
    want = iqm(curves["tracker/action/all/max/kc_analytic/a"][:, -1]) - 0.4
    np.testing.assert_allclose(np.asarray(data[0].get_ydata())[-1], want)
    assert legend_labels(fig)[:2] == ["A", "B"]
