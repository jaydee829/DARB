from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from darb.analysis import iqm
from darb.plots import (
    plot_consecutive_vs_action,
    plot_gradient_match,
    plot_learning_curves,
    plot_shadow_kc,
    tracker_curves,
)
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


def test_learning_curves_one_line_per_arm():
    rng = np.random.default_rng(0)
    steps = np.arange(0, 1000, 100)
    fig = plot_learning_curves(steps, {"default": rng.normal(size=(5, 10)), "darb": rng.normal(size=(5, 10))}, "T")
    (ax,) = fig.axes
    assert labels(ax) == ["default", "darb"]


def test_shadow_kc_panel_per_stat_with_analytic_lines(curves):
    fig = plot_shadow_kc(curves, {"a": 0.4, "b": 0.6}, "action", "all")
    assert len(fig.axes) == len(STATS)
    assert labels(fig.axes[0]) == ["a", "b", "a analytic", "b analytic"]


def test_gradient_match_lines(curves):
    fig = plot_gradient_match(curves, {"a": 2.0, "b": 3.0}, "all")
    (ax,) = fig.axes
    assert labels(ax)[:2] == ["a", "b"]
    y = np.asarray(ax.get_lines()[0].get_ydata())
    np.testing.assert_allclose(y[-1], iqm(curves["tracker/action/all/max/a"][:, -1] / 2.0))


def test_consecutive_vs_action_axes(curves):
    fig = plot_consecutive_vs_action(curves, "all")
    assert len(fig.axes) == 2 * len(STATS)
    assert labels(fig.axes[0])[:2] == ["a", "b"]
    assert labels(fig.axes[-1])[:2] == ["a", "b"]
