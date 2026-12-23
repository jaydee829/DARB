"""Tests for the online DARB rule and its running statistics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from darb.online_rule import (
    DegenerateComponentError,
    RunningStats,
    even_weights,
    smoothing_factor,
    step_towards,
    target_weights,
)
from darb.tracker_log import TrackerLog, consecutive_abs_df, pooled, sparse_event_mask

BOUNDS = Path(__file__).parents[1] / "studies/analytic_gradients/results/analytic_bounds.csv"


def _stats(f_min: list[float], f_max: list[float], max_df: list[float], names: list[str]) -> RunningStats:
    s = RunningStats(names, ["dense"] * len(names))
    s.f_min, s.f_max, s.max_abs_df = np.array(f_min), np.array(f_max), np.array(max_df)
    return s


def test_stats_match_tracker_log() -> None:
    rng = np.random.default_rng(0)
    T, E = 200, 3
    f = rng.normal(size=(T, E, 3)).astype(np.float32)
    f[..., 2] = rng.integers(0, 3, size=(T, E)) * 10.0
    done = rng.random((T, E)) < 0.1
    log = TrackerLog(["a", "b", "s"], ["dense", "dense", "sparse"], f, f, done, np.zeros_like(done), 1.0, 0)

    stats = RunningStats(log.names, log.kinds)
    for t in range(T):
        stats.push(f[t], done[t])

    ch = consecutive_abs_df(log)
    ch[sparse_event_mask(log)] = np.nan
    expected = np.nanmax(pooled(ch)[:, :2], axis=0)
    assert np.array_equal(stats.max_abs_df, expected)
    flat = pooled(f.astype(np.float64))[:, :2]
    assert np.array_equal(stats.f_max - stats.f_min, flat.max(axis=0) - flat.min(axis=0))


def test_push_rounds_float64_input_to_float32() -> None:
    s = RunningStats(["a", "b"], ["dense", "dense"])
    no = np.array([False])
    s.push(np.array([[1.0, 0.1]]), no)
    s.push(np.array([[1.0 + 1e-12, 0.1]]), no)
    # 1 + 1e-12 rounds to 1 in float32, so no change; 0.1 keeps its float32 value.
    assert np.array_equal(s.max_abs_df, [0.0, 0.0])
    assert np.array_equal(s.f_max, [1.0, float(np.float32(0.1))])


def test_one_step_episode_counts_for_range_only() -> None:
    s = RunningStats(["a", "b"], ["dense", "dense"])
    s.push(np.array([[0.0, 0.0]]), np.array([True]))
    s.push(np.array([[5.0, 0.0]]), np.array([True]))
    assert s.f_max[0] == 5
    assert np.array_equal(s.max_abs_df, [0.0, 0.0])


def test_sparse_event_step_excluded_from_changes_but_not_range() -> None:
    s = RunningStats(["a", "b", "s"], ["dense", "dense", "sparse"])
    no = np.array([False])
    s.push(np.array([[0.0, 0.0, 0.0]]), no)
    s.push(np.array([[1.0, 0.0, 0.0]]), no)
    s.push(np.array([[50.0, 0.0, 1.0]]), no)
    assert s.max_abs_df[0] == 1.0
    assert s.f_max[0] == 50.0


def test_continue_from_does_not_bridge_the_boundary() -> None:
    warm = RunningStats(["a", "b"], ["dense", "dense"])
    no = np.array([False])
    warm.push(np.array([[1.0, 0.0]]), no)
    warm.push(np.array([[0.0, 0.0]]), no)
    run = RunningStats(["a", "b"], ["dense", "dense"])
    run.continue_from(warm)
    run.push(np.array([[100.0, 0.0]]), no)
    assert run.max_abs_df[0] == 1.0
    assert run.f_max[0] == 100.0
    run.push(np.array([[98.0, 0.0]]), no)
    assert run.max_abs_df[0] == 2.0


def test_even_weights_worked_example() -> None:
    s = _stats([0, 0, 0], [5.735, 7.064, 20.509], [1, 1, 1], ["forward", "ctrl", "contact"])
    k = {"forward": 1.0, "ctrl": 0.5, "contact": 0.0005}
    total = 5.735 + 3.532 + 0.0102545
    w = even_weights(s, k)
    for name, rng in zip(s.dense, [5.735, 7.064, 20.509], strict=True):
        assert w[name] * rng == pytest.approx(total / 3)


def test_target_weights_match_analytic_rows() -> None:
    d = pd.read_csv(BOUNDS)
    d = d[d.task == "Ant-v5"]
    s = _stats(d.range_min.tolist(), d.range_max.tolist(), d.max_abs_df.tolist(), d.component.tolist())
    w = target_weights(s, dict(zip(d.component, d.k_gym, strict=True)))
    for name, raw in zip(d.component, d.raw_weight, strict=True):
        assert w[name] == pytest.approx(raw, rel=1e-9)


@pytest.mark.parametrize("forward_range", [2.0, 9.0])
def test_two_term_ratio_is_change_ratio(forward_range: float) -> None:
    s = _stats([0, 0], [forward_range, 3.0], [0.7, 0.2], ["forward", "ctrl"])
    w = target_weights(s, {"forward": 1.0, "ctrl": 0.5})
    assert w["ctrl"] / w["forward"] == pytest.approx(0.7 / 0.2)


def test_zero_range_names_the_term() -> None:
    s = _stats([0, 1], [5, 1], [1, 1], ["forward", "ctrl"])
    k = {"forward": 1.0, "ctrl": 0.5}
    for fn in (even_weights, target_weights):
        with pytest.raises(DegenerateComponentError, match="ctrl"):
            fn(s, k)


def test_no_change_observed_raises() -> None:
    s = _stats([0, 0], [1, 1], [0, 0], ["forward", "ctrl"])
    with pytest.raises(DegenerateComponentError):
        target_weights(s, {"forward": 1.0, "ctrl": 0.5})


def test_needs_two_dense_components() -> None:
    with pytest.raises(ValueError):
        RunningStats(["a"], ["dense"])
    with pytest.raises(ValueError):
        RunningStats(["a", "s"], ["dense", "sparse"])


def test_smoothing_factor() -> None:
    assert smoothing_factor(2048, None) == 1.0
    assert smoothing_factor(20_000, 20_000) == 0.5
    assert smoothing_factor(2048, 20_000) == pytest.approx(1 - 0.5**0.1024)


def test_step_towards_full_factor_is_exact() -> None:
    applied, target = {"a": 0.1, "b": 0.3}, {"a": 0.7, "b": 0.123456789}
    assert step_towards(applied, target, 1.0) == target
    half = step_towards(applied, target, 0.5)
    assert half["a"] == pytest.approx(0.4)
