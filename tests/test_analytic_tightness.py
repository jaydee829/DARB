import numpy as np
import pytest

from darb.analytic.tightness import action_driven_df, numerical_estimates, observed_f_range, sample_states


def test_sample_states_deterministic():
    a = sample_states("Hopper-v5", 20, seed=0)
    b = sample_states("Hopper-v5", 20, seed=0)
    assert len(a) == 20
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))


def test_sample_states_depend_on_seed():
    a = sample_states("Hopper-v5", 5, seed=0)
    b = sample_states("Hopper-v5", 5, seed=1)
    assert not np.array_equal(a[0][0], b[0][0])


def test_ctrl_numerical_equals_closed_form():
    # f_ctrl depends only on the action, so the vertex-vs-zero change is exactly sum a_max^2 = n.
    est = action_driven_df("Hopper-v5", sample_states("Hopper-v5", 5, seed=0), ["ctrl"])
    assert est["ctrl"] == pytest.approx(3.0)


def test_zero_action_change_is_zero():
    # Restoring state must be exact: two zero-action evaluations from one state give identical f.
    from darb.analytic.tightness import _OneStep

    ev = _OneStep("Hopper-v5", ["forward", "ctrl"])
    state = sample_states("Hopper-v5", 1, seed=0)[0]
    zero = np.zeros(ev.u.action_space.shape, dtype=np.float32)
    ev.f(state, np.ones_like(zero))  # dirty the solver state in between
    assert ev.f(state, zero) == ev.f(state, zero)


def test_numerical_estimates_shape_and_consistency():
    est = numerical_estimates("Hopper-v5", 3, seed=0)
    assert set(est) == {"forward", "ctrl"}
    for v in est.values():
        assert v["range_min"] <= v["range_max"]
        assert v["max_abs_df"] <= v["range_max"] - v["range_min"] + 1e-9
    assert est["ctrl"]["range_min"] == pytest.approx(-3.0)
    assert est["ctrl"]["range_max"] == pytest.approx(0.0)


def test_observed_range_contains_zero_action_value():
    r = observed_f_range("Hopper-v5", sample_states("Hopper-v5", 2, seed=0), ["ctrl"])
    assert r["ctrl"][1] == pytest.approx(0.0)


def test_ant_contact_is_dense_component():
    est = numerical_estimates("Ant-v5", 1, seed=0)
    assert set(est) == {"forward", "ctrl", "contact"}
    assert est["ctrl"]["max_abs_df"] == pytest.approx(8.0)


def test_sparse_component_rejected():
    with pytest.raises(KeyError):
        action_driven_df("Hopper-v5", sample_states("Hopper-v5", 1, seed=0), ["survive"])
