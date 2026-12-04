from typing import Any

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


def test_vertices_are_all_distinct_corners():
    from darb.analytic.tightness import _vertices

    low, high = -np.ones(4), np.ones(4)
    v = {tuple(a) for a in _vertices(low, high)}
    assert len(v) == 16 and all(abs(x) == 1 for a in v for x in a)


def test_forward_df_matches_independent_one_step_computation():
    # Independent path: a fresh env, explicit reset-free state restore, loop over corners by hand.
    import itertools

    import gymnasium as gym

    import darb.adapters.mujoco  # noqa: F401
    from darb.components import ComponentRewardWrapper

    state = sample_states("Hopper-v5", 1, seed=0)[0]
    env = ComponentRewardWrapper(gym.make("Hopper-v5"))
    env.reset(seed=0)
    u: Any = env.unwrapped

    def fwd(a):
        u.set_state(*state)
        u.data.qacc_warmstart[:] = 0.0
        u.data.time = 0.0
        return env.step(np.asarray(a, dtype=np.float32))[4]["darb_components"]["forward"]

    f0 = fwd(np.zeros(3))
    expected = max(abs(fwd(a) - f0) for a in itertools.product((-1.0, 1.0), repeat=3))
    assert expected > 0
    assert action_driven_df("Hopper-v5", [state], ["forward"])["forward"] == pytest.approx(expected)


def test_repeated_evaluation_is_exact_with_contacts_and_dirty_solver():
    from darb.analytic.tightness import _OneStep

    ev = _OneStep("Ant-v5", ["forward", "ctrl", "contact"])
    zero = np.zeros(8, dtype=np.float32)
    for state in sample_states("Ant-v5", 4, seed=0):
        first = ev.f(state, zero)
        ev.f(state, np.ones(8, dtype=np.float32))
        ev.f(state, -np.ones(8, dtype=np.float32))
        assert ev.f(state, zero) == first


def test_outcomes_cover_every_vertex_per_state():
    from darb.analytic.tightness import _OneStep

    ev = _OneStep("Hopper-v5", ["forward"])
    assert len(list(ev.outcomes(sample_states("Hopper-v5", 2, seed=0)))) == 2 * 2**3
