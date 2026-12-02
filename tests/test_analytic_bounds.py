import pytest

from darb.analytic.bounds import (
    GridNotConvergedError,
    GridSpec,
    contact_range,
    ctrl_bound,
    forward_bound,
    grid_max,
)
from darb.analytic.model import unwrapped


@pytest.mark.parametrize("env_id,n", [("Hopper-v5", 3), ("Walker2d-v5", 6), ("HalfCheetah-v5", 6), ("Ant-v5", 8)])
def test_ctrl_bound(env_id, n):
    b = ctrl_bound(unwrapped(env_id))
    assert (b.range_min, b.range_max, b.max_abs_df) == (-n, 0.0, n)
    assert b.range_labels == ("closed form",) and b.df_labels == ("closed form",) and b.range_kind == "dynamics"
    assert b.span == n


def test_contact_range_ant_default():
    assert contact_range(unwrapped("Ant-v5")) == (-78.0, 0.0)


def test_contact_range_reads_model():
    assert contact_range(unwrapped("Ant-v5", contact_force_range=(-2.0, 2.0))) == (-312.0, 0.0)


def spiky_fn(q):
    # A narrow peak that each refinement samples closer to, so the max keeps growing.
    return 1.0 / (1e-3 + abs(q[0] - 0.5))


def test_grid_max_converges_on_smooth_fn():
    # Convergence is relative, so the guarantee is rel_tol of a nonzero max, not an absolute error near 0.
    spec = GridSpec()
    r = grid_max(lambda q: 1.0 - (q[0] - 0.3) ** 2, {0: (-1.0, 1.0)}, spec)
    assert r.value == pytest.approx(1.0, rel=spec.rel_tol) and r.history == tuple(sorted(r.history))
    assert r.value <= 1.0 and r.argmax[0] == pytest.approx(0.3, abs=0.25)


def test_grid_max_raises_when_cap_hit():
    with pytest.raises(GridNotConvergedError):
        grid_max(spiky_fn, {0: (-1.0, 1.0)}, GridSpec(start=3, cap=5, rel_tol=1e-9))


def test_forward_bound_hopper_labels_and_sign():
    b = forward_bound(unwrapped("Hopper-v5"))
    assert b.range_min == -b.range_max and b.range_max > 0 and b.max_abs_df > 0
    assert b.range_labels == ("assumption", "grid max") and b.range_kind == "dynamics"


def test_forward_range_reads_model():
    u = unwrapped("Hopper-v5")
    base = forward_bound(u).range_max
    u.model.dof_damping[3:6] *= 2
    assert forward_bound(u).range_max == pytest.approx(base / 2, rel=1e-6)  # v_max is linear in 1/damping


def test_forward_df_scales_with_dt():
    # max_abs_df is per env step: doubling frame_skip doubles it.
    assert forward_bound(unwrapped("Hopper-v5", frame_skip=8)).max_abs_df == pytest.approx(
        2 * forward_bound(unwrapped("Hopper-v5")).max_abs_df, rel=1e-6
    )


def test_grid_max_not_fooled_by_single_plateau():
    # The 9- and 17-point grids both peak at the shared point q=0; the spike at 0.0625 first appears at 33 points.
    def fn(q):
        return 1.0 - q[0] ** 2 + max(0.0, 1.0 - abs(q[0] - 0.0625) / 0.03)

    r = grid_max(fn, {0: (-1.0, 1.0)}, GridSpec(cap=129))
    assert r.history[:2] == (1.0, 1.0) and r.value > 1.9 and r.points == 129
