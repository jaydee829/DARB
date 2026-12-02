import numpy as np
import pytest
from mujoco import MjData, mj_contactForce, mj_fullM, mj_jacBody, mj_rnePostConstraint, mj_step  # ty: ignore[missing-module-member]

from darb.analytic.bounds import (
    GridNotConvergedError,
    GridSpec,
    clip_square_change,
    com_based_wrench,
    contact_bound,
    contact_range,
    ctrl_bound,
    foot_wrench_sensitivity,
    forward_bound,
    forward_rate,
    grid_max,
    integrator_assumption,
)
from darb.analytic.model import unwrapped
from darb.analytic.stance import leg_dofs, set_configuration, stance_bodies

COARSE = GridSpec(start=3, cap=9, rel_tol=1.0)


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
    # A narrow peak at 0.5 + 1/pi, which no dyadic grid node hits, so refinements keep landing closer to it and
    # the max keeps growing instead of settling.
    return 1.0 / (1e-6 + abs(q[0] - (0.5 + 1.0 / np.pi)))


def test_grid_max_converges_on_smooth_fn():
    # Convergence is relative, so the guarantee is rel_tol of a nonzero max, not an absolute error near 0.
    spec = GridSpec()
    r = grid_max(lambda q: 1.0 - (q[0] - 0.3) ** 2, {0: (-1.0, 1.0)}, spec)
    assert r.value == pytest.approx(1.0, rel=spec.rel_tol) and r.history == tuple(sorted(r.history))
    assert r.value <= 1.0 and r.argmax[0] == pytest.approx(0.3, abs=0.25)


def test_grid_max_raises_when_cap_hit():
    # The cap allows five grids (3, 5, 9, 17, 33), enough for a smooth function to converge, so the spike raises
    # because its max keeps growing, not because the cap leaves no room to settle.
    spec = GridSpec(start=3, cap=33, rel_tol=0.01)
    assert grid_max(lambda q: 1.0 - (q[0] - 0.3) ** 2, {0: (-1.0, 1.0)}, spec).points <= 33
    with pytest.raises(GridNotConvergedError):
        grid_max(spiky_fn, {0: (-1.0, 1.0)}, spec)


@pytest.fixture(scope="module")
def hopper_forward():
    return forward_bound(unwrapped("Hopper-v5"))


def test_forward_bound_hopper_labels_and_sign(hopper_forward):
    b = hopper_forward
    assert b.range_min == -b.range_max and b.range_max == pytest.approx(400) and b.max_abs_df > 0
    assert b.range_labels == ("assumption", "grid max") and b.range_kind == "dynamics"
    assert b.df_labels == ("assumption", "grid max")


def test_forward_range_reads_model():
    u = unwrapped("Hopper-v5")
    base = forward_bound(u, COARSE).range_max
    u.model.dof_damping[3:6] *= 2
    assert forward_bound(u, COARSE).range_max == pytest.approx(base / 2, rel=1e-6)  # v_max is linear in 1/damping


def test_forward_df_scales_with_dt():
    # max_abs_df is per env step: doubling frame_skip doubles it.
    assert forward_bound(unwrapped("Hopper-v5", frame_skip=8), COARSE).max_abs_df == pytest.approx(
        2 * forward_bound(unwrapped("Hopper-v5"), COARSE).max_abs_df, rel=1e-6
    )


def test_forward_notes_state_domain_modes_and_assumptions(hopper_forward):
    notes = hopper_forward.notes
    assert "sit at qpos0 during the grid" not in notes
    assert "flight (no foot welded" in notes and "not a proof" in notes
    for phrase in ("step-average", "2x loose", "symmetric", "vertex", "solref/solimp", "integrator RK4"):
        assert phrase in notes, phrase


def test_integrator_assumption_reads_model():
    assert "explicitly" in integrator_assumption(unwrapped("Hopper-v5").model)
    cheetah = integrator_assumption(unwrapped("HalfCheetah-v5").model)
    assert "integrator EULER" in cheetah and "M + h*D" in cheetah and "not proven" in cheetah


def _sampled_rate_max(env_id: str, n: int, seed: int) -> float:
    # Every leg joint drawn uniformly over its range; the max covers each welded foot and flight.
    u = unwrapped(env_id)
    m, d = u.model, MjData(u.model)
    rng = np.random.default_rng(seed)
    modes = [*stance_bodies(m), None]
    best = 0.0
    for _ in range(n):
        q = {int(dof): float(rng.uniform(*m.jnt_range[m.dof_jntid[dof]])) for dof in leg_dofs(m)}
        set_configuration(m, d, q)
        best = max(best, *(forward_rate(m, d, body, u.dt) for body in modes))
    return best


def test_forward_df_covers_sampled_configurations_fast():
    assert forward_bound(unwrapped("Walker2d-v5"), COARSE).max_abs_df >= _sampled_rate_max("Walker2d-v5", 60, 0)


@pytest.mark.slow
@pytest.mark.parametrize("env_id", ["Walker2d-v5", "HalfCheetah-v5"])
def test_forward_df_covers_sampled_configurations(env_id):
    assert forward_bound(unwrapped(env_id)).max_abs_df >= _sampled_rate_max(env_id, 300, 1)


def test_grid_max_not_fooled_by_single_plateau():
    # The 9- and 17-point grids both peak at the shared point q=0; the spike at 0.0625 first appears at 33 points.
    def fn(q):
        return 1.0 - q[0] ** 2 + max(0.0, 1.0 - abs(q[0] - 0.0625) / 0.03)

    r = grid_max(fn, {0: (-1.0, 1.0)}, GridSpec(cap=129))
    assert r.history[:2] == (1.0, 1.0) and r.value > 1.9 and r.points == 129


@pytest.mark.parametrize("d,expected", [(0.0, 0.0), (0.5, 0.75), (1.0, 1.0), (3.0, 1.0)])
def test_clip_square_change(d, expected):
    assert clip_square_change(d, 1.0) == pytest.approx(expected)


def test_clip_square_change_matches_brute_force():
    # Brute force over F in [-3c, 3c] and F' in [F - d, F + d], for a clip other than 1.
    clip, d = 2.0, 1.3
    f = np.linspace(-3 * clip, 3 * clip, 601)
    shifts = np.linspace(-d, d, 261)
    sq = np.clip(f, -clip, clip) ** 2
    sq_shift = np.clip(f[:, None] + shifts[None, :], -clip, clip) ** 2
    assert np.abs(sq_shift - sq[:, None]).max() == pytest.approx(clip_square_change(d, clip), rel=1e-9)


def _one_foot_contact():
    # Drop Ant from a tilt so a single foot lands first; stop at the first step with a nonzero force on it.
    m = unwrapped("Ant-v5").model
    d = MjData(m)
    d.qpos[:] = m.qpos0
    half, axis = 0.125, np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    d.qpos[2], d.qpos[3:7] = 0.9, [np.cos(half), *(np.sin(half) * axis)]
    feet = set(stance_bodies(m))
    for _ in range(500):
        mj_step(m, d)
        bodies = {int(m.geom_bodyid[g]) for c in d.contact[: d.ncon] for g in (c.geom1, c.geom2)} - {0}
        if bodies and not bodies <= feet:
            break
        if len(bodies) == 1:
            force = np.zeros(6)
            mj_contactForce(m, d, 0, force)
            if force[0] > 0:
                return m, d, bodies.pop()
    raise AssertionError("no single-foot contact reached")


def test_constraint_wrench_matches_cfrc_ext():
    m, d, foot = _one_foot_contact()
    mj_rnePostConstraint(m, d)
    total = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        local = np.zeros(6)  # [force; torque] in the contact frame, exerted by geom1 on geom2
        mj_contactForce(m, d, i, local)
        rot = c.frame.reshape(3, 3).T  # frame rows are the contact axes in world coordinates
        on_foot = 1.0 if int(m.geom_bodyid[c.geom2]) == foot else -1.0
        wrench = on_foot * np.concatenate([rot @ local[3:], rot @ local[:3]])
        total += com_based_wrench(m, d, foot, wrench, c.pos)
    assert np.linalg.norm(total) > 0
    np.testing.assert_allclose(total, d.cfrc_ext[foot], rtol=1e-6, atol=1e-6 * np.abs(total).max())


def test_foot_wrench_sensitivity_balances_the_weld():
    # The welded system must not accelerate the foot: J M^-1 (B tau + J^T lambda) = 0, checked through the
    # com-based wrench by shifting back to the foot origin.
    u = unwrapped("Ant-v5")
    m, d = u.model, MjData(u.model)
    foot = stance_bodies(m)[0]
    set_configuration(m, d, {6: 0.2, 7: 0.9})
    s = foot_wrench_sensitivity(m, d, foot)
    assert s.shape == (6, m.nu) and np.abs(s).max() > 0
    lever = d.subtree_com[m.body_rootid[foot]] - d.xpos[foot]
    back = np.vstack([s[:3] + np.cross(lever, s[3:], axis=0), s[3:]])  # torque about the foot origin
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mj_jacBody(m, d, jacp, jacr, foot)
    jac = np.vstack([jacr, jacp])
    mass = np.zeros((m.nv, m.nv))
    mj_fullM(m, d, mass)
    b = np.zeros((m.nv, m.nu))
    b[m.jnt_dofadr[m.actuator_trnid[:, 0]], np.arange(m.nu)] = 1.0
    accel = jac @ np.linalg.solve(mass, b + jac.T @ back)
    np.testing.assert_allclose(accel, 0.0, atol=1e-8 * np.abs(np.linalg.solve(mass, b)).max())


@pytest.fixture(scope="module")
def ant_contact():
    return contact_bound(unwrapped("Ant-v5"))


def test_contact_bound_ant(ant_contact):
    b = ant_contact
    assert (b.range_min, b.range_max) == (-78.0, 0.0)
    assert 0 < b.max_abs_df <= 24.0  # 4 feet × 6 entries × at most clip² = 1
    assert b.df_labels == ("assumption", "grid max")
    assert b.range_labels == ("closed form",) and b.range_kind == "dynamics"


def test_contact_notes_state_saturation_and_assumptions(ant_contact):
    notes = ant_contact.notes
    assert "sit at qpos0 during the grid" not in notes
    assert "every entry of every foot saturates" in notes
    assert "non-foot cfrc_ext entries" in notes and "solref/solimp" in notes


def test_contact_bound_reads_model():
    coarse = GridSpec(start=3, cap=65, rel_tol=0.5)
    assert contact_bound(unwrapped("Ant-v5", contact_force_range=(-2.0, 2.0)), coarse).range_min == -312.0
