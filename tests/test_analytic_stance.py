import numpy as np
import pytest
from mujoco import MjData, MjModel, mj_forward, mj_integratePos, mj_kinematics  # ty: ignore[missing-module-member]

from darb.analytic.model import unwrapped
from darb.analytic.stance import (
    actuation_matrix,
    chain_dofs,
    leg_dofs,
    non_chain_dofs,
    projected_inverse_mass,
    root_dofs,
    root_linear_dofs,
    root_velocity_map,
    set_configuration,
    stance_bodies,
    weld_jacobian,
    weld_rows,
    welded_root_map,
)

ENVS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
PLANAR = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5"]


def _model_data(env_id: str) -> tuple[MjModel, MjData]:
    m = unwrapped(env_id).model
    d = MjData(m)
    set_configuration(m, d, {})
    return m, d


def _random_chain_config(m, body: int, rng: np.random.Generator) -> dict[int, float]:
    config = {}
    for dof in chain_dofs(m, body):
        lo, hi = m.jnt_range[m.dof_jntid[dof]]
        config[int(dof)] = float(rng.uniform(lo, hi))
    return config


def test_stance_bodies():
    m = unwrapped("Walker2d-v5").model
    assert [m.body(b).name for b in stance_bodies(m)] == ["foot", "foot_left"]
    m = unwrapped("HalfCheetah-v5").model
    assert [m.body(b).name for b in stance_bodies(m)] == ["bfoot", "ffoot"]
    assert stance_bodies(unwrapped("Ant-v5").model) == [4, 7, 10, 13]


def test_root_and_chain_dofs():
    m = unwrapped("Walker2d-v5").model
    assert list(root_dofs(m)) == [0, 1, 2]
    assert list(root_linear_dofs(m)) == [0, 1]
    assert list(chain_dofs(m, m.body("foot_left").id)) == [6, 7, 8]
    m = unwrapped("Ant-v5").model
    assert list(root_dofs(m)) == [0, 1, 2, 3, 4, 5]
    assert list(root_linear_dofs(m)) == [0, 1, 2]
    assert list(chain_dofs(m, 10)) == [10, 11]


def test_leg_and_non_chain_dofs():
    m = unwrapped("Walker2d-v5").model
    assert list(leg_dofs(m)) == [3, 4, 5, 6, 7, 8]
    assert list(non_chain_dofs(m, m.body("foot").id)) == [6, 7, 8]
    assert list(non_chain_dofs(unwrapped("Hopper-v5").model, stance_bodies(unwrapped("Hopper-v5").model)[0])) == []
    assert list(non_chain_dofs(unwrapped("Ant-v5").model, 4)) == [8, 9, 10, 11, 12, 13]


@pytest.mark.parametrize("env_id", ["Walker2d-v5", "HalfCheetah-v5", "Ant-v5"])
def test_root_velocity_map_ignores_non_chain_joints(env_id):
    # The speed grid covers the chain joints alone; that is valid only if the other legs cannot change G.
    m, d = _model_data(env_id)
    rng = np.random.default_rng(0)
    for body in stance_bodies(m):
        chain = _random_chain_config(m, body, rng)
        set_configuration(m, d, chain)
        g0 = root_velocity_map(m, d, body)
        other = {int(dof): float(rng.uniform(*m.jnt_range[m.dof_jntid[dof]])) for dof in non_chain_dofs(m, body)}
        set_configuration(m, d, {**chain, **other})
        np.testing.assert_allclose(root_velocity_map(m, d, body), g0, atol=1e-12)


def test_weld_rows():
    assert list(weld_rows(unwrapped("Hopper-v5").model)) == [1, 3, 5]
    assert list(weld_rows(unwrapped("Ant-v5").model)) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("env_id", PLANAR)
def test_weld_jacobian_planar_square(env_id):
    m, d = _model_data(env_id)
    for foot in stance_bodies(m):
        jac = weld_jacobian(m, d, foot)
        assert jac.shape == (3, m.nv)
        assert np.linalg.cond(jac[:, root_dofs(m)]) < 1e6


def test_weld_jacobian_ant_square():
    m, d = _model_data("Ant-v5")
    for foot in stance_bodies(m):
        jac = weld_jacobian(m, d, foot)
        assert jac.shape == (6, m.nv)
        assert np.linalg.cond(jac[:, root_dofs(m)]) < 1e6


def test_root_velocity_map_hand_check_hopper():
    # Welded foot, only foot_joint turning at unit rate: the rest of the body rotates rigidly about the foot joint
    # axis, so the torso origin moves at speed r.
    m, d = _model_data("Hopper-v5")
    foot = m.body("foot").id
    foot_joint = m.joint("foot_joint").id
    g = root_velocity_map(m, d, foot)
    col = list(chain_dofs(m, foot)).index(m.jnt_dofadr[foot_joint])
    r = np.linalg.norm(d.xpos[m.body("torso").id][[0, 2]] - d.xanchor[foot_joint][[0, 2]])
    assert r > 0.5
    assert np.linalg.norm(g[:, col]) == pytest.approx(r, rel=1e-6)


@pytest.mark.parametrize("env_id", ENVS)
def test_root_velocity_map_satisfies_weld(env_id):
    rng = np.random.default_rng(0)
    m, d = _model_data(env_id)
    for foot in stance_bodies(m):
        set_configuration(m, d, _random_chain_config(m, foot, rng))
        chain = chain_dofs(m, foot)
        qdot = rng.normal(size=len(chain))
        qvel = np.zeros(m.nv)
        qvel[chain] = qdot
        qvel[root_dofs(m)] = welded_root_map(m, d, foot) @ qdot
        assert np.allclose(weld_jacobian(m, d, foot) @ qvel, 0.0, atol=1e-9)
        lin = np.isin(root_dofs(m), root_linear_dofs(m))
        assert np.allclose(root_velocity_map(m, d, foot), welded_root_map(m, d, foot)[lin])


def test_root_linear_dofs_are_torso_origin_velocity():
    # The forward point is the torso frame origin. Finite-differencing its world position along a random qvel must
    # reproduce the root-linear qvel entries, for the planar slides and the free joint alike.
    rng = np.random.default_rng(1)
    h = 1e-7
    for env_id in ENVS:
        m, d = _model_data(env_id)
        qvel = rng.normal(size=m.nv)
        before = d.xpos[1].copy()
        mj_integratePos(m, d.qpos, qvel, h)
        mj_kinematics(m, d)
        lin = (d.xpos[1] - before) / h
        expected = qvel[root_linear_dofs(m)]
        observed = lin[[0, 2]] if env_id in PLANAR else lin
        assert np.allclose(observed, expected, atol=1e-5)


@pytest.mark.parametrize("env_id", ENVS)
def test_projected_dynamics_respects_weld(env_id):
    rng = np.random.default_rng(2)
    m, d = _model_data(env_id)
    for foot in stance_bodies(m):
        set_configuration(m, d, _random_chain_config(m, foot, rng))
        a = projected_inverse_mass(m, d, foot)
        assert a.shape == (m.nv, m.nv)
        assert np.allclose(weld_jacobian(m, d, foot) @ a, 0.0, atol=1e-8)
        assert np.allclose(a, a.T, atol=1e-10)


def test_actuation_matrix():
    m = unwrapped("Hopper-v5").model
    b = actuation_matrix(m)
    assert b.shape == (6, 3)
    assert np.array_equal(b[3:], np.eye(3)) and not b[:3].any()


def _speed_norms(m, d, foot: int) -> tuple[np.ndarray, np.ndarray]:
    g = root_velocity_map(m, d, foot)
    a = projected_inverse_mass(m, d, foot)
    tau = np.linspace(-1.0, 1.0, m.nu)
    dv = (a @ actuation_matrix(m) @ tau)[root_linear_dofs(m)]
    return np.linalg.norm(g, axis=0), np.linalg.norm(dv)


@pytest.mark.parametrize("env_id", ENVS)
def test_speed_norm_rotation_invariant(env_id):
    rng = np.random.default_rng(3)
    m, d = _model_data(env_id)
    for foot in stance_bodies(m):
        config = _random_chain_config(m, foot, rng)
        set_configuration(m, d, config)
        g_norms, dv_norm = _speed_norms(m, d, foot)
        if env_id in PLANAR:
            config[int(m.jnt_dofadr[m.joint("rooty").id])] = 0.3
            set_configuration(m, d, config)
        else:
            d.qpos[3:7] = [np.cos(0.15), 0.0, 0.0, np.sin(0.15)]
            mj_forward(m, d)
        g_rot, dv_rot = _speed_norms(m, d, foot)
        assert np.allclose(g_rot, g_norms, rtol=1e-9)
        assert dv_rot == pytest.approx(dv_norm, rel=1e-9)


def test_set_configuration_starts_from_qpos0():
    m, d = _model_data("Walker2d-v5")
    d.qpos[:] = 0.7
    set_configuration(m, d, {4: -0.5})
    expected = m.qpos0.copy()
    expected[4] = -0.5
    assert np.array_equal(d.qpos, expected)
    assert not np.allclose(d.xpos[m.body("leg").id], d.xpos[m.body("leg_left").id])


def test_set_configuration_rejects_free_dof():
    m, d = _model_data("Ant-v5")
    with pytest.raises(ValueError):
        set_configuration(m, d, {0: 1.0})
