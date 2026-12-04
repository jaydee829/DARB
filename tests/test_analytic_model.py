import numpy as np
import pytest
from mujoco import MjData, MjModel, mj_forward  # ty: ignore[missing-module-member]

from darb.analytic.model import (
    UnboundedBoundError,
    actuated_dofs,
    joint_speed_ceilings,
    terminal_torques,
    unwrapped,
)
from darb.analytic.stance import leg_dofs, root_dofs

TASKS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
SAMPLES = 2000


def test_terminal_torques_halfcheetah_spring():
    t = terminal_torques(unwrapped("HalfCheetah-v5").model)
    expected = [252.0, 141.3, 94.2, 180.0, 144.0, 30.0]
    assert [t[d].spring for d in range(3, 9)] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("env_id", ["Hopper-v5", "Ant-v5"])
def test_terminal_torques_no_spring(env_id):
    assert all(t.spring == 0.0 for t in terminal_torques(unwrapped(env_id).model).values())


def test_spring_reads_springref():
    # The reference need not sit at the range centre or at qpos0, so the far end of the range sets the bound.
    m = unwrapped("HalfCheetah-v5").model
    j = int(m.dof_jntid[3])
    lo, hi = m.jnt_range[j]
    m.qpos_spring[m.jnt_qposadr[j]] = hi
    assert terminal_torques(m)[3].spring == pytest.approx(float(m.jnt_stiffness[j]) * (hi - lo))


def test_unlimited_sprung_joint_raises():
    m = unwrapped("HalfCheetah-v5").model
    m.jnt_limited[m.dof_jntid[3]] = 0
    with pytest.raises(UnboundedBoundError):
        terminal_torques(m)


def _sampled_gravity_max(env_id: str, seed: int = 0) -> dict[int, float]:
    m = unwrapped(env_id).model
    d = MjData(m)
    rng = np.random.default_rng(seed)
    dofs = actuated_dofs(m)
    root = root_dofs(m)
    peak = np.zeros(len(dofs))
    for _ in range(SAMPLES):
        qpos = m.qpos0.copy()
        for dof in leg_dofs(m):
            j = int(m.dof_jntid[dof])
            qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
        if len(root) == 6:
            quat = rng.normal(size=4)
            qpos[3:7] = quat / np.linalg.norm(quat)
        else:
            qpos[m.jnt_qposadr[m.dof_jntid[root[2]]]] = rng.uniform(-np.pi, np.pi)
        d.qpos[:] = qpos
        d.qvel[:] = 0.0
        mj_forward(m, d)
        peak = np.maximum(peak, np.abs(d.qfrc_bias[dofs]))
    return {int(dof): float(p) for dof, p in zip(dofs, peak, strict=True)}


@pytest.mark.parametrize("env_id", TASKS)
def test_gravity_bounds_sampled_bias(env_id):
    t = terminal_torques(unwrapped(env_id).model)
    sampled = _sampled_gravity_max(env_id)
    for dof, s in sampled.items():
        assert t[dof].gravity >= s, (dof, t[dof].gravity, s)
        assert t[dof].gravity <= 3.0 * s, (dof, t[dof].gravity, s)


# The child's hinge sits 1 m from the child's origin, so the child's COM (at its origin) swings up to 2 m from
# the parent's anchor even though body_pos and ipos are both zero.
OFFSET_CHILD_ANCHOR = """
<mujoco>
  <worldbody>
    <body name="a">
      <joint name="ja" type="hinge" axis="0 1 0" damping="1"/>
      <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-6 1e-6 1e-6"/>
      <body name="c">
        <joint name="jc" type="hinge" axis="0 1 0" pos="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="ja" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


def test_gravity_chains_through_child_anchor():
    m = MjModel.from_xml_string(OFFSET_CHILD_ANCHOR)
    d = MjData(m)
    rng = np.random.default_rng(0)
    sampled = 0.0
    for _ in range(SAMPLES):
        d.qpos[:] = rng.uniform(-np.pi, np.pi, size=m.nq)
        mj_forward(m, d)
        sampled = max(sampled, abs(float(d.qfrc_bias[0])))
    gravity = terminal_torques(m)[0].gravity
    assert sampled > 1.9 * 9.81
    assert sampled <= gravity <= 3.0 * sampled


@pytest.mark.parametrize("env_id,expected", [("Hopper-v5", {3: 80.98, 4: 36.28})])
def test_gravity_values_pinned(env_id, expected):
    t = terminal_torques(unwrapped(env_id).model)
    assert {d: t[d].gravity for d in expected} == pytest.approx(expected, rel=1e-3)


def test_multi_joint_body_in_subtree_raises():
    xml = OFFSET_CHILD_ANCHOR.replace(
        '<joint name="jc" type="hinge" axis="0 1 0" pos="1 0 0"/>',
        '<joint name="jc" type="hinge" axis="0 1 0" pos="1 0 0"/><joint name="jd" type="hinge" axis="1 0 0"/>',
    )
    with pytest.raises(ValueError, match="joints"):
        terminal_torques(MjModel.from_xml_string(xml))


@pytest.mark.parametrize("env_id", TASKS)
def test_joint_speed_ceilings_sum_parts(env_id):
    m = unwrapped(env_id).model
    t = terminal_torques(m)
    expected = {d: (p.actuator + p.spring + p.gravity) / float(m.dof_damping[d]) for d, p in t.items()}
    assert joint_speed_ceilings(m) == pytest.approx(expected)


def test_terminal_actuator_part_hopper():
    t = terminal_torques(unwrapped("Hopper-v5").model)
    assert {d: p.actuator for d, p in t.items()} == pytest.approx({3: 200.0, 4: 200.0, 5: 200.0})


def test_joint_speed_ceilings_reads_model():
    u = unwrapped("Hopper-v5")
    base = joint_speed_ceilings(u.model)[3]
    u.model.dof_damping[3] = 2.0
    assert joint_speed_ceilings(u.model)[3] == pytest.approx(base / 2.0)


def test_zero_damping_raises():
    u = unwrapped("Hopper-v5")
    u.model.dof_damping[4] = 0.0
    with pytest.raises(UnboundedBoundError):
        joint_speed_ceilings(u.model)


def test_actuated_slide_joint_raises():
    # A slide's gravity bound is a force, not a torque; a hinge lever would give wrong units.
    xml = OFFSET_CHILD_ANCHOR.replace(
        '<joint name="ja" type="hinge" axis="0 1 0" damping="1"/>',
        '<joint name="ja" type="slide" axis="1 0 0" damping="1"/>',
    )
    with pytest.raises(ValueError, match="slide"):
        terminal_torques(MjModel.from_xml_string(xml))
