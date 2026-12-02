import pytest

from darb.analytic.model import UnboundedBoundError, joint_speed_ceilings, unwrapped


def test_joint_speed_ceilings_hopper():
    u = unwrapped("Hopper-v5")
    assert joint_speed_ceilings(u.model) == pytest.approx({3: 200.0, 4: 200.0, 5: 200.0})


def test_joint_speed_ceilings_halfcheetah():
    u = unwrapped("HalfCheetah-v5")
    c = joint_speed_ceilings(u.model)
    assert c[3] == pytest.approx(120 / 6) and c[8] == pytest.approx(30 / 1.5)


def test_joint_speed_ceilings_reads_model():
    u = unwrapped("Hopper-v5")
    u.model.dof_damping[3] = 2.0
    assert joint_speed_ceilings(u.model)[3] == pytest.approx(100.0)


def test_zero_damping_raises():
    u = unwrapped("Hopper-v5")
    u.model.dof_damping[4] = 0.0
    with pytest.raises(UnboundedBoundError):
        joint_speed_ceilings(u.model)
