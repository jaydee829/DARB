import pytest

from darb.analytic.bounds import contact_range, ctrl_bound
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
