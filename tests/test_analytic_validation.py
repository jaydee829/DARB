"""Slow rollout checks of the analytic bounds: they validate the derivation and never set a value."""

import numpy as np
import pytest
from mujoco import mj_step  # ty: ignore[missing-module-member]

from darb.analytic.bounds import JointSpeedLimit, joint_speed_limits
from darb.analytic.model import actuated_dofs, unwrapped

TASKS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
HOLDS = (1, 3, 5, 10)
EPISODES = 20
MAX_STEPS = 1000


def bang_bang_peaks(env_id: str, seed: int = 0) -> np.ndarray:
    """Largest |qvel| of each actuated dof at any physics substep of seeded bang-bang rollouts.

    Actions are random corners of the ctrl box, each held ``hold`` env steps; an episode stops at termination or
    after ``MAX_STEPS`` env steps (the registered time limit).
    """
    u = unwrapped(env_id)
    m, d = u.model, u.data
    dofs = actuated_dofs(m)
    lo, hi = m.actuator_ctrlrange.T
    rng = np.random.default_rng(seed)
    peak = np.zeros(len(dofs))
    terminates = getattr(u, "_terminate_when_unhealthy", False)
    for hold in HOLDS:
        for _ in range(EPISODES):
            u.reset(seed=int(rng.integers(2**31)))
            for step in range(MAX_STEPS):
                if step % hold == 0:
                    d.ctrl[:] = np.where(rng.random(m.nu) < 0.5, lo, hi)
                for _ in range(u.frame_skip):
                    mj_step(m, d)
                    peak = np.maximum(peak, np.abs(d.qvel[dofs]))
                if terminates and not u.is_healthy:
                    break
    return peak


@pytest.fixture(scope="module", params=TASKS)
def task(request) -> tuple[str, dict[int, JointSpeedLimit]]:
    return request.param, joint_speed_limits(unwrapped(request.param))


@pytest.mark.slow
def test_joint_speed_within_ceiling(task, request):
    env_id, limits = task
    if env_id == "Ant-v5":
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    "known Ant violations of the rigid-stop reach: the reset transient (init_qpos ankles at 0 deg "
                    "start ~30 deg outside their +-[30, 70] deg ranges, ~21 rad/s expulsion that no action causes) "
                    "and the steady-state soft-stop excess (ankles <= 15.18 rad/s against 14.58, hips ~18.2 against "
                    "17.90)"
                ),
            )
        )
    dofs = actuated_dofs(unwrapped(env_id).model)
    peaks = bang_bang_peaks(env_id)
    ceilings = np.array([limits[int(dof)].ceiling for dof in dofs])
    over = {int(dof): (round(float(p), 3), round(float(c), 3)) for dof, p, c in zip(dofs, peaks, ceilings) if p > c}
    assert not over, f"{env_id}: dof -> (rollout peak, ceiling) over the ceiling: {over}"
