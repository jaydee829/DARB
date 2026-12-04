"""Slow rollout checks of the analytic bounds: they validate the derivation and never set a value."""

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from mujoco import mj_step  # ty: ignore[missing-module-member]

from darb.analytic.bounds import TermBound, forward_bound, joint_speed_limits, pitch_window
from darb.analytic.model import actuated_dofs, unwrapped

TASKS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
HOLDS = (1, 3, 5, 10)
EPISODES = 20
MAX_STEPS = 1000


@dataclass(frozen=True)
class Peaks:
    """Largest magnitudes seen over the seeded bang-bang rollouts of one task.

    Attributes:
        joint: Largest |qvel| of each actuated dof at any physics substep.
        pitch: Largest |torso pitch rate| at any substep with the pitch inside ``healthy_angle_range`` while the
            episode runs; None if the task has no pitch window.
        x_velocity: Largest |x_velocity| over env steps, computed as the env's ``step`` does (terminating steps
            included).
    """

    joint: np.ndarray
    pitch: float | None
    x_velocity: float


def _x_position(u) -> float:
    # The same quantity each v5 env differences in ``step``: Ant reads its main body's xpos, the planar tasks qpos[0].
    main = getattr(u, "_main_body", None)
    return float(u.data.body(main).xpos[0]) if main is not None else float(u.data.qpos[0])


@cache
def bang_bang_peaks(env_id: str, seed: int = 0) -> Peaks:
    """Peaks of seeded bang-bang rollouts, run once per task and shared by every check.

    Actions are random corners of the ctrl box, each held ``hold`` env steps; an episode stops at termination or
    after ``MAX_STEPS`` env steps (the registered time limit).
    """
    u = unwrapped(env_id)
    m, d = u.model, u.data
    dofs = actuated_dofs(m)
    lo, hi = m.actuator_ctrlrange.T
    rng = np.random.default_rng(seed)
    joint = np.zeros(len(dofs))
    pitch: float | None = None
    x_velocity = 0.0
    terminates = getattr(u, "_terminate_when_unhealthy", False)
    angle_range = getattr(u, "_healthy_angle_range", None) if terminates else None
    if angle_range is not None:
        pitch = 0.0
        # Planar roots order their dofs slide x, slide z, hinge y; the window and is_healthy read qpos[2].
        a_lo, a_hi = angle_range
    for hold in HOLDS:
        for _ in range(EPISODES):
            u.reset(seed=int(rng.integers(2**31)))
            for step in range(MAX_STEPS):
                if step % hold == 0:
                    d.ctrl[:] = np.where(rng.random(m.nu) < 0.5, lo, hi)
                before = _x_position(u)
                for _ in range(u.frame_skip):
                    mj_step(m, d)
                    joint = np.maximum(joint, np.abs(d.qvel[dofs]))
                    if pitch is not None and a_lo < d.qpos[2] < a_hi:
                        pitch = max(pitch, abs(float(d.qvel[2])))
                x_velocity = max(x_velocity, abs(_x_position(u) - before) / u.dt)
                if terminates and not u.is_healthy:
                    break
    return Peaks(joint=joint, pitch=pitch, x_velocity=x_velocity)


@cache
def _limits(env_id: str):
    return joint_speed_limits(unwrapped(env_id))


@cache
def _window(env_id: str):
    return pitch_window(unwrapped(env_id))


@pytest.fixture(scope="module", params=TASKS)
def env_id(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def forward(env_id) -> TermBound:
    return forward_bound(unwrapped(env_id))


@pytest.mark.slow
def test_joint_speed_within_ceiling(env_id, request):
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
    limits = _limits(env_id)
    dofs = actuated_dofs(unwrapped(env_id).model)
    peaks = bang_bang_peaks(env_id).joint
    ceilings = np.array([limits[int(dof)].ceiling for dof in dofs])
    over = {int(dof): (round(float(p), 3), round(float(c), 3)) for dof, p, c in zip(dofs, peaks, ceilings) if p > c}
    assert not over, f"{env_id}: dof -> (rollout peak, ceiling) over the ceiling: {over}"


@pytest.mark.slow
def test_pitch_rate_within_window_cap(env_id):
    window = _window(env_id)
    peak = bang_bang_peaks(env_id).pitch
    if window is None:
        assert peak is None
        pytest.skip(f"{env_id} has no healthy pitch window")
    assert window.dof == 2 and peak is not None
    assert peak <= window.w_max, f"{env_id}: pitch rate peak {peak:.4g} over w_max {window.w_max:.4g}"


@pytest.mark.slow
def test_forward_velocity_within_range(env_id, forward):
    peak = bang_bang_peaks(env_id).x_velocity
    assert peak <= forward.range_max, f"{env_id}: |x_velocity| peak {peak:.4g} over range_max {forward.range_max:.4g}"
