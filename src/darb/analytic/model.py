"""Constants read from the compiled MuJoCo model (never copied from the XML)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from mujoco import MjModel, mjtJoint, mjtTrn  # ty: ignore[missing-module-member]  # native stubs lack these

_DOF_JOINTS = (int(mjtJoint.mjJNT_HINGE), int(mjtJoint.mjJNT_SLIDE))


class UnboundedBoundError(ValueError):
    """Raised when a model quantity needed for a finite bound is zero or missing."""


def unwrapped(env_id: str, **kwargs: Any) -> Any:
    """Makes a Gymnasium env and returns the underlying MujocoEnv.

    Args:
        env_id: Gymnasium id, e.g. ``"Hopper-v5"``.
        **kwargs: Constructor kwargs forwarded to ``gymnasium.make``.

    Returns:
        ``env.unwrapped``.
    """
    return gym.make(env_id, **kwargs).unwrapped


def actuated_dofs(model: MjModel) -> np.ndarray:
    """Returns the dof index driven by each actuator.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Integer array of length ``nu``.

    Raises:
        ValueError: If an actuator is not a joint transmission on a hinge or slide joint. Ball and free joints
            have several dofs per joint, so one actuator would not map to a single dof.
    """
    dofs = np.empty(model.nu, dtype=int)
    for i in range(model.nu):
        trntype = model.actuator_trntype[i]
        joint = model.actuator_trnid[i, 0]
        if int(trntype) != int(mjtTrn.mjTRN_JOINT) or int(model.jnt_type[joint]) not in _DOF_JOINTS:
            raise ValueError(f"actuator {i} is not a joint transmission on a hinge or slide joint")
        dofs[i] = model.jnt_dofadr[joint]
    return dofs


def torque_limits(model: MjModel) -> np.ndarray:
    """Returns the largest joint torque each actuator can apply: ``gear[0] * max|ctrlrange|``."""
    return model.actuator_gear[:, 0] * np.abs(model.actuator_ctrlrange).max(axis=1)


@dataclass(frozen=True)
class TerminalTorque:
    """Bounds on the torques about one actuated joint's axis that hold its terminal speed against damping.

    Attributes:
        actuator: ``gear·max|ctrlrange|``, the largest actuator torque (N·m).
        spring: ``stiffness·max(|lo − qpos_spring|, |hi − qpos_spring|)``, the largest joint-spring torque over the
            range (N·m); 0 for an unsprung joint.
        gravity: ``|g|·Σ_b mass_b·ρ_b`` over the bodies of the joint's subtree, ``ρ_b`` a path length from the
            joint anchor to ``b``'s COM (N·m); it bounds the gravity torque in every configuration and root
            orientation.
    """

    actuator: float
    spring: float
    gravity: float


def _subtree_levers(model: MjModel, joint: int) -> dict[int, float]:
    """Path length from the joint anchor to each subtree body's COM, by the triangle inequality along the tree."""
    body = int(model.jnt_bodyid[joint])
    anchor = model.jnt_pos[joint]
    # Distance from the anchor to each body's origin; the rigid offset inside the joint's own body is exact.
    origin = {body: 0.0}
    levers = {body: float(np.linalg.norm(model.body_ipos[body] - anchor))}
    # Body ids increase down the tree, so each parent is visited before its children.
    for b in range(body + 1, model.nbody):
        parent = int(model.body_parentid[b])
        if parent not in origin:
            continue
        step = model.body_pos[b] - anchor if parent == body else model.body_pos[b]
        origin[b] = origin[parent] + float(np.linalg.norm(step))
        levers[b] = origin[b] + float(np.linalg.norm(model.body_ipos[b]))
    return levers


def terminal_torques(model: MjModel) -> dict[int, TerminalTorque]:
    """Returns the actuator, spring and gravity torque bounds of each actuated dof.

    Each part bounds its torque about the joint axis over the joint's range and every configuration of the rest
    of the model, so their sum bounds the drive that damping must balance at the terminal speed. Inertial coupling
    and constraint forces (contact, weld, joint limits) are not bounded here.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Map from dof index to its ``TerminalTorque``, in ``actuated_dofs`` order.

    Raises:
        UnboundedBoundError: If an actuated joint has a spring (stiffness > 0) but no range, so its spring torque
            is unbounded.
    """
    g = float(np.linalg.norm(model.opt.gravity))
    parts: dict[int, TerminalTorque] = {}
    for dof, torque in zip(actuated_dofs(model), torque_limits(model), strict=True):
        joint = int(model.dof_jntid[dof])
        stiffness = float(model.jnt_stiffness[joint])
        spring = 0.0
        if stiffness > 0.0:
            if not model.jnt_limited[joint]:
                raise UnboundedBoundError(f"actuated dof {int(dof)} has a spring but no range; spring is unbounded")
            ref = float(model.qpos_spring[model.jnt_qposadr[joint]])
            lo, hi = model.jnt_range[joint]
            spring = stiffness * max(abs(lo - ref), abs(hi - ref))
        gravity = g * sum(float(model.body_mass[b]) * r for b, r in _subtree_levers(model, joint).items())
        parts[int(dof)] = TerminalTorque(actuator=float(torque), spring=float(spring), gravity=gravity)
    return parts


def joint_speed_ceilings(model: MjModel) -> dict[int, float]:
    """Returns the terminal joint speed of each actuated dof: ``(actuator + spring + gravity) / damping``.

    The torque parts are ``terminal_torques``; inertial coupling and constraint forces (contact, weld, joint
    limits) are left out, a stated assumption that the rollout validation checks.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Map from dof index to speed ceiling.

    Raises:
        UnboundedBoundError: If an actuated dof has zero damping, so no finite ceiling exists, or a sprung joint
            has no range.
    """
    ceilings: dict[int, float] = {}
    for dof, part in terminal_torques(model).items():
        damping = float(model.dof_damping[dof])
        if damping <= 0.0:
            raise UnboundedBoundError(f"actuated dof {dof} has damping {damping}; speed ceiling is unbounded")
        ceilings[dof] = (part.actuator + part.spring + part.gravity) / damping
    return ceilings
