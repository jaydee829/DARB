"""Constants read from the compiled MuJoCo model (never copied from the XML)."""

from __future__ import annotations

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


def joint_speed_ceilings(model: MjModel) -> dict[int, float]:
    """Returns the terminal joint speed of each actuated dof: torque limit over damping.

    Springs, gravity, coupling torques and joint-limit impulses are not folded in; the ceiling is the speed at
    which damping alone balances full actuation.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Map from dof index to speed ceiling.

    Raises:
        UnboundedBoundError: If an actuated dof has zero damping, so no finite ceiling exists.
    """
    ceilings: dict[int, float] = {}
    for dof, torque in zip(actuated_dofs(model), torque_limits(model), strict=True):
        damping = float(model.dof_damping[dof])
        if damping <= 0.0:
            raise UnboundedBoundError(f"actuated dof {int(dof)} has damping {damping}; speed ceiling is unbounded")
        ceilings[int(dof)] = float(torque) / damping
    return ceilings
