"""Welded-stance kinematics and constraint-projected dynamics.

A stance foot is modelled as welded to the ground: it neither slips nor rotates (ADR-013). This module gives the
pieces the forward-velocity and contact bounds are built on:

- the weld Jacobian of a stance body (the rows of its body Jacobian that the weld holds at zero velocity);
- the map ``G`` from stance-chain joint speeds to the forward point's linear velocity with the foot welded;
- the constraint-projected inverse mass ``A``, which turns joint torques into accelerations that respect the weld.

Jacobian row convention: the 6×nv body Jacobian is stacked ``[rot; lin]``, i.e. ``jac[0:3] = jacr`` (world-frame
angular velocity) and ``jac[3:6] = jacp`` (world-frame linear velocity of the body frame origin), both from
``mujoco.mj_jacBody``. ``weld_rows`` indexes into this stacking.

Root conventions: body 1 must be the torso and carry the root joints, either a planar ``slide x, slide z, hinge y``
triple (Hopper, Walker2d, HalfCheetah) or a single free joint (Ant). In both cases the root-linear qvel entries are
the world-frame linear velocity of the torso frame origin, which is the forward point: the planar slides act along
world axes and the hinge sits at the torso origin, and MuJoCo's free-joint ``qvel[0:3]`` is the body origin's linear
velocity in the world frame (angular ``qvel[3:6]`` is in the body frame).

All functions taking ``data`` assume its kinematics and mass matrix are current for ``data.qpos``, i.e.
``mujoco.mj_forward`` has run since ``qpos`` last changed. ``set_configuration`` guarantees this.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from mujoco import MjData, MjModel, mj_forward, mj_fullM, mj_jacBody, mjtJoint  # ty: ignore[missing-module-member]

from darb.analytic.model import actuated_dofs

_TORSO = 1
_COND_LIMIT = 1e10
_FREE = int(mjtJoint.mjJNT_FREE)
_SLIDE = int(mjtJoint.mjJNT_SLIDE)
_HINGE = int(mjtJoint.mjJNT_HINGE)
# In the [rot; lin] stacking: rot y, lin x, lin z.
_PLANAR_ROWS = np.array([1, 3, 5])
_FREE_ROWS = np.arange(6)
_X_AXIS = np.array([1.0, 0.0, 0.0])
_Y_AXIS = np.array([0.0, 1.0, 0.0])
_Z_AXIS = np.array([0.0, 0.0, 1.0])
_ORIGIN = np.zeros(3)


def _root_joints(model: MjModel) -> np.ndarray:
    if model.nbody < 2 or model.body(_TORSO).name != "torso" or model.body_parentid[_TORSO] != 0:
        raise ValueError(
            "body 1 is not a torso attached to the world; the stance-chain model does not fit this env "
            "(stop and report to the controller)"
        )
    return np.flatnonzero(model.jnt_bodyid == _TORSO)


def _is_planar_root(model: MjModel, joints: np.ndarray) -> bool:
    if len(joints) != 3:
        return False
    types = [int(model.jnt_type[j]) for j in joints]
    axes = [model.jnt_axis[j] for j in joints]
    return (
        types == [_SLIDE, _SLIDE, _HINGE]
        and _close(axes[0], _X_AXIS)
        and _close(axes[1], _Z_AXIS)
        and _close(np.abs(axes[2]), _Y_AXIS)
        and _close(model.jnt_pos[joints[2]], _ORIGIN)
    )


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    # np.allclose's tolerances without its overhead: this check runs on every grid point, and allclose's ~20 µs
    # per call was most of the evaluation cost.
    return bool((np.abs(a - b) <= 1e-8 + 1e-5 * np.abs(b)).all())


def _is_free_root(model: MjModel, joints: np.ndarray) -> bool:
    return len(joints) == 1 and int(model.jnt_type[joints[0]]) == _FREE


def stance_bodies(model: MjModel) -> list[int]:
    """Returns the candidate stance bodies: leaf bodies (no children), excluding the world.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Body ids in increasing order, e.g. Hopper ``[foot]``, Ant ``[4, 7, 10, 13]``.
    """
    parents = {int(p) for p in model.body_parentid[1:]}
    return [b for b in range(1, model.nbody) if b not in parents]


def root_dofs(model: MjModel) -> np.ndarray:
    """Returns the dofs of the root joints, i.e. the joints attached to body 1 (the torso).

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Sorted dof indices: ``[rootx, rootz, rooty]`` on planar models, the free joint's 6 dofs on Ant.

    Raises:
        ValueError: If body 1 is not a torso attached to the world.
    """
    _root_joints(model)
    return np.flatnonzero(model.dof_bodyid == _TORSO)


def root_linear_dofs(model: MjModel) -> np.ndarray:
    """Returns the root qvel indices that hold the forward point's (torso origin's) world linear velocity.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        The two slide dofs ``[rootx, rootz]`` on planar models (velocity in the x-z plane), or the free joint's
        first 3 dofs (3-D velocity) on free-root models.

    Raises:
        ValueError: If the root is neither the planar triple nor a free joint.
    """
    joints = _root_joints(model)
    if _is_planar_root(model, joints):
        return np.array([model.jnt_dofadr[joints[0]], model.jnt_dofadr[joints[1]]])
    if _is_free_root(model, joints):
        return model.jnt_dofadr[joints[0]] + np.arange(3)
    raise ValueError("root is neither planar (slide x, slide z, hinge y) nor free (stop and report)")


def chain_dofs(model: MjModel, body: int) -> np.ndarray:
    """Returns the dofs of the non-root joints on the kinematic path from ``body`` up to the torso.

    Args:
        model: Compiled MuJoCo model.
        body: Stance body id.

    Returns:
        Sorted dof indices of the chain's hinge joints, e.g. Hopper foot ``[3, 4, 5]``.

    Raises:
        ValueError: If ``body`` is not below the torso, or a chain joint is not a hinge.
    """
    _root_joints(model)
    dofs: list[int] = []
    b = body
    while b != _TORSO:
        if b == 0:
            raise ValueError(f"body {body} is not below the torso (stop and report)")
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            if int(model.jnt_type[j]) != _HINGE:
                raise ValueError(f"stance chain of body {body} has non-hinge joint {j} (stop and report)")
            dofs.append(int(model.jnt_dofadr[j]))
        b = int(model.body_parentid[b])
    return np.array(sorted(dofs), dtype=int)


def weld_rows(model: MjModel) -> np.ndarray:
    """Returns the rows of the ``[rot; lin]`` body Jacobian that a weld constrains.

    Planar models only move in the x-z plane and rotate about y, so the weld holds ``rot y, lin x, lin z`` (rows
    1, 3, 5); the other three rows are identically zero and would make the weld Jacobian rank deficient. Free-root
    models hold all 6 rows.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Row indices into the stacked 6×nv Jacobian.

    Raises:
        ValueError: If the root is neither the planar triple nor a free joint.
    """
    joints = _root_joints(model)
    if _is_planar_root(model, joints):
        return _PLANAR_ROWS.copy()
    if _is_free_root(model, joints):
        return _FREE_ROWS.copy()
    raise ValueError("root is neither planar (slide x, slide z, hinge y) nor free (stop and report)")


def leg_dofs(model: MjModel) -> np.ndarray:
    """Returns every non-root dof: the joints of all legs, below the torso.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Sorted dof indices, e.g. Walker2d ``[3, ..., 8]``.

    Raises:
        ValueError: If body 1 is not a torso attached to the world, or a non-root joint is not a hinge.
    """
    root = set(root_dofs(model).tolist())
    dofs = [d for d in range(model.nv) if d not in root]
    for d in dofs:
        if int(model.jnt_type[model.dof_jntid[d]]) != _HINGE:
            raise ValueError(f"non-root dof {d} is not on a hinge joint (stop and report)")
    return np.array(dofs, dtype=int)


def non_chain_dofs(model: MjModel, body: int) -> np.ndarray:
    """Returns the leg dofs off ``body``'s stance chain: the other legs' joints.

    Args:
        model: Compiled MuJoCo model.
        body: Stance body id.

    Returns:
        Sorted dof indices; empty for a single-legged model such as Hopper.
    """
    return np.setdiff1d(leg_dofs(model), chain_dofs(model, body))


def inverse_mass(model: MjModel, data: MjData) -> np.ndarray:
    """Returns ``M⁻¹`` for MuJoCo's mass matrix ``M`` (joint armature included) at the current configuration.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current mass matrix (``mj_forward`` run).

    Returns:
        Symmetric array of shape ``(nv, nv)``.
    """
    mass = np.zeros((model.nv, model.nv))
    mj_fullM(model, data, mass)
    return np.linalg.inv(mass)


class WeldedStance:
    """One welded stance body, with its row and dof indices resolved once.

    The bounds evaluate these maps at tens of thousands of configurations, so the model checks and index lookups
    run here once instead of at every point. The module-level functions of the same names wrap this class.

    Attributes:
        body: Stance body id.
        rows: Weld rows of the ``[rot; lin]`` body Jacobian (``weld_rows``).
        root: Root dofs (``root_dofs``).
        chain: Stance-chain dofs (``chain_dofs``).
    """

    def __init__(self, model: MjModel, body: int) -> None:
        self._model = model
        self.body = body
        self.rows = weld_rows(model)
        self.root = root_dofs(model)
        self.chain = chain_dofs(model, body)
        self._lin = np.isin(self.root, root_linear_dofs(model))

    def jacobian(self, data: MjData) -> np.ndarray:
        """Weld Jacobian ``J``; see ``weld_jacobian``."""
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        mj_jacBody(self._model, data, jacp, jacr, self.body)
        return np.vstack([jacr, jacp])[self.rows]

    def root_map(self, data: MjData) -> np.ndarray:
        """Root dof speeds per chain joint speed; see ``welded_root_map``."""
        jac = self.jacobian(data)
        j_root = jac[:, self.root]
        cond = np.linalg.cond(j_root)
        if not cond < _COND_LIMIT:
            raise ValueError(f"root weld Jacobian of body {self.body} is singular (cond {cond:.3g})")
        return -np.linalg.solve(j_root, jac[:, self.chain])

    def velocity_map(self, data: MjData) -> np.ndarray:
        """``G``; see ``root_velocity_map``."""
        return self.root_map(data)[self._lin]

    def projected_inverse_mass(self, data: MjData, m_inv: np.ndarray | None = None) -> np.ndarray:
        """``A``; see ``projected_inverse_mass``. Pass ``m_inv`` if ``inverse_mass`` is already computed."""
        if m_inv is None:
            m_inv = inverse_mass(self._model, data)
        jac = self.jacobian(data)
        jm = jac @ m_inv
        return m_inv - jm.T @ np.linalg.solve(jm @ jac.T, jm)


def weld_jacobian(model: MjModel, data: MjData, body: int) -> np.ndarray:
    """Returns the weld Jacobian ``J`` of a stance body: ``J @ qvel`` is the velocity the weld holds at zero.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics (``mj_forward`` run).
        body: Stance body id.

    Returns:
        Array of shape ``(len(weld_rows(model)), nv)``, rows taken from ``[jacr; jacp]`` at the body frame origin.
    """
    return WeldedStance(model, body).jacobian(data)


def welded_root_map(model: MjModel, data: MjData, body: int) -> np.ndarray:
    """Returns the root dof speeds implied by chain joint speeds when ``body`` is welded.

    The weld requires ``J_root q̇_root + J_chain q̇_chain = 0``; joints off the chain do not move the stance body.
    With ``J_root`` square and invertible this gives ``q̇_root = −J_root⁻¹ J_chain q̇_chain``.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics.
        body: Stance body id.

    Returns:
        Array of shape ``(len(root_dofs), len(chain_dofs))``, rows in ``root_dofs`` order, columns in
        ``chain_dofs`` order.

    Raises:
        ValueError: If ``J_root`` is singular (condition number above 1e10).
    """
    return WeldedStance(model, body).root_map(data)


def root_velocity_map(model: MjModel, data: MjData, body: int) -> np.ndarray:
    """Returns ``G``, mapping chain joint speeds to the forward point's linear velocity with ``body`` welded.

    ``G`` is the ``root_linear_dofs`` rows of ``welded_root_map``: ``G = −(J_root⁻¹ J_chain)[root-linear rows]``.
    The joints off the chain do not move the welded foot relative to the torso, so ``G`` depends on the chain
    joints alone.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics.
        body: Stance body id.

    Returns:
        Array of shape ``(n_lin, len(chain_dofs))`` with ``n_lin`` 2 (planar) or 3 (free root).

    Raises:
        ValueError: If ``J_root`` is singular.
    """
    return WeldedStance(model, body).velocity_map(data)


def projected_inverse_mass(model: MjModel, data: MjData, body: int) -> np.ndarray:
    """Returns the constraint-projected inverse mass ``A = M⁻¹ − M⁻¹Jᵀ(J M⁻¹ Jᵀ)⁻¹ J M⁻¹``.

    ``J`` is the weld Jacobian of ``body``. For a generalized force ``τ``, ``A τ`` is the acceleration under the
    weld (Gauss's principle): it satisfies ``J A τ = 0`` and is what ``M⁻¹ τ`` becomes once the weld's constraint
    force is added. The weld's velocity-product (``J̇ q̇``) term is dropped as higher order: the action changes
    ``q̇`` by zero at the start of the step, so its effect on that term is second order in ``Δt``.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics and mass matrix (``mj_forward`` run).
        body: Stance body id.

    Returns:
        Symmetric array of shape ``(nv, nv)``.
    """
    return WeldedStance(model, body).projected_inverse_mass(data)


def actuation_matrix(model: MjModel) -> np.ndarray:
    """Returns ``B`` (nv×nu) with ``B[dof_i, i] = 1``, so the generalized force is ``B @ (torque per actuator)``.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        0/1 array of shape ``(nv, nu)``.
    """
    b = np.zeros((model.nv, model.nu))
    b[actuated_dofs(model), np.arange(model.nu)] = 1.0
    return b


def set_configuration(model: MjModel, data: MjData, values: Mapping[int, float]) -> None:
    """Sets ``data.qpos`` to ``model.qpos0`` with the given dofs overridden, then runs ``mj_forward``.

    Args:
        model: Compiled MuJoCo model.
        data: Data to overwrite.
        values: Map from dof index to joint position; each dof must belong to a hinge or slide joint, whose single
            qpos entry is at ``jnt_qposadr``.

    Raises:
        ValueError: If a dof belongs to a free or ball joint, whose qpos is not one entry per dof.
    """
    qpos = model.qpos0.copy()
    for dof, value in values.items():
        joint = int(model.dof_jntid[dof])
        if int(model.jnt_type[joint]) not in (_HINGE, _SLIDE):
            raise ValueError(f"dof {dof} is not on a hinge or slide joint")
        qpos[model.jnt_qposadr[joint]] = value
    data.qpos[:] = qpos
    mj_forward(model, data)
