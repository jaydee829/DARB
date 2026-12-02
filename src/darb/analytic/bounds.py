"""Per-term reward range and per-step change bounds, with provenance labels."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from mujoco import MjData, MjModel, mj_fullM  # ty: ignore[missing-module-member]

from darb.analytic.model import joint_speed_ceilings, torque_limits
from darb.analytic.stance import (
    actuation_matrix,
    chain_dofs,
    projected_inverse_mass,
    root_linear_dofs,
    root_velocity_map,
    set_configuration,
    stance_bodies,
    weld_jacobian,
)

Label = Literal["closed form", "assumption", "grid max", "numerical"]


@dataclass(frozen=True)
class TermBound:
    """Range and largest per-env-step change of one reward component's raw value f.

    Attributes:
        component: Component name (``forward``, ``ctrl``, ``contact``).
        range_min: Lower end of the range of f.
        range_max: Upper end of the range of f.
        max_abs_df: Largest ``|f(s', a) - f(s', 0)|`` over one env step (not per second).
        range_labels: Provenance of each range derivation step.
        df_labels: Provenance of each ``max_abs_df`` derivation step.
        range_kind: ``dynamics`` if the range follows from the model, ``task`` if it is a designer's choice.
        notes: Human-readable derivation summary.
    """

    component: str
    range_min: float
    range_max: float
    max_abs_df: float
    range_labels: tuple[Label, ...]
    df_labels: tuple[Label, ...]
    range_kind: Literal["dynamics", "task"]
    notes: str

    @property
    def span(self) -> float:
        """Width of the range of f."""
        return self.range_max - self.range_min


def ctrl_bound(u: Any) -> TermBound:
    """Bounds the control term f_ctrl = -sum(a^2) over the actuator control box.

    Args:
        u: Unwrapped MuJoCo env.

    Returns:
        The ctrl ``TermBound``.
    """
    ctrlrange = np.asarray(u.model.actuator_ctrlrange)
    span = float(np.sum(np.max(ctrlrange**2, axis=1)))
    return TermBound(
        component="ctrl",
        range_min=-span,
        range_max=0.0,
        max_abs_df=span,
        range_labels=("closed form",),
        df_labels=("closed form",),
        range_kind="dynamics",
        notes="One action can move from 0 to a box corner, so max|df| equals the span.",
    )


def contact_range(u: Any) -> tuple[float, float]:
    """Range of f_contact = -sum(clip(cfrc_ext, lo, hi)^2) (Ant-v5 contact cost).

    Row 0 of ``cfrc_ext`` is the world body: the cost sums it, but it is structurally always 0, so only the other
    rows can contribute to the magnitude. All entries at the clip is still loose physically.

    Args:
        u: Unwrapped Ant env.

    Returns:
        ``(-n_rows * 6 * peak**2, 0.0)`` over the non-world rows.
    """
    lo, hi = u._contact_force_range
    peak = max(abs(lo), abs(hi))
    return (-float(u.data.cfrc_ext[1:].size * peak**2), 0.0)


class GridNotConvergedError(ValueError):
    """Raised when a grid max reaches its point cap before the refinements agree (stop and report)."""


@dataclass(frozen=True)
class GridSpec:
    """Refinement schedule for ``grid_max``.

    Attributes:
        start: Points per joint on the first grid.
        cap: Largest allowed points per joint.
        rel_tol: Stop once two consecutive refinements each change the max by at most this fraction of the newer
            max.
    """

    start: int = 9
    cap: int = 65
    rel_tol: float = 0.01


@dataclass(frozen=True)
class GridResult:
    """Outcome of ``grid_max``.

    Attributes:
        value: Max of the function on the final grid.
        argmax: Configuration (dof to position) attaining ``value``.
        points: Points per joint on the final grid.
        history: Max at each refinement, coarsest first.
    """

    value: float
    argmax: dict[int, float]
    points: int
    history: tuple[float, ...]


def _grid_axis(lo: float, hi: float, n: int) -> list[float]:
    # i / (n - 1) is the correctly rounded value of the same rational at every level, so each grid's points
    # reappear bit-for-bit in the next one; that keeps the maxima non-decreasing and lets callers memoize.
    return [lo + (hi - lo) * (i / (n - 1)) for i in range(n)]


def grid_max(
    fn: Callable[[dict[int, float]], float], ranges: Mapping[int, tuple[float, float]], spec: GridSpec
) -> GridResult:
    """Maximizes ``fn`` over a tensor grid on ``ranges``, refining until consecutive maxima agree.

    Points per joint go ``start, 2·start − 1, …``; each grid contains the previous one, so the history is
    non-decreasing. Convergence needs two consecutive refinements that each move the max by at most ``rel_tol``
    (relative to the newer max), so at least three grids (``start → 2·start−1 → 4·start−3``). One small change
    is not enough because the max can sit on a point shared by two grids by coincidence. A grid max is a lower
    estimate of the true max; convergence only says refinement stopped moving it.

    Args:
        fn: Function of a configuration (dof to position).
        ranges: Closed interval per dof.
        spec: Refinement schedule.

    Returns:
        The converged ``GridResult``.

    Raises:
        GridNotConvergedError: If the next refinement would exceed ``spec.cap`` before two consecutive
            refinements agree.
        ValueError: If ``spec.start`` is below 2 or above ``spec.cap``.
    """
    if not 2 <= spec.start <= spec.cap:
        raise ValueError(f"GridSpec needs 2 <= start <= cap, got start={spec.start}, cap={spec.cap}")
    dofs = list(ranges)
    history: list[float] = []
    settled = 0
    n = spec.start
    while n <= spec.cap:
        axes = [_grid_axis(*ranges[d], n) for d in dofs]
        best = -np.inf
        best_q: dict[int, float] = {}
        for point in itertools.product(*axes):
            q = dict(zip(dofs, point, strict=True))
            value = fn(q)
            if value > best:
                best, best_q = value, q
        history.append(float(best))
        if len(history) > 1:
            settled = settled + 1 if abs(history[-1] - history[-2]) <= spec.rel_tol * abs(history[-1]) else 0
        if settled == 2:
            return GridResult(value=history[-1], argmax=best_q, points=n, history=tuple(history))
        n = 2 * n - 1
    raise GridNotConvergedError(
        f"grid max did not converge to rel_tol={spec.rel_tol} within cap={spec.cap} points per joint; "
        f"history {history} (stop and report to the controller)"
    )


def _joint_range(model: MjModel, dof: int) -> tuple[float, float]:
    joint = int(model.dof_jntid[dof])
    if model.jnt_limited[joint]:
        lo, hi = model.jnt_range[joint]
        return float(lo), float(hi)
    return -np.pi, np.pi


class _StancePoint:
    """Evaluates both forward-bound quantities at a configuration of one welded stance foot, memoized.

    The speed and rate grids visit the same nested points, so each configuration costs one ``mj_forward``.
    """

    def __init__(self, model: MjModel, body: int, dt: float) -> None:
        self._model = model
        self._data = MjData(model)
        self._body = body
        self._dt = dt
        self._chain = chain_dofs(model, body)
        ceilings = joint_speed_ceilings(model)
        self._qdot_max = np.array([ceilings[int(d)] for d in self._chain])
        self._lin = root_linear_dofs(model)
        self._b_tau = actuation_matrix(model) * torque_limits(model)
        # Columns are the 2^nu sign corners of the ctrl box; the norm is convex, so its box max is at a corner.
        self._vertices = np.array(list(itertools.product((-1.0, 1.0), repeat=model.nu))).T
        self._cache: dict[tuple[float, ...], tuple[float, float]] = {}

    @property
    def chain(self) -> np.ndarray:
        return self._chain

    def _eval(self, q: dict[int, float]) -> tuple[float, float]:
        key = tuple(q[int(d)] for d in self._chain)
        hit = self._cache.get(key)
        if hit is None:
            set_configuration(self._model, self._data, q)
            g = root_velocity_map(self._model, self._data, self._body)
            speed = float(np.linalg.norm(g, axis=0) @ self._qdot_max)
            a = projected_inverse_mass(self._model, self._data, self._body)
            rates = (a @ self._b_tau)[self._lin] @ self._vertices
            rate = float(np.linalg.norm(rates, axis=0).max()) * self._dt
            hit = self._cache[key] = (speed, rate)
        return hit

    def speed(self, q: dict[int, float]) -> float:
        return self._eval(q)[0]

    def rate(self, q: dict[int, float]) -> float:
        return self._eval(q)[1]


_FORWARD_ASSUMPTIONS = (
    "the stance foot is welded (no slip, no rotation), one foot at a time, max over feet",
    (
        "joint-speed ceiling gear*max|ctrlrange|/damping; springs, gravity, coupling torques and joint-limit "
        "impulses ignored"
    ),
    "non-chain joints sit at qpos0 during the grid",
    "the forward point's speed norm (x-z planar, 3-D on Ant) bounds |v_x|",
    "max|df| is the action-driven velocity change relative to zero action; impacts excluded",
    (
        "A uses the plain mass matrix M (with armature), not the integrator-effective M + h*D of implicit "
        "damping; dropping the damping term only enlarges the acceleration, so the bound is conservative"
    ),
)


def forward_bound(u: Any, spec: GridSpec = GridSpec()) -> TermBound:
    """Bounds the forward-velocity term over welded stance feet.

    ``v_max = max_feet max_grid Σ_j ‖G[:, j]‖ · q̇max_j`` gives the range ``(−v_max, v_max)``, and
    ``max_abs_df = max_feet max_grid max_vertices ‖(A · B · diag(τmax) · a)[root_linear]‖ · dt`` is the largest
    action-driven change in one env step. The grid covers each foot's chain joints over their joint ranges.

    Args:
        u: Unwrapped MuJoCo env.
        spec: Grid refinement schedule, applied to each quantity and foot separately.

    Returns:
        The forward ``TermBound``.

    Raises:
        GridNotConvergedError: If any grid reaches its cap without converging.
        UnboundedBoundError: If an actuated dof has zero damping.
    """
    model = u.model
    dt = float(u.dt)
    v_max = df_max = 0.0
    lines: list[str] = []
    for body in stance_bodies(model):
        point = _StancePoint(model, body, dt)
        ranges = {int(d): _joint_range(model, int(d)) for d in point.chain}
        speed = grid_max(point.speed, ranges, spec)
        rate = grid_max(point.rate, ranges, spec)
        v_max = max(v_max, speed.value)
        df_max = max(df_max, rate.value)
        lines.append(
            f"foot {model.body(body).name or body} (chain dofs {list(ranges)}): "
            f"v_max {speed.value:.6g} at {speed.points} pts/joint, history {speed.history}; "
            f"max|df| {rate.value:.6g} at {rate.points} pts/joint, history {rate.history}"
        )
    notes = "\n".join(
        [f"dt = {dt:g} s per env step.", *lines, "Assumptions:", *(f"- {a}" for a in _FORWARD_ASSUMPTIONS)]
    )
    return TermBound(
        component="forward",
        range_min=-v_max,
        range_max=v_max,
        max_abs_df=df_max,
        range_labels=("assumption", "grid max"),
        df_labels=("assumption", "grid max"),
        range_kind="dynamics",
        notes=notes,
    )


def clip_square_change(d: float, clip: float) -> float:
    """Largest ``|clip(F')² − clip(F)²|`` over ``|F' − F| ≤ d``, with ``clip(·)`` onto ``[−clip, clip]``.

    ``g(F) = clip(F)²`` is even, flat (``clip²``) outside the clip band and steepest at the band's edges, so the
    change is largest with F and F′ on one side of zero and F′ landing on the clip: ``clip² − (clip − e)²`` with
    ``e = min(d, clip)``. Crossing zero only helps once ``d > clip``, and the change can never exceed the range
    of ``g``, which is ``clip²``; both cases give ``2·e·clip − e²``.

    Args:
        d: Largest change in the unclipped value F (non-negative).
        clip: Half-width of the symmetric clip band (positive).

    Returns:
        ``2·e·clip − e²`` with ``e = min(d, clip)``.
    """
    e = min(d, clip)
    return 2.0 * e * clip - e * e


def com_based_wrench(model: MjModel, data: MjData, body: int, wrench: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Shifts a world-frame wrench ``[torque; force]`` acting at ``point`` into ``cfrc_ext``'s convention.

    MuJoCo's ``cfrc_ext[body]`` is a com-based spatial force: ``[torque; force]`` in world orientation, with the
    torque taken about ``subtree_com[body_rootid[body]]`` (``mj_rnePostConstraint``). The force is unchanged;
    the torque gains ``(point − c) × force``.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics (``mj_forward`` run).
        body: Body the wrench acts on; selects the reference point ``c``.
        wrench: Shape ``(6,)`` or ``(6, k)``, ``[torque; force]`` in world orientation, torque about ``point``.
        point: World position the input torque is taken about.

    Returns:
        Array of the same shape as ``wrench``, torque about ``c``.
    """
    lever = np.asarray(point) - data.subtree_com[model.body_rootid[body]]
    torque, force = wrench[:3], wrench[3:]
    return np.concatenate([torque + np.cross(lever, force, axis=0), force], axis=0)


def foot_wrench_sensitivity(model: MjModel, data: MjData, body: int) -> np.ndarray:
    """Change in ``cfrc_ext[body]`` per unit actuator torque, with ``body`` welded alone to the ground.

    The weld force is ``λ = −(J M⁻¹ Jᵀ)⁻¹ J M⁻¹ B τ``, so that ``J M⁻¹ (B τ + Jᵀ λ) = 0``. With the
    ``[rot; lin]`` weld Jacobian at the body frame origin, ``λ`` is ``[torque; force]`` on the body about its
    origin, in world orientation; ``com_based_wrench`` moves it to ``cfrc_ext``'s reference point.
    Velocity-product terms are dropped because the bound is on the action-driven change.

    Args:
        model: Compiled MuJoCo model with a free root (the full 6-row weld).
        data: Data with current kinematics and mass matrix (``mj_forward`` run).
        body: Stance body id.

    Returns:
        Array of shape ``(6, nu)``: column ``i`` is the change in ``cfrc_ext[body]`` for unit torque on actuator i.

    Raises:
        ValueError: If the model's weld does not hold all 6 rows (not a free root).
    """
    jac = weld_jacobian(model, data, body)
    if jac.shape[0] != 6:
        raise ValueError("foot_wrench_sensitivity needs the full 6-row weld of a free-root model")
    mass = np.zeros((model.nv, model.nv))
    mj_fullM(model, data, mass)
    m_inv = np.linalg.inv(mass)
    jm = jac @ m_inv
    lam = -np.linalg.solve(jm @ jac.T, jm @ actuation_matrix(model))
    return com_based_wrench(model, data, body, lam, data.xpos[body])


class _FootWrench:
    """Per-entry ``ΔF_e`` at configurations of one welded foot, memoized, with running per-entry maxima.

    The grids nest bit-exactly, so the running maxima over every evaluated point equal the maxima over the final
    grid.
    """

    def __init__(self, model: MjModel, body: int, clip: float) -> None:
        self._model = model
        self._data = MjData(model)
        self._body = body
        self._clip = clip
        self._chain = chain_dofs(model, body)
        self._tau = torque_limits(model)
        self._cache: dict[tuple[float, ...], float] = {}
        self.entry_max = np.zeros(6)

    @property
    def chain(self) -> np.ndarray:
        return self._chain

    def clipped_change(self, q: dict[int, float]) -> float:
        key = tuple(q[int(d)] for d in self._chain)
        hit = self._cache.get(key)
        if hit is None:
            set_configuration(self._model, self._data, q)
            delta = np.abs(foot_wrench_sensitivity(self._model, self._data, self._body)) @ self._tau
            self.entry_max = np.maximum(self.entry_max, delta)
            hit = self._cache[key] = sum(clip_square_change(float(x), self._clip) for x in delta)
        return hit


_CONTACT_ASSUMPTIONS = (
    (
        "each foot is welded alone (no slip, no rotation); the four feet's bounds are summed, which covers "
        "multi-foot stances conservatively"
    ),
    "contact on the torso or thighs is crash/fall contact and excluded (ADR-005)",
    "non-chain joints sit at qpos0 during the grid",
    "max|df| is the action-driven change in the weld force relative to zero action; impacts excluded",
    (
        "dF_max,e is the max over the final grid of each entry; convergence is checked on the per-foot sum "
        "sum_e clip_square_change(dF_e)"
    ),
)


def contact_bound(u: Any, spec: GridSpec = GridSpec()) -> TermBound:
    """Bounds Ant's contact term f = −Σ clip(cfrc_ext)² by its action-driven per-step change.

    For each stance foot ``ΔF_max,e = max_grid Σ_i |S[e, i]| · τmax_i`` with ``S = foot_wrench_sensitivity``,
    gridded over the foot's chain joints, and ``max_abs_df = Σ_feet Σ_e clip_square_change(ΔF_max,e, clip)``.

    Args:
        u: Unwrapped Ant env.
        spec: Grid refinement schedule, applied per foot.

    Returns:
        The contact ``TermBound``.

    Raises:
        GridNotConvergedError: If any foot's grid reaches its cap without converging.
    """
    model = u.model
    lo, hi = u._contact_force_range
    clip = max(abs(lo), abs(hi))
    range_min, range_max = contact_range(u)
    total = 0.0
    lines = [f"clip = {clip:g} (contact_force_range {lo:g}..{hi:g})."]
    if -lo != hi:
        lines.append("contact_force_range is asymmetric: clip = max(|lo|, |hi|), which is conservative.")
    for body in stance_bodies(model):
        foot = _FootWrench(model, body, clip)
        ranges = {int(d): _joint_range(model, int(d)) for d in foot.chain}
        result = grid_max(foot.clipped_change, ranges, spec)
        part = sum(clip_square_change(float(x), clip) for x in foot.entry_max)
        total += part
        lines.append(
            f"foot {model.body(body).name or body} (chain dofs {list(ranges)}): "
            f"dF_max [torque; force] = {np.array2string(foot.entry_max, precision=6)}; "
            f"sum_e clip_square_change = {part:.6g}; grid {result.points} pts/joint, history {result.history}"
        )
    notes = "\n".join([*lines, "Assumptions:", *(f"- {a}" for a in _CONTACT_ASSUMPTIONS)])
    return TermBound(
        component="contact",
        range_min=range_min,
        range_max=range_max,
        max_abs_df=total,
        range_labels=("closed form",),
        df_labels=("assumption", "grid max"),
        range_kind="dynamics",
        notes=notes,
    )
