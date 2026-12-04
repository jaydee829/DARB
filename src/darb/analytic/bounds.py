"""Per-term reward range and per-step change bounds, with provenance labels."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from mujoco import MjData, MjModel, mj_forward, mj_fullM, mjtDisableBit, mjtIntegrator  # ty: ignore[missing-module-member]

from darb.analytic.model import actuated_dofs, joint_speed_ceilings, terminal_torques, torque_limits
from darb.analytic.stance import (
    WeldedStance,
    actuation_matrix,
    chain_dofs,
    inverse_mass,
    leg_dofs,
    root_dofs,
    root_linear_dofs,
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
    """Raised when a grid max reaches its point cap before the refinements agree (stop and report).

    Attributes:
        history: Max at each refinement, coarsest first; empty if the raiser did not record one.
    """

    def __init__(self, message: str, history: Sequence[float] = ()) -> None:
        super().__init__(message)
        self.history = tuple(history)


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
        f"history {history} (stop and report to the controller)",
        history=history,
    )


def _joint_range(model: MjModel, dof: int) -> tuple[float, float]:
    joint = int(model.dof_jntid[dof])
    if model.jnt_limited[joint]:
        lo, hi = model.jnt_range[joint]
        return float(lo), float(hi)
    return -np.pi, np.pi


def _vertex_rate(a: np.ndarray, b_tau: np.ndarray, lin: np.ndarray, vertices: np.ndarray, dt: float) -> float:
    rates = (a @ b_tau)[lin] @ vertices
    return float(np.linalg.norm(rates, axis=0).max()) * dt


def _ctrl_vertices(model: MjModel) -> np.ndarray:
    # Columns are the 2^nu sign corners of the ctrl box; the norm is convex, so its box max is at a corner.
    return np.array(list(itertools.product((-1.0, 1.0), repeat=model.nu))).T


def forward_rate(model: MjModel, data: MjData, body: int | None, dt: float) -> float:
    """Largest action-driven change of the forward point's speed in one env step, at the current configuration.

    ``max over a ∈ {±1}^nu of ‖(A · B · diag(τmax) · a)[root_linear]‖ · dt``, with ``A`` the projected inverse
    mass of ``body`` welded, or ``A = M⁻¹`` in flight (``body`` None, no foot welded). ``forward_bound`` maximizes
    this same quantity over configurations.

    Args:
        model: Compiled MuJoCo model.
        data: Data with current kinematics and mass matrix (``mj_forward`` run).
        body: Welded stance body id, or None for flight.
        dt: Env step in seconds.

    Returns:
        The per-step rate (velocity change), non-negative.
    """
    m_inv = inverse_mass(model, data)
    a = m_inv if body is None else WeldedStance(model, body).projected_inverse_mass(data, m_inv)
    b_tau = actuation_matrix(model) * torque_limits(model)
    return _vertex_rate(a, b_tau, root_linear_dofs(model), _ctrl_vertices(model), dt)


class _StancePoint:
    """Evaluates the forward-bound quantities of one mode at a configuration: a welded foot, or flight.

    The configuration maps dof to position; dofs it leaves out sit at ``qpos0``. ``speed`` needs a welded foot.
    """

    def __init__(
        self,
        model: MjModel,
        body: int | None,
        dt: float,
        ceilings: Mapping[int, float],
        window: PitchWindow | None = None,
    ) -> None:
        self._model = model
        self._data = MjData(model)
        self._dt = dt
        self._stance = None if body is None else WeldedStance(model, body)
        self._lin = root_linear_dofs(model)
        self._b_tau = actuation_matrix(model) * torque_limits(model)
        self._vertices = _ctrl_vertices(model)
        self._window = window
        if self._stance is not None:
            self._qdot_max = np.array([ceilings[int(d)] for d in self._stance.chain])
            self._lin_rows = np.isin(self._stance.root, self._lin)
            if window is not None:
                self._pitch_row = int(np.flatnonzero(self._stance.root == window.dof)[0])

    def speed(self, q: dict[int, float]) -> float:
        if self._stance is None:
            raise ValueError("speed needs a welded stance foot")
        set_configuration(self._model, self._data, q)
        return float(np.linalg.norm(self._stance.velocity_map(self._data), axis=0) @ self._qdot_max)

    def windowed_speed(self, q: dict[int, float]) -> float:
        if self._stance is None or self._window is None:
            raise ValueError("windowed_speed needs a welded stance foot and a pitch window")
        set_configuration(self._model, self._data, q)
        root_map = self._stance.root_map(self._data)
        return slab_box_max_norm(
            root_map[self._lin_rows], root_map[self._pitch_row], self._qdot_max, self._window.w_max
        )

    def rate(self, q: dict[int, float]) -> float:
        set_configuration(self._model, self._data, q)
        m_inv = inverse_mass(self._model, self._data)
        a = m_inv if self._stance is None else self._stance.projected_inverse_mass(self._data, m_inv)
        return _vertex_rate(a, self._b_tau, self._lin, self._vertices, self._dt)


def _accel_at(
    model: MjModel,
    data: MjData,
    stance: WeldedStance | None,
    b_tau: np.ndarray,
    vertices: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    if data.qvel.any():
        data.qvel[:] = 0.0
        mj_forward(model, data)
    m_inv = inverse_mass(model, data)
    a = m_inv if stance is None else stance.projected_inverse_mass(data, m_inv)
    # Gravity and springs enter because the ceiling is about which speeds are reachable, not about what the action
    # alone changes; the expression is affine in the action, so |.| is convex and its box max is at a vertex.
    drift = data.qfrc_passive - data.qfrc_bias
    acc = a[rows] @ (b_tau @ vertices + drift[:, None])
    return np.abs(acc).max(axis=1)


def joint_accel(model: MjModel, data: MjData, body: int | None) -> np.ndarray:
    """Largest acceleration of each actuated joint over the ctrl box, at the current configuration and rest.

    ``max over a ∈ {±1}^nu of |(A · (B · diag(τmax) · a + qfrc_passive − qfrc_bias))_j|`` at ``qvel = 0``, so the
    passive and bias forces are gravity and springs only (no damping, Coriolis or centrifugal terms). ``A`` is the
    projected inverse mass of ``body`` welded, or ``M⁻¹`` in flight (``body`` None).

    Args:
        model: Compiled MuJoCo model.
        data: Data at the configuration (``mj_forward`` run); a nonzero ``qvel`` is zeroed and the model
            re-run.
        body: Welded stance body id, or None for flight.

    Returns:
        Non-negative array of length ``nu``, in ``actuated_dofs`` order.
    """
    stance = None if body is None else WeldedStance(model, body)
    b_tau = actuation_matrix(model) * torque_limits(model)
    return _accel_at(model, data, stance, b_tau, _ctrl_vertices(model), actuated_dofs(model))


class _AccelPoint:
    """``joint_accel`` of one mode, memoized per configuration so the per-dof searches share evaluations.

    ``rows`` picks the dofs whose acceleration is returned: the actuated dofs by default, the pitch dof for
    ``pitch_window``.
    """

    def __init__(self, model: MjModel, body: int | None, rows: np.ndarray | None = None) -> None:
        self._model = model
        self._rows = actuated_dofs(model) if rows is None else rows
        self._data = MjData(model)
        self._stance = None if body is None else WeldedStance(model, body)
        self._b_tau = actuation_matrix(model) * torque_limits(model)
        self._vertices = _ctrl_vertices(model)
        self._cache: dict[tuple[tuple[int, float], ...], np.ndarray] = {}

    def accel(self, q: dict[int, float]) -> np.ndarray:
        key = tuple(sorted(q.items()))
        hit = self._cache.get(key)
        if hit is None:
            set_configuration(self._model, self._data, q)
            hit = self._cache[key] = _accel_at(
                self._model, self._data, self._stance, self._b_tau, self._vertices, self._rows
            )
        return hit


@dataclass(frozen=True)
class JointSpeedLimit:
    """Speed ceiling of one actuated joint: the lower of its damping terminal speed and its travel reach.

    Attributes:
        dof: Dof index.
        terminal: ``(actuator + spring + gravity) / damping`` (``joint_speed_ceilings``), the speed at which
            damping balances the largest drive; coupling and constraint forces are left out.
        accel: ``α``, the joint's largest acceleration over modes, configurations and ctrl vertices (rad/s²).
        travel: ``θ``, the joint's range width (rad); ``inf`` if the joint is unlimited.
        reach: ``√(2·α·θ)``, the speed a stroke from rest reaches across the travel; ``inf`` if unlimited.
        ceiling: ``min(terminal, reach)``.
        binding: ``travel`` if the reach is below the terminal speed, else ``damping``.
        notes: One line: the terminal's three torque parts, then any modes whose ``α`` grid hit its cap unconverged
            but were accepted as not binding, ``; ``-separated.
    """

    dof: int
    terminal: float
    accel: float
    travel: float
    reach: float
    ceiling: float
    binding: Literal["damping", "travel"]
    notes: str = ""


_NON_BINDING_FRACTION = 0.5


def combine_mode_maxima(modes: Mapping[str, float | GridNotConvergedError]) -> tuple[float, str]:
    """Max of ``α`` over modes, tolerating unconverged modes that sit far below the converged max.

    A grid max is a lower estimate, so an unconverged mode is only safe to drop when even a much larger true max
    would not set ``α``: its last grid value must be below half the max over the converged modes. Used for ``α``
    alone; every other grid max still raises at the cap.

    Args:
        modes: Mode name to its converged max, or the error its grid search raised.

    Returns:
        The max over converged modes, and one note line per accepted unconverged mode (empty if none).

    Raises:
        GridNotConvergedError: If no mode converged, or an unconverged mode's last value is at least half the
            converged max (within 2x, or above it, so it may set ``α``).
    """
    converged = [v for v in modes.values() if not isinstance(v, GridNotConvergedError)]
    if not converged:
        raise GridNotConvergedError(f"no alpha mode converged: {list(modes)} (stop and report to the controller)")
    best = max(converged)
    lines: list[str] = []
    for name, v in modes.items():
        if not isinstance(v, GridNotConvergedError):
            continue
        last = v.history[-1] if v.history else float("inf")
        if last >= _NON_BINDING_FRACTION * best:
            raise GridNotConvergedError(
                f"alpha mode {name} did not converge and its last value {last:.6g} is within 2x of the converged "
                f"max {best:.6g}; history {v.history} (stop and report to the controller)",
                history=v.history,
            )
        lines.append(f"{name}: not converged, not binding (last {last:.6g} < half of {best:.6g}); history {v.history}")
    return best, "\n".join(lines)


def _mode_value(
    fn: Callable[[dict[int, float]], float],
    outer: Mapping[int, tuple[float, float]],
    coarse_inner: Mapping[int, tuple[float, float]],
    refine_sets: Sequence[Mapping[int, tuple[float, float]]],
    spec: GridSpec,
) -> float | GridNotConvergedError:
    try:
        return _mode_search(fn, outer, coarse_inner, refine_sets, spec).value
    except GridNotConvergedError as err:
        return err


def joint_speed_limits(u: Any, spec: GridSpec = GridSpec()) -> dict[int, JointSpeedLimit]:
    """Travel-limited speed ceiling of each actuated joint, ``min(terminal, √(2·α·θ))``.

    ``α`` is the max of ``joint_accel`` over the same modes and configurations as ``forward_bound``'s max|df|:
    per welded foot, the chain joints on a converged grid and the other legs' joints on a 3-point grid with top-3
    refinement; in flight (``A = M⁻¹``), every leg joint on a 3-point grid, the top 3 combinations refined over
    each leg's chain (``_mode_search``). The reach assumes a stroke from rest against a rigid stop; MuJoCo's soft
    joint limits violate that on Ant (``docs/analytic_gradients.md``), so the ceiling is an assumption, not a bound.

    Args:
        u: Unwrapped MuJoCo env.
        spec: Grid refinement schedule, applied to each grid separately.

    Returns:
        Map from actuated dof to its ``JointSpeedLimit``, in ``actuated_dofs`` order.

    Raises:
        GridNotConvergedError: If a mode's grid reaches its cap without converging and ``combine_mode_maxima``
            cannot rule it out as non-binding.
        UnboundedBoundError: If an actuated dof has zero damping.
    """
    model = u.model
    terminal = joint_speed_ceilings(model)
    torques = terminal_torques(model)
    legs = {int(d): _joint_range(model, int(d)) for d in leg_dofs(model)}
    chains: dict[int, dict[int, tuple[float, float]]] = {
        body: {int(d): legs[int(d)] for d in chain_dofs(model, body)} for body in stance_bodies(model)
    }
    points = {body: _AccelPoint(model, body) for body in chains}
    flight = _AccelPoint(model, None)
    limits: dict[int, JointSpeedLimit] = {}
    for i, dof in enumerate(int(d) for d in actuated_dofs(model)):
        modes: dict[str, float | GridNotConvergedError] = {}
        for body, chain in chains.items():
            outer = {d: r for d, r in legs.items() if d not in chain}
            modes[f"foot {model.body(body).name or body}"] = _mode_value(
                lambda q, p=points[body], i=i: float(p.accel(q)[i]), outer, chain, [chain], spec
            )
        modes["flight"] = _mode_value(lambda q, i=i: float(flight.accel(q)[i]), legs, {}, list(chains.values()), spec)
        alpha, mode_notes = combine_mode_maxima(modes)
        part = torques[dof]
        notes = (
            f"terminal torque: actuator {part.actuator:.6g}, spring {part.spring:.6g}, gravity {part.gravity:.6g} N*m"
            + (f"; {mode_notes.replace(chr(10), '; ')}" if mode_notes else "")
        )
        joint = int(model.dof_jntid[dof])
        if model.jnt_limited[joint]:
            lo, hi = model.jnt_range[joint]
            travel = float(hi - lo)
            reach = float(np.sqrt(2.0 * alpha * travel))
        else:
            travel = reach = float("inf")
        limits[dof] = JointSpeedLimit(
            dof=dof,
            terminal=terminal[dof],
            accel=alpha,
            travel=travel,
            reach=reach,
            ceiling=min(terminal[dof], reach),
            binding="travel" if reach < terminal[dof] else "damping",
            notes=notes,
        )
    return limits


@dataclass(frozen=True)
class PitchWindow:
    """Cap on the torso pitch rate from the healthy pitch window of a terminating task.

    While the episode runs, the torso pitch has stayed in ``(lo, hi)`` at every env-step boundary since reset. Run
    time backwards from a state with pitch ``θ`` and rate ``ω > 0``: with ``|pitch accel| ≤ alpha``, the pitch ``s``
    earlier is at most ``θ − ω·s + ½·alpha·s²``, and it must stay ``≥ lo``, so that bound must too; at
    ``s = ω/alpha`` this gives ``ω ≤ √(2·alpha·(θ − lo)) ≤ √(2·alpha·width)``, and the same on the upper edge for
    ``ω < 0``. Health is checked only every env step ``dt``, and the parabola's excursion between two checks is at
    most ``alpha·dt²/8``, so ``w_max = √(2·alpha·(width + alpha·dt²/8))``. At a mid-step state ``θ`` can exceed
    ``hi`` by up to ``alpha·dt²/8``; with ``ω > 0`` there, a healthy next check forces ``ω < alpha·dt/2``, so the
    cap still holds, and the terminating step is covered by the ``+ max|Δf|`` term of the range.

    Attributes:
        dof: The root pitch dof (the planar root's hinge).
        lo: Lower end of ``healthy_angle_range`` (rad).
        hi: Upper end of ``healthy_angle_range`` (rad).
        width: ``W = hi − lo`` (rad).
        alpha: ``α_pitch``, the largest torso pitch acceleration over modes, configurations and ctrl vertices
            (rad/s²).
        w_max: ``√(2·alpha·(width + alpha·dt²/8))`` (rad/s), ``dt`` the env step.
        notes: Modes whose grid hit its cap unconverged but were accepted as not binding (empty if none).
    """

    dof: int
    lo: float
    hi: float
    width: float
    alpha: float
    w_max: float
    notes: str = ""


def _pitch_dof(model: MjModel) -> int:
    angular = np.setdiff1d(root_dofs(model), root_linear_dofs(model))
    if len(angular) != 1:
        raise ValueError("the pitch window needs a planar root with one hinge dof (stop and report)")
    return int(angular[0])


def pitch_window(u: Any, spec: GridSpec = GridSpec()) -> PitchWindow | None:
    """Pitch-rate cap from the healthy pitch window, on tasks that terminate when the pitch leaves it.

    Applies only when the env terminates when unhealthy and has a ``healthy_angle_range`` (Hopper, Walker2d).
    ``α_pitch`` is the max over modes (each welded foot, then flight) of the torso pitch row of ``A`` applied to
    ``B·diag(τmax)·a + qfrc_passive − qfrc_bias`` at zero velocity over the ctrl vertices, searched exactly like
    ``joint_speed_limits``'s ``α`` (``_mode_search``, then ``combine_mode_maxima``). Joint-limit constraint forces
    are left out, the same rigid-stop assumption as the joint ceilings.

    Args:
        u: Unwrapped MuJoCo env.
        spec: Grid refinement schedule, applied to each grid separately.

    Returns:
        The ``PitchWindow``, or None if the task has no healthy pitch window.

    Raises:
        GridNotConvergedError: If a mode's grid reaches its cap without converging and ``combine_mode_maxima``
            cannot rule it out as non-binding.
        ValueError: If the window applies but the root is not planar.
    """
    angle_range = getattr(u, "_healthy_angle_range", None)
    if not getattr(u, "_terminate_when_unhealthy", False) or angle_range is None:
        return None
    model = u.model
    dof = _pitch_dof(model)
    rows = np.array([dof])
    legs = {int(d): _joint_range(model, int(d)) for d in leg_dofs(model)}
    chains: dict[int, dict[int, tuple[float, float]]] = {
        body: {int(d): legs[int(d)] for d in chain_dofs(model, body)} for body in stance_bodies(model)
    }
    modes: dict[str, float | GridNotConvergedError] = {}
    for body, chain in chains.items():
        point = _AccelPoint(model, body, rows)
        outer = {d: r for d, r in legs.items() if d not in chain}
        modes[f"foot {model.body(body).name or body}"] = _mode_value(
            lambda q, p=point: float(p.accel(q)[0]), outer, chain, [chain], spec
        )
    flight = _AccelPoint(model, None, rows)
    modes["flight"] = _mode_value(lambda q: float(flight.accel(q)[0]), legs, {}, list(chains.values()), spec)
    alpha, mode_notes = combine_mode_maxima(modes)
    lo, hi = (float(x) for x in angle_range)
    width = hi - lo
    dt = float(u.dt)
    w_max = float(np.sqrt(2.0 * alpha * (width + alpha * dt**2 / 8.0)))
    return PitchWindow(dof=dof, lo=lo, hi=hi, width=width, alpha=alpha, w_max=w_max, notes=mode_notes)


def slab_box_max_norm(g: np.ndarray, c: np.ndarray, box: np.ndarray, w: float) -> float:
    """Max of ``‖g·x‖`` over the box ``|x_j| ≤ box_j`` intersected with the slab ``|c·x| ≤ w``.

    The norm is convex, so its max over the polytope is at a vertex. A vertex has ``n`` active constraints, and the
    two slab planes are parallel, so it is either a box corner inside the slab or the point where a box edge (all
    coordinates but one at a corner) crosses a slab plane ``c·x = ±w``.

    Args:
        g: Matrix of shape ``(m, n)``.
        c: Slab normal of length ``n``.
        box: Non-negative half-widths of length ``n``.
        w: Non-negative slab half-width.

    Returns:
        The max norm.
    """
    n = len(box)
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=n))) * box
    # Relative slack so corners lying on a slab plane are not lost to rounding.
    tol = 1e-12 * (w + float(np.abs(c) @ box))
    candidates = [corners[np.abs(corners @ c) <= w + tol]]
    for k in range(n):
        if c[k] == 0.0:
            continue
        edges = corners[corners[:, k] > 0].copy()
        rest = edges @ c - edges[:, k] * c[k]
        for target in (w, -w):
            edges[:, k] = (target - rest) / c[k]
            candidates.append(edges[np.abs(edges[:, k]) <= box[k] * (1.0 + 1e-12)].copy())
    points = np.concatenate(candidates)
    return float(np.linalg.norm(points @ g.T, axis=1).max())


_TOP_COMBOS = 3


def _three_point(lo: float, hi: float) -> tuple[float, float, float]:
    return (lo, 0.5 * (lo + hi), hi)


@dataclass(frozen=True)
class _Refinement:
    """One converged grid of a mode search: the dofs it gridded, the values the other dofs were held at."""

    dofs: tuple[int, ...]
    fixed: tuple[tuple[int, float], ...]
    result: GridResult


@dataclass(frozen=True)
class _ModeMax:
    """Outcome of ``_mode_search``: the max, the coarse scores of the refined combinations, and each refinement."""

    value: float
    n_combos: int
    top_coarse: tuple[float, ...]
    refinements: tuple[_Refinement, ...]


def _mode_search(
    fn: Callable[[dict[int, float]], float],
    outer: Mapping[int, tuple[float, float]],
    coarse_inner: Mapping[int, tuple[float, float]],
    refine_sets: Sequence[Mapping[int, tuple[float, float]]],
    spec: GridSpec,
) -> _ModeMax:
    """Maximizes ``fn`` over a 3-point grid on ``outer`` and converged grids on ``refine_sets``.

    Every combination of (low, mid, high) on the ``outer`` dofs is scored by the max of ``fn`` over the
    ``spec.start``-point grid on ``coarse_inner``. The top ``_TOP_COMBOS`` combinations (ties in enumeration
    order) are refined: for each refine set, ``grid_max`` runs over its dofs with every other dof of the
    combination held. Refinements that repeat a (dofs, held values) pair run once. The result is still a max over
    a finite set of configurations.
    """
    outer_dofs = list(outer)
    inner_dofs = list(coarse_inner)
    inner_axes = [_grid_axis(*coarse_inner[d], spec.start) for d in inner_dofs]
    scored: list[tuple[float, dict[int, float]]] = []
    for combo in itertools.product(*(_three_point(*outer[d]) for d in outer_dofs)):
        held = dict(zip(outer_dofs, combo, strict=True))
        score = max(fn({**held, **dict(zip(inner_dofs, p, strict=True))}) for p in itertools.product(*inner_axes))
        scored.append((score, held))
    top = sorted(scored, key=lambda s: -s[0])[:_TOP_COMBOS]
    refinements: list[_Refinement] = []
    seen: set[tuple[tuple[int, ...], tuple[tuple[int, float], ...]]] = set()
    for _, held in top:
        for ranges in refine_sets:
            fixed = tuple((d, v) for d, v in held.items() if d not in ranges)
            key = (tuple(ranges), fixed)
            if key in seen:
                continue
            seen.add(key)
            base = dict(fixed)
            result = grid_max(lambda q, base=base: fn({**base, **q}), ranges, spec)
            refinements.append(_Refinement(dofs=tuple(ranges), fixed=fixed, result=result))
    return _ModeMax(
        value=max(r.result.value for r in refinements),
        n_combos=len(scored),
        top_coarse=tuple(s for s, _ in top),
        refinements=tuple(refinements),
    )


def _refinement_lines(mode: _ModeMax) -> list[str]:
    return [
        f"  refined dofs {list(r.dofs)} with {({d: round(v, 6) for d, v in r.fixed}) or 'nothing'} held: "
        f"{r.result.value:.6g} at "
        f"{r.result.points} pts/joint, history {r.result.history}"
        for r in mode.refinements
    ]


def integrator_assumption(model: MjModel) -> str:
    """States how ``A``'s plain mass matrix relates to the model's integrator.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        One assumption line naming ``model.opt.integrator``.
    """
    name = mjtIntegrator(int(model.opt.integrator)).name.removeprefix("mjINT_")
    euler_damp = not model.opt.disableflags & int(mjtDisableBit.mjDSBL_EULERDAMP)
    if name in ("IMPLICIT", "IMPLICITFAST") or (name == "EULER" and euler_damp):
        return (
            f"integrator {name} treats joint damping implicitly, so the step's effective mass is M + h*D; A uses "
            "the plain M (with armature). M + h*D >= M in the Loewner order gives (M + h*D)^-1 <= M^-1, but that "
            "is not proven to carry over to the root-linear rows of the projected A; it is checked numerically "
            "on HalfCheetah (docs/analytic_gradients.md)"
        )
    if name == "RK4" or name == "EULER":
        return (
            f"integrator {name} applies joint damping explicitly, so A's M (with armature) is the mass matrix the "
            "integrator uses; no h*D term arises"
        )
    return f"integrator {name}: its damping treatment is not analysed here, so A's use of plain M is unchecked"


_FORWARD_ASSUMPTIONS = (
    (
        "the stance foot is welded (no slip, no rotation), one foot at a time, max over feet; flight (no foot welded, "
        "A = M^-1) is a further mode of the max|df| max"
    ),
    "the rigid weld ignores contact softness (solref/solimp)",
    (
        "joint-speed ceiling is min(terminal, sqrt(2*alpha*travel)); the terminal is (gear*max|ctrlrange| + max "
        "spring torque over the range + |g|*sum of subtree mass*lever from the joint anchor)/damping, so springs and "
        "gravity are in, inertial coupling and constraint forces (contact, weld, joint limits) left out; a stroke "
        "starts from rest and covers at most the travel against a rigid stop (rigid stop assumed; MuJoCo's soft "
        "joint limits violate it on Ant, see docs/analytic_gradients.md); alpha includes gravity and springs at "
        "zero joint velocity, Coriolis and centrifugal terms left out; alpha is a grid max over the forward-rate "
        "domain. Known "
        "violations on Ant: the reset transient (init_qpos ankles at 0 deg lie outside their +-[30, 70] deg ranges, "
        "~21 rad/s expulsion, excluded because no action causes it) and the steady-state soft-stop excess (ankles "
        "<= 15.18 rad/s against 14.58, hips ~18.2 against 17.90)"
    ),
    "the forward point's speed norm (x-z planar, 3-D on Ant) bounds |v_x|",
    (
        "v_max grids the chain joints alone: G depends only on them, since the other joints do not move the welded "
        "foot relative to the torso (the non-chain joints sit at qpos0 there)"
    ),
    (
        "in flight, joint motion alone does not raise the forward point's speed above the welded-chain v_max "
        "(stated, not derived), so flight does not change the range"
    ),
    (
        "max|df| domain: per welded foot, the chain joints on the converged grid and the non-chain hinge joints on "
        "a 3-point grid (low, mid, high of jnt_range), every combination scored on the start-point chain grid and "
        "the top 3 refined on the converged chain grid; in flight, every leg joint on the 3-point grid, the top 3 "
        "combinations refined on the converged grid over each leg's chain in turn, the other joints held. This is "
        "still a max over a finite domain, not a proof that it bounds the continuum"
    ),
    "max|df| is the action-driven velocity change relative to zero action; impacts excluded",
    (
        "f is the step-average velocity dx/dt over the env step, so an action held over the step changes f by "
        "about half the end-of-step velocity change a*dt the bound uses: up to 2x loose on this account"
    ),
    (
        "the ctrl box is symmetric, so the 2^nu sign vertices of +-gear*max|ctrlrange| are its vertex set; the "
        "rate is a norm, convex in the action, so its max over the box is at a vertex"
    ),
    (
        "the weld's velocity-product (Jdot*qdot) term is dropped as higher order: the action changes qdot by zero "
        "at the start of the step, so its effect there is second order in dt"
    ),
)


_PITCH_WINDOW_ASSUMPTION = (
    "pitch window: while the episode runs the torso pitch has stayed inside healthy_angle_range (width W) at every "
    "env-step boundary since reset; running time backwards from pitch theta and rate omega, theta - omega*s + "
    "alpha*s^2/2 >= lo for all earlier s, and at s = omega/alpha this gives omega <= sqrt(2*alpha*(theta - lo)) <= "
    "sqrt(2*alpha*W) (likewise at the upper edge); health is checked only every env step dt, so the pitch can leave "
    "and re-enter between checks by at most alpha*dt^2/8, giving |pitch rate| <= w_max = "
    "sqrt(2*alpha_pitch*(W + alpha_pitch*dt^2/8)); at a mid-step state theta can exceed hi by up to alpha*dt^2/8, "
    "and with omega > 0 there a healthy next check forces omega < alpha*dt/2, so the cap still holds, the "
    "terminating step being covered by the + max|df| term; the reset pitch-rate noise is negligible (it adds "
    "omega0^2 ~ (0.005)^2 to w_max^2); alpha_pitch is the largest |torso pitch acceleration| over the ctrl "
    "vertices at zero velocity, so the velocity-product (Coriolis and centrifugal) terms are excluded, an "
    "assumption the rollout validation checks; gravity and springs are included, joint-limit constraint forces "
    "left out (the rigid-stop assumption of the joint ceilings), impacts excluded, a grid max over each welded "
    "foot and flight on the forward-rate domain; "
    "with a foot welded the pitch rate is c*qdot (c the pitch row of the welded root map), so v_max is the vertex "
    "max of ||G*qdot|| over the box |qdot_j| <= ceiling_j intersected with the slab |c*qdot| <= w_max, gridded over "
    "the chain joints; the terminating step leaves the window and still pays forward reward, so range_max = v_max + "
    "max|df|"
)


def forward_bound(u: Any, spec: GridSpec = GridSpec()) -> TermBound:
    """Bounds the forward-velocity term over welded stance feet and flight.

    ``v_max = max_feet max_grid Σ_j ‖G[:, j]‖ · q̇max_j`` gives the range ``(−v_max, v_max)``, gridded over each
    foot's chain joints. On tasks with a healthy pitch window (``pitch_window``), ``v_max`` is instead the max over
    the same grid of ``slab_box_max_norm(G, c, q̇max, w_max)`` and the range is ``±(v_max + max_abs_df)``, since
    the terminating step leaves the window and still pays forward reward. ``max_abs_df`` is the max of
    ``forward_rate`` over modes (each foot welded, then flight) and configurations: per foot, the chain joints on
    a converged grid and the other legs' joints on a 3-point grid with top-3 refinement; in flight, every leg
    joint on a 3-point grid, the top 3 combinations refined over each leg's chain (``_mode_search``).

    Args:
        u: Unwrapped MuJoCo env.
        spec: Grid refinement schedule, applied to each grid separately.

    Returns:
        The forward ``TermBound``.

    Raises:
        GridNotConvergedError: If a grid reaches its cap without converging and ``combine_mode_maxima`` cannot rule
            it out as non-binding.
        UnboundedBoundError: If an actuated dof has zero damping.
    """
    model = u.model
    dt = float(u.dt)
    legs = {int(d): _joint_range(model, int(d)) for d in leg_dofs(model)}
    chains: dict[int, dict[int, tuple[float, float]]] = {
        body: {int(d): legs[int(d)] for d in chain_dofs(model, body)} for body in stance_bodies(model)
    }
    limits = joint_speed_limits(u, spec)
    ceilings = {d: lim.ceiling for d, lim in limits.items()}
    window = pitch_window(u, spec)
    v_max = v_window = df_max = 0.0
    lines: list[str] = [
        f"dof {d}: terminal {lim.terminal:.6g}, accel {lim.accel:.6g}, travel {lim.travel:.6g}, reach {lim.reach:.6g}, "
        f"ceiling {lim.ceiling:.6g} ({lim.binding})" + (f"; {lim.notes}" if lim.notes else "")
        for d, lim in limits.items()
    ]
    for body, chain in chains.items():
        point = _StancePoint(model, body, dt, ceilings, window)
        speed = grid_max(point.speed, chain, spec)
        outer = {d: r for d, r in legs.items() if d not in chain}
        rate = _mode_search(point.rate, outer, chain, [chain], spec)
        v_max = max(v_max, speed.value)
        df_max = max(df_max, rate.value)
        windowed = ""
        if window is not None:
            slab = grid_max(point.windowed_speed, chain, spec)
            v_window = max(v_window, slab.value)
            windowed = (
                f"; v_max with the pitch window {slab.value:.6g} at {slab.points} pts/joint, history {slab.history}"
            )
        lines += [
            (
                f"foot {model.body(body).name or body} (chain dofs {list(chain)}, non-chain dofs {list(outer)}): "
                f"v_max {speed.value:.6g} at {speed.points} pts/joint, history {speed.history}{windowed}; "
                f"max|df| {rate.value:.6g} ({rate.n_combos} non-chain combinations, top coarse "
                f"{[round(c, 6) for c in rate.top_coarse]})"
            ),
            *_refinement_lines(rate),
        ]
    flight = _mode_search(_StancePoint(model, None, dt, ceilings).rate, legs, {}, list(chains.values()), spec)
    df_max = max(df_max, flight.value)
    lines += [
        (
            f"flight (no foot welded, A = M^-1): max|df| {flight.value:.6g} ({flight.n_combos} leg-joint combinations, "
            f"top coarse {[round(c, 6) for c in flight.top_coarse]})"
        ),
        *_refinement_lines(flight),
    ]
    assumptions: tuple[str, ...] = (*_FORWARD_ASSUMPTIONS, integrator_assumption(model))
    range_max = v_max
    if window is not None:
        range_max = v_window + df_max
        lines += [
            (
                f"pitch window W {window.width:.6g} rad (healthy_angle_range {window.lo:g}..{window.hi:g}, dof "
                f"{window.dof}), alpha_pitch {window.alpha:.6g} rad/s^2, w_max {window.w_max:.6g} rad/s"
                + (f"; {window.notes.replace(chr(10), '; ')}" if window.notes else "")
            ),
            f"pitch window: v_max {v_window:.6g} against {v_max:.6g} without it",
            f"range_max = v_max {v_window!r} + max|df| {df_max!r} (the terminating step still pays forward reward)",
        ]
        assumptions = (*assumptions, _PITCH_WINDOW_ASSUMPTION)
    notes = "\n".join([f"dt = {dt:g} s per env step.", *lines, "Assumptions:", *(f"- {a}" for a in assumptions)])
    return TermBound(
        component="forward",
        range_min=-range_max,
        range_max=range_max,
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
    "non-foot cfrc_ext entries (torso, leg and aux bodies) are treated as unchanged by the action",
    "the rigid weld ignores contact softness (solref/solimp)",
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
    saturated = True
    for body in stance_bodies(model):
        foot = _FootWrench(model, body, clip)
        ranges = {int(d): _joint_range(model, int(d)) for d in foot.chain}
        result = grid_max(foot.clipped_change, ranges, spec)
        part = sum(clip_square_change(float(x), clip) for x in foot.entry_max)
        saturated = saturated and bool((foot.entry_max >= clip).all())
        total += part
        lines.append(
            f"foot {model.body(body).name or body} (chain dofs {list(ranges)}): "
            f"dF_max [torque; force] = {np.array2string(foot.entry_max, precision=6)}; "
            f"sum_e clip_square_change = {part:.6g}; grid {result.points} pts/joint, history {result.history}"
        )
    # A saturated entry already contributes its ceiling clip², so no other configuration of the joints off the
    # grid (the other legs) can raise the sum; otherwise their qpos0 placement is an assumption of this bound.
    if saturated:
        domain = (
            "every entry of every foot saturates (dF_max >= clip), so each foot's sum is at its ceiling 6*clip^2 and "
            "no configuration of the non-chain joints (held at qpos0 on the chain grid) can raise it"
        )
    else:
        domain = "the non-chain joints are held at qpos0 on the chain grid; the bound does not cover other values"
    notes = "\n".join([*lines, "Assumptions:", *(f"- {a}" for a in (*_CONTACT_ASSUMPTIONS, domain))])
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
