# Analytic Max-Gradient Derivations (Stage 2, Spec 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each dense term of Hopper/Walker2d/HalfCheetah/Ant-v5, derive the range of `f` and the max action-driven
per-step change `|Δf|` from the compiled MuJoCo model, then produce the analytic-arm DARB gains. Add a hand-verifiable
derivation document and a numerical tightness check.

**Architecture:** A new subpackage `src/darb/analytic/` holds the code. `model.py` reads constants from the
compiled model. `stance.py` does welded-stance-foot kinematics and dynamics. `bounds.py` computes the per-term
bounds and a grid max with convergence. `tightness.py` holds the numerical one-step estimator. A new study,
`studies/analytic_gradients/`, turns those into `analytic_bounds.csv` and `tightness.csv` using the existing DARB
math and provenance helpers. `docs/analytic_gradients.md` carries the derivations. Its citations are
machine-checked against the installed sources.

**Tech Stack:** Python 3.12, uv, mujoco 4.1.0 Python bindings (`mj_jacBody`, `mj_fullM`, `mj_solveM`, `mj_step`),
gymnasium 1.4.0, numpy, pandas, pyyaml, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-02-analytic-gradients-design.md` (approved 2026-12-02). Related decisions:
ADR-010, ADR-013 and ADR-014 in `docs/project_notes/decisions.md`.

## Global Constraints

- Tasks: Hopper-v5, Walker2d-v5, HalfCheetah-v5, Ant-v5 at default constructor kwargs. Dense terms only: forward
  and ctrl, plus contact on Ant. Survive is excluded (ADR-004).
- Name the versions together everywhere, e.g. "Hopper-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)". Citations are GitHub
  permalinks at tags `v1.4.0` (Farama-Foundation/Gymnasium) and `4.1.0` (google-deepmind/mujoco).
- Δt = one env step = `model.opt.timestep × frame_skip`, read as `env.unwrapped.dt`. All `max_abs_df` values are
  per env step. Feed them to `calculate_weights(..., del_t=1.0)`.
- No probe or rollout data feeds the analytic arm (ADR-010). Stage-1 probe values appear only in `tightness.csv`.
- No hard-coded derived constants in `src/`. Every bound is computed from the compiled model or env attributes.
  Tests pin the hand-derived values.
- Each derived number carries labels from {`closed form`, `assumption`, `grid max`, `numerical`}, and each range
  carries a kind from {`dynamics`, `task`}. A grid max or numerical value is never labelled `closed form`.
- Forward bound (ADR-013):
  - The stance foot is welded: it neither slips nor rotates. Take the max over stance feet, one at a time.
  - Joint-speed ceiling = `gear × max|ctrlrange| / damping`. Springs, gravity, coupling torques and joint-limit
    impulses are stated assumptions; they are not folded in.
  - max |Δf| is action-driven only: the change the action causes relative to zero action, with impacts excluded.
- `K = Σ k_gym,i · range(f_i)` over dense terms (ADR-014). Raw env weight = `k_i / range_i`, computed by the
  existing `darb.study.darb_arm_weights`.
- Stop-and-report to the controller, without picking an alternative, on any of these:
  - a bound that cannot be made dynamics-based;
  - an actuated joint with zero damping;
  - an env whose forward definition doesn't fit the stance-chain model;
  - an action-driven contact bound that cannot be derived;
  - a grid that hits its cap without converging.
- Project tooling: `uv run pytest -q`, `uv run ruff check . && uv run ruff format src tests studies`,
  `uv run ty check`. TDD, Google docstrings, type hints, and comments that explain why. Commit after each task.

## Controller rulings made while planning (record in the ledger)

- **Projected dynamics for the rate.** The spec sketches the forward rate as `‖M⁻¹τ‖·Δt` mapped through the
  stance Jacobian. With the foot welded, the consistent form is the constraint-projected inverse mass:
  `A = M⁻¹ − M⁻¹Jᵀ(J M⁻¹ Jᵀ)⁻¹ J M⁻¹`, where `J` is the stance weld Jacobian. The forward point's velocity change
  is then the root-linear rows of `A · B · τ · Δt`. This is the same assumption, stated exactly. Plain `M⁻¹`
  would let the root move as if airborne.
- **Speed norm instead of the x component.** The bounds use the norm of the forward point's linear velocity: the
  (x, z) speed for the planar models, the 3-D speed for Ant. They do not use the x component. The norm doesn't
  change under rigid rotation of the root, so the configuration grid only needs the chain joints, and
  `|v_x| ≤ ‖v‖` keeps it a valid bound. The cost is extra looseness, which the tightness check reports.
- **Non-chain joints sit at `qpos0` during the grid.** The grid covers only the stance chain's joints; this is a
  stated assumption. The numerical check samples every joint.
- **Contact: four feet, each welded alone, changes summed.** The contact set is the four foot bodies (the leaf
  bodies). Each foot's per-step change in its 6 clipped `cfrc_ext` entries is computed with that foot welded alone.
  The per-foot bounds are summed, which conservatively covers multi-foot stances.
  - Per entry, the bound is `2d − d²` with `d = min(ΔF_max, clip)` for a symmetric `clip = 1`. This is the
    largest possible change in `clip(F)²` when `F` moves by at most `ΔF_max` (derivation in Task 4).
  - Contact by the torso or thighs is crash or fall contact, which ADR-005 already excludes.
- **Numerical tightness estimator.** It simulates one env step directly and measures the action's effect:
  `|f(s, a) − f(s, 0)|` over seeded sampled states and the action-box vertices. `mjd_transitionFD` is dropped: it
  linearizes a single physics substep, while direct simulation covers the whole env step without linearizing.
  Rollouts are needed only to reach physically valid states, not to supply values.

## Review Focus

1. **The weld Jacobian rows for the planar models.** The planar models (Hopper, Walker2d, HalfCheetah) have root
   dofs slide-x, slide-z and hinge-y. The weld must constrain exactly the in-plane rows (lin x, lin z, rot y), or
   `J_root` is singular or wrong. Pinned by `test_weld_jacobian_planar_square` and the hand-check test in Task 2.
2. **The `cfrc_ext` reference frame.** It is com-based (a wrench about the subtree centre of mass, in world
   orientation), not the foot frame. Converting the weld constraint wrench wrongly silently mis-sizes `ΔF`. Pinned
   by `test_constraint_wrench_matches_cfrc_ext` in Task 4.
3. **Unit of `max_abs_df`.** It is per env step, not per second, and it is passed with `del_t=1.0`. Mixing these
   scales `w` by `1/Δt`, which is 125× on Hopper. Pinned by `test_analytic_weights_use_per_step_df` in Task 6.
4. **Values copied instead of read.** A bound copied from the XML instead of read from the model would survive a
   version bump. Pinned by the `*_reads_model` tests in Tasks 1, 3 and 4.
5. **A grid that reports a value without converging.** It must raise rather than return a number. Pinned by
   `test_grid_max_raises_when_cap_hit` in Task 3.

---

### Task 1: Model constants, TermBound, ctrl bound, contact range

**Files:**
- Create: `src/darb/analytic/__init__.py`, `src/darb/analytic/model.py`, `src/darb/analytic/bounds.py`
- Test: `tests/test_analytic_model.py`, `tests/test_analytic_bounds.py`

**Interfaces:**
- Consumes: `darb.adapters.mujoco.mujoco_components(env)` gives the stage-1 `ComponentSpec`s (names `forward`,
  `ctrl`, `contact`; `kind`; `weight` = k_gym).
- Produces:
  - `model.unwrapped(env_id: str, **kwargs) -> Any` makes the env and returns `env.unwrapped` (a MujocoEnv).
  - `model.actuated_dofs(model: mujoco.MjModel) -> np.ndarray` gives the dof index driven by each actuator
    (motor transmission on a hinge or slide joint). It raises `ValueError` for other transmission types.
  - `model.torque_limits(model) -> np.ndarray` gives `gear[:,0] * max(|ctrlrange|)` per actuator.
  - `model.joint_speed_ceilings(model) -> dict[int, float]` maps dof to `torque_limit / dof_damping`. It raises
    `UnboundedBoundError` when an actuated dof has damping 0.
  - `class UnboundedBoundError(ValueError)`.
  - `bounds.Label = Literal["closed form", "assumption", "grid max", "numerical"]`.
  - `@dataclass(frozen=True) bounds.TermBound` with fields `component: str`, `range_min: float`,
    `range_max: float`, `max_abs_df: float`, `range_labels: tuple[Label, ...]`, `df_labels: tuple[Label, ...]`,
    `range_kind: Literal["dynamics", "task"]`, `notes: str`. It has `property span -> float`.
  - `bounds.ctrl_bound(u: Any) -> TermBound`.
  - `bounds.contact_range(u: Any) -> tuple[float, float]` gives `(-n_rows*6*peak², 0)` over the non-world
    `cfrc_ext` rows. Move the logic of `adapters.mujoco._contact_bounds` here, and have `_contact_bounds` call it
    so the two cannot drift.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_analytic_model.py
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

# tests/test_analytic_bounds.py
@pytest.mark.parametrize("env_id,n", [("Hopper-v5", 3), ("Walker2d-v5", 6), ("HalfCheetah-v5", 6), ("Ant-v5", 8)])
def test_ctrl_bound(env_id, n):
    b = ctrl_bound(unwrapped(env_id))
    assert (b.range_min, b.range_max, b.max_abs_df) == (-n, 0.0, n)
    assert b.range_labels == ("closed form",) and b.df_labels == ("closed form",) and b.range_kind == "dynamics"

def test_contact_range_ant_default():
    assert contact_range(unwrapped("Ant-v5")) == (-78.0, 0.0)

def test_contact_range_reads_model():
    assert contact_range(unwrapped("Ant-v5", contact_force_range=(-2.0, 2.0))) == (-312.0, 0.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_analytic_model.py tests/test_analytic_bounds.py -q`
Expected: FAIL (ImportError: `darb.analytic`).

- [ ] **Step 3: Implement `model.py` and `ctrl_bound`/`contact_range`/`TermBound` in `bounds.py`.** The ctrl
  range uses `u.model.actuator_ctrlrange`: `−Σ max(lo², hi²)`. `max_abs_df` equals the span, because one action
  can go from 0 to a box corner. The `notes` string says so.

- [ ] **Step 4: Run them to see them pass, then run the full suite.** Run `uv run pytest -q`. The existing
  `tests/test_components.py` checks of Ant contact bounds still pass.

- [ ] **Step 5: Commit** `feat(analytic): model constants, ctrl bound and contact range`

---

### Task 2: Welded-stance kinematics and projected dynamics

**Files:**
- Create: `src/darb/analytic/stance.py`
- Test: `tests/test_analytic_stance.py`

**Interfaces:**
- Consumes: `model.actuated_dofs`, `model.unwrapped`.
- Produces:
  - `stance_bodies(model) -> list[int]` gives the leaf bodies (no children), excluding world. These are Hopper
    `foot`; Walker2d `foot`, `foot_left`; HalfCheetah `bfoot`, `ffoot`; and Ant bodies 4, 7, 10, 13, which are
    unnamed.
  - `root_dofs(model) -> np.ndarray` gives the dofs of joints attached to body 1 (torso).
  - `root_linear_dofs(model) -> np.ndarray`: planar `[rootx, rootz]` qvel indices, or the free joint's 3
    linear qvel indices. These give the forward point's (torso origin) linear velocity.
  - `chain_dofs(model, body: int) -> np.ndarray`: dofs of the non-root joints on the path from `body` up to the
    torso.
  - `weld_rows(model) -> np.ndarray`: rows of the 6×nv `[rot; lin]` body Jacobian (MuJoCo `mj_jacBody` gives
    `jacp`, `jacr`) that a weld constrains. Planar models (root = slide x, slide z, hinge y) use lin x, lin z,
    rot y. Free-root models use all 6.
  - `weld_jacobian(model, data, body: int) -> np.ndarray` gives the `len(weld_rows) × nv` matrix.
  - `root_velocity_map(model, data, body: int) -> np.ndarray` gives
    `G = −J_root⁻¹ J_chain[root_linear rows]`, shape `(n_lin, n_chain)`. It maps chain joint speeds to the
    forward point's linear velocity with the foot welded. It raises `ValueError` if `J_root` is singular
    (`np.linalg.cond > 1e10`).
  - `projected_inverse_mass(model, data, body: int) -> np.ndarray` gives `A = M⁻¹ − M⁻¹Jᵀ(JM⁻¹Jᵀ)⁻¹JM⁻¹`
    (nv×nv), with `M` from `mj_fullM` after `mj_forward`.
  - `actuation_matrix(model) -> np.ndarray`, nv×nu: `B[dof_j, i] = 1`, so that `τ_dof = B · (torque per
    actuator)`.
  - `set_configuration(model, data, values: Mapping[int, float]) -> None` sets the chain joint qpos (by dof → qpos
    address) on top of `qpos0`, then runs `mj_forward`.

- [ ] **Step 1: Write the failing tests**

```python
def test_stance_bodies():
    assert names(unwrapped("Walker2d-v5").model, stance_bodies(...)) == ["foot", "foot_left"]
    assert stance_bodies(unwrapped("Ant-v5").model) == [4, 7, 10, 13]

def test_weld_jacobian_planar_square():
    # 3 weld rows, 3 root dofs -> J_root is square and invertible at qpos0
    ...assert weld_jacobian(m, d, foot).shape == (3, m.nv); assert cond(J[:, root_dofs]) < 1e6

def test_root_velocity_map_hand_check_hopper():
    # Hopper at qpos0 stands straight up. Welding the foot and turning only foot_joint at ω swings the torso origin
    # about the foot joint axis, so ‖v‖ = ω · r, where r = the distance from the foot joint anchor to the torso
    # origin, from data.xanchor / data.xpos.
    G = root_velocity_map(m, d, foot)
    r = norm(d.xpos[torso][[0, 2]] - d.xanchor[foot_joint][[0, 2]])
    assert norm(G[:, col_of(foot_joint)]) == pytest.approx(r, rel=1e-6)

def test_root_velocity_map_satisfies_weld():
    # For random chain speeds, the full qvel [G q̇; q̇] leaves the welded foot's constrained velocity at zero.
    assert allclose(weld_jacobian(m, d, foot) @ qvel_from(G, qdot), 0, atol=1e-9)

def test_projected_dynamics_respects_weld():
    A = projected_inverse_mass(m, d, foot)
    assert allclose(weld_jacobian(m, d, foot) @ A, 0, atol=1e-8)

def test_speed_norm_rotation_invariant():
    # Rotating the root (rooty = 0.3 on planar models, a yaw quaternion on Ant) leaves ‖G‖ column norms and
    # ‖A_lin · B · τ‖ unchanged.
```

- [ ] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_analytic_stance.py -q`.

- [ ] **Step 3: Implement `stance.py`.** Use `mujoco.mj_jacBody(m, d, jacp, jacr, body)` and `mujoco.mj_fullM`.
  Root dofs come from `m.jnt_bodyid == 1`. The chain walks `m.body_parentid` from `body` to 1, collecting the
  `m.body_jntadr`/`m.jnt_dofadr` dofs. If an env's torso is not body 1, or a stance chain's joints are not all
  hinges, raise `ValueError` with a stop-and-report message.

- [ ] **Step 4: Run them to see them pass.** Run `uv run pytest tests/test_analytic_stance.py -q` and the full
  suite.

- [ ] **Step 5: Commit** `feat(analytic): welded-stance kinematics and projected inverse mass`

---

### Task 3: Grid max with convergence and the forward bound

**Files:**
- Modify: `src/darb/analytic/bounds.py`
- Test: `tests/test_analytic_bounds.py`

**Interfaces:**
- Consumes: Task 1 (`joint_speed_ceilings`, `torque_limits`, `TermBound`), Task 2 (all of `stance`).
- Produces:
  - `@dataclass(frozen=True) GridSpec(start: int = 9, cap: int = 65, rel_tol: float = 0.01)`. Points per joint
    go `start, 2·start−1, …` (nested grids, so the max is non-decreasing) up to `cap`.
  - `@dataclass(frozen=True) GridResult(value: float, argmax: dict[int, float], points: int, history: tuple[float, ...])`.
  - `grid_max(fn: Callable[[dict[int, float]], float], ranges: Mapping[int, tuple[float, float]], spec: GridSpec) -> GridResult`
    stops when the relative change between consecutive refinements is ≤ `rel_tol`. It raises
    `GridNotConvergedError(ValueError)` if the cap is reached first. Joints with an unlimited range use `[−π, π]`.
  - `forward_bound(u: Any, spec: GridSpec = GridSpec()) -> TermBound` with these quantities:
    - `v_max = max_feet max_grid Σ_j ‖G[:, j]‖ · q̇max_j`.
    - Range `(−v_max, v_max)`, `range_labels=("assumption", "grid max")`, `range_kind="dynamics"`.
    - `max_abs_df = max_feet max_grid max_{a ∈ box vertices} ‖(A · B · diag(τmax) · a)[root_linear]‖ · u.dt`,
      with `df_labels=("assumption", "grid max")`.
    - The vertices are all `2^nu` sign corners of the ctrl box. Taking the max of a convex norm at a vertex is
      exact. With `nu ≤ 8` that is 256 corners.
    - `notes` lists the per-foot results, the grid points, and the stated assumptions: welded foot, springs,
      gravity and coupling ignored, non-chain joints at `qpos0`, speed norm ≥ |v_x|, and impacts excluded.

- [ ] **Step 1: Write the failing tests**

```python
def test_grid_max_converges_on_smooth_fn():
    r = grid_max(lambda q: -(q[0] - 0.3) ** 2, {0: (-1.0, 1.0)}, GridSpec())
    assert r.value == pytest.approx(0.0, abs=1e-3) and r.history == tuple(sorted(r.history))

def test_grid_max_raises_when_cap_hit():
    with pytest.raises(GridNotConvergedError):
        grid_max(spiky_fn, {0: (-1.0, 1.0)}, GridSpec(start=3, cap=5, rel_tol=1e-9))

def test_forward_bound_hopper_labels_and_sign():
    b = forward_bound(unwrapped("Hopper-v5"))
    assert b.range_min == -b.range_max and b.range_max > 0 and b.max_abs_df > 0
    assert b.range_labels == ("assumption", "grid max") and b.range_kind == "dynamics"

def test_forward_range_reads_model():
    u = unwrapped("Hopper-v5"); base = forward_bound(u).range_max
    u.model.dof_damping[3:6] *= 2
    assert forward_bound(u).range_max == pytest.approx(base / 2, rel=1e-6)  # v_max is linear in 1/damping

def test_forward_df_scales_with_dt():
    # max_abs_df is per env step: doubling frame_skip doubles it.
    assert forward_bound(unwrapped("Hopper-v5", frame_skip=8)).max_abs_df == pytest.approx(
        2 * forward_bound(unwrapped("Hopper-v5")).max_abs_df, rel=1e-6)
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `grid_max` and `forward_bound`.**
- [ ] **Step 4: Run the tests and the full suite. Also run `forward_bound` once per task and paste the four values
  and grid point counts into the report.** This is a quick smoke run, a few seconds each. If any task raises a
  stop-and-report error, stop and report.
- [ ] **Step 5: Commit** `feat(analytic): grid max and forward-velocity bound`

---

### Task 4: Action-driven contact bound (Ant)

**Files:**
- Modify: `src/darb/analytic/bounds.py`
- Test: `tests/test_analytic_bounds.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`contact_range`, `stance`, `grid_max`).
- Produces:
  - `clip_square_change(d: float, clip: float) -> float` gives the max of `|clip(F′)² − clip(F)²|` over
    `|F′ − F| ≤ d`, with clip range `[−clip, clip]`. With `e = min(d, clip)`, the value is `2·e·clip − e²`.
    - Derivation for the docstring: the change is largest when both F and F′ are on one side and F′ lands at the
      clip, so `clip² − (clip − e)²`. Crossing zero only helps if `d > clip`, and then the value is capped at
      `clip²`.
  - `foot_wrench_sensitivity(model, data, body: int) -> np.ndarray`, 6×nu. For a unit actuator torque, it gives
    the change in that body's `cfrc_ext` row when the body is welded alone.
    - The weld constraint wrench is `λ = −(JM⁻¹Jᵀ)⁻¹ J M⁻¹ B`.
    - It is expressed in `cfrc_ext`'s com-based convention: a 6-vector `[torque; force]` about
      `data.subtree_com[model.body_rootid[body]]` in world orientation.
    - For free-root models, use the full 6-row weld.
  - `contact_bound(u: Any, spec: GridSpec = GridSpec()) -> TermBound`:
    - The range comes from `contact_range`, with `range_labels=("closed form",)` and `range_kind="dynamics"`.
    - `ΔF_max,e = max_grid Σ_i |S[e, i]| · τmax_i` per entry `e` of each foot.
    - `max_abs_df = Σ_feet Σ_e clip_square_change(ΔF_max,e, clip)`, with `df_labels=("assumption", "grid max")`.
    - `notes` gives the per-foot `ΔF_max` values and states the assumptions: the four feet each welded alone with
      their changes summed, and torso or thigh contact excluded as crash contact.
    - Contact force bodies are `stance_bodies`. If an asymmetric `contact_force_range` is set, use
      `clip = max(|lo|, |hi|)` and note that this is conservative.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("d,expected", [(0.0, 0.0), (0.5, 0.75), (1.0, 1.0), (3.0, 1.0)])
def test_clip_square_change(d, expected):
    assert clip_square_change(d, 1.0) == pytest.approx(expected)

def test_constraint_wrench_matches_cfrc_ext():
    # The convention check: settle Ant with exactly one foot touching the floor, then convert the MuJoCo contact
    # force on that foot (mj_contactForce, rotated to world) to the com-based convention. The result must match
    # data.cfrc_ext[foot] (after mj_rnePostConstraint) to 1e-6 relative.

def test_contact_bound_ant():
    b = contact_bound(unwrapped("Ant-v5"))
    assert (b.range_min, b.range_max) == (-78.0, 0.0)
    assert 0 < b.max_abs_df <= 24.0  # 4 feet × 6 entries × at most clip² = 1
    assert b.df_labels == ("assumption", "grid max")

def test_contact_bound_reads_model():
    assert contact_bound(unwrapped("Ant-v5", contact_force_range=(-2.0, 2.0))).range_min == -312.0
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement it.** The conversion helper used by `test_constraint_wrench_matches_cfrc_ext` must be the
  same function `foot_wrench_sensitivity` uses to shift a wrench into the com-based frame, so the test checks the
  real code path. If the convention test cannot be made to pass, stop and report: the action-driven contact bound
  cannot be derived reliably.
- [ ] **Step 4: Run the tests and the full suite. Paste the Ant `contact_bound` result and the per-foot `ΔF_max`
  values into the report.**
- [ ] **Step 5: Commit** `feat(analytic): action-driven contact bound for Ant`

---

### Task 5: Numerical tightness estimator

**Files:**
- Create: `src/darb/analytic/tightness.py`
- Test: `tests/test_analytic_tightness.py`

**Interfaces:**
- Consumes: `model.unwrapped`, the stage-1 `ComponentRewardWrapper`/`mujoco_components`. f values must use the
  same definitions as the reward. Read them from `info` through the wrapper, so this code does not re-implement
  the reward.
- Produces:
  - `sample_states(env_id: str, n_states: int, seed: int, warmup: int = 20, every: int = 5) -> list[tuple[np.ndarray, np.ndarray]]`
    returns `(qpos, qvel)` pairs.
    - Run random-action rollouts from seeded resets: `seed + episode` for the reset, and a numpy Generator seeded
      with `seed` for the actions.
    - Skip the first `warmup` steps of each episode, then keep every `every`-th state. Restart on termination.
    - Deterministic for a given seed.
  - `action_driven_df(env_id: str, states, components: Sequence[str]) -> dict[str, float]` gives, per component,
    the max over states and over all `2^nu` action-box vertices of `|f_c(s, a) − f_c(s, 0)|`.
    - Each evaluation restores `(qpos, qvel)` with `set_state`, then takes one env step. To make the state's
      "previous" f well-defined, it does not use the previous step's f; it compares the two one-step outcomes
      from the same state.
  - `observed_f_range(env_id, states, components) -> dict[str, tuple[float, float]]` gives the min and max of f
    over the zero-action one-step outcomes and the vertex outcomes.
  - `numerical_estimates(env_id: str, n_states: int, seed: int) -> dict[str, dict[str, float]]` returns
    `{component: {"max_abs_df": ..., "range_min": ..., "range_max": ...}}` for the dense components.

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_states_deterministic():
    a = sample_states("Hopper-v5", 20, seed=0); b = sample_states("Hopper-v5", 20, seed=0)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))

def test_ctrl_numerical_equals_closed_form():
    # f_ctrl depends only on the action, so the vertex-vs-zero change is exactly Σ a_max² = n.
    est = action_driven_df("Hopper-v5", sample_states("Hopper-v5", 5, seed=0), ["ctrl"])
    assert est["ctrl"] == pytest.approx(3.0)

def test_zero_action_change_is_zero():
    # Sanity: the estimator's f(s,0) − f(s,0) is 0, so restoring state is exact (no leakage between evaluations).
```

- [ ] **Step 2: Run them to see them fail.** **Step 3: Implement.** **Step 4: Run them to see them pass.**
- [ ] **Step 5: Commit** `feat(analytic): numerical one-step tightness estimator`

---

### Task 6: Study runner, config and committed results

**Files:**
- Create: `studies/analytic_gradients/config.yaml`, `studies/analytic_gradients/run.py`,
  `studies/analytic_gradients/results/` (generated)
- Test: `tests/test_analytic_study.py`

**Interfaces:**
- Consumes:
  - `bounds.ctrl_bound`, `forward_bound`, `contact_bound`, and `tightness.numerical_estimates`.
  - `darb.balancing.calculate_weights`, `calculate_c_gain`, `calculate_gain`, and
    `darb.study.darb_arm_weights`.
  - `darb.provenance.write_table`.
  - `studies/env_selection/results/gradient_stats.csv` (stage-1 probe values), from rows with
    `policy == "trained"`, `variant == "exclude_sparse_event_steps"`, dense components. The probe max uses the
    seed-mean of `max`, and the probe range uses the seed-mean of `observed_range`.
- Produces:
  - `config.yaml` with `tasks` (the four ids), `grid: {start: 9, cap: 65, rel_tol: 0.01}`,
    `tightness: {n_states: 2000, seed: 0}`, `probe_stats: studies/env_selection/results/gradient_stats.csv`, and
    `results_dir: studies/analytic_gradients/results`.
  - `analytic_arm(bounds: Mapping[str, TermBound], k_gym: Mapping[str, float]) -> list[dict]` in `run.py`, with
    one row per dense component. Columns: `task, component, range_min, range_max, range_kind, range_labels,
    max_abs_df, df_labels, w, k_c, K, k, raw_weight, k_gym, notes`.
    - `w` comes from `calculate_weights({c: (min, max)}, {c: max_abs_df}, del_t=1.0)`.
    - `K = Σ k_gym·span`.
    - `raw_weight` comes from `darb_arm_weights`.
  - Commands `bounds` (writes `analytic_bounds.csv`), `tightness` (writes `tightness.csv`) and `all`.
  - `tightness.csv` has columns `task, component, source ∈ {bound, numerical, probe}, range_min, range_max,
    max_abs_df, w, k_c, ratio_df_vs_bound, ratio_span_vs_bound`. `w` and `k_c` are recomputed per source over the
    task's dense terms, so readers can see whether looseness reorders `k_c`.
  - The runner prints a `REORDER` warning when the bound's `k_c` ordering differs from both the numerical and probe
    orderings. That is a stop-and-report point for the controller.

- [ ] **Step 1: Write the failing tests**

```python
def test_analytic_weights_use_per_step_df():
    rows = analytic_arm({"forward": tb("forward", -10, 10, 2.0), "ctrl": tb("ctrl", -3, 0, 3.0)},
                        {"forward": 1.0, "ctrl": 1e-3})
    w = {r["component"]: r["w"] for r in rows}
    assert w == pytest.approx({"forward": 0.1, "ctrl": 1.0})  # max_abs_df / span, no 1/dt

def test_analytic_arm_K_matches_default_scale():
    rows = analytic_arm(...same...)
    assert rows[0]["K"] == pytest.approx(1.0 * 20 + 1e-3 * 3)
    assert sum(r["raw_weight"] * (r["range_max"] - r["range_min"]) for r in rows) == pytest.approx(rows[0]["K"])

def test_survive_excluded():
    # Hopper's analytic rows contain only forward and ctrl.
```

- [ ] **Step 2: Run them to see them fail.** **Step 3: Implement `run.py` and `config.yaml`**, following
  `studies/env_selection/run.py`'s argparse and `write_table` conventions.
- [ ] **Step 4: Run the tests and the full suite.**
- [ ] **Step 5: Review gate.** The implementer stops here and reports. The controller runs the task review before
  any study compute. Expected cost is a few minutes: the grids plus 2000 states × up to 256 vertices on Ant.
- [ ] **Step 6: After the review passes, the controller has the implementer run**
  `uv run python studies/analytic_gradients/run.py all --config studies/analytic_gradients/config.yaml`. It then
  commits `results/*.csv` and `*.meta.json`, which must have `git_dirty: false`. Any `REORDER` warning or
  stop-and-report error goes to the author before Task 7.
- [ ] **Step 7: Commit** `feat(study): analytic-gradient study runner and results`

---

### Task 7: Derivation document with machine-checked citations, and project memory

**Files:**
- Create: `docs/analytic_gradients.md`, `docs/analytic_gradients_sources.yaml`
- Test: `tests/test_analytic_doc.py`
- Modify: `docs/project_notes/issues.md`, `docs/project_notes/key_facts.md`

**Interfaces:**
- Consumes: the committed `analytic_bounds.csv`, `tightness.csv`, and the code from Tasks 1–5.
- Produces:
  - `analytic_gradients_sources.yaml`: a list of `{id, package: gymnasium|mujoco-xml, path, line, snippet, url}`.
    - `path` is relative to the installed `gymnasium` package dir; XML assets are under `envs/mujoco/assets/`.
    - `url` is a permalink at `v1.4.0` with `#L<line>`.
    - Cover at least these:
      - each env's x-velocity line (e.g. `hopper_v5.py:287`) and frame_skip default;
      - each XML's timestep, joint damping/armature defaults, motor gear and ctrlrange lines;
      - HalfCheetah stiffness;
      - Ant `contact_force_range` default and the `contact_forces`/`contact_cost` lines;
      - each env's `control_cost` line.
  - `docs/analytic_gradients.md`, in this order:
    1. The versions line.
    2. Assumptions: welded foot, declared-limit extremes, action-driven Δf, the dynamics/task range rule, the grid
       rule, the speed-norm and non-chain-joint rulings, and the contact summing rule.
    3. Per task: the stance chains; each term's derivation with labels, range kind and source ids; the final
       values matching `analytic_bounds.csv`; and the tightness table from `tightness.csv`.
    4. A closing "What a reviewer can check by hand" list.
  - Each citation in the doc is written `[src:<id>]` and links to the url.

- [ ] **Step 1: Write the failing test**

```python
def test_every_source_snippet_is_at_its_line():
    for s in yaml.safe_load(SOURCES.read_text()):
        line = (GYM_DIR / s["path"]).read_text().splitlines()[s["line"] - 1]
        assert s["snippet"] in line, s["id"]
        assert "/v1.4.0/" in s["url"] and s["url"].endswith(f"#L{s['line']}")

def test_doc_cites_only_known_sources():
    ids = {s["id"] for s in yaml.safe_load(SOURCES.read_text())}
    cited = set(re.findall(r"\[src:([\w.-]+)\]", DOC.read_text()))
    assert cited and cited <= ids

def test_doc_values_match_results():
    # Every analytic_bounds.csv (task, component, max_abs_df, range_max) value appears in the doc, to 4
    # significant figures.
```

- [ ] **Step 2: Run it to see it fail.** **Step 3: Write the YAML and the document.**
- [ ] **Step 4: Run the tests and the full suite, plus ruff and ty.**
- [ ] **Step 5: Update project memory.**
  - `issues.md`: mark STAGE2-001 done with links to the doc and results.
  - `key_facts.md`: add the analytic-gradient study command and the results path.
- [ ] **Step 6: Commit** `docs: analytic gradient derivations with checked citations`
