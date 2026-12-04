# Spring/gravity terminal ceiling and healthy pitch window Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Revised 2026-12-04** after Task 1's first attempt (soft-stop model) came back blocked. The spec's "Revision"
section holds the author rulings this plan implements. Commit `6a39bc3` (the RED rollout validation test) stays.

**Goal:** Make the joint terminal ceiling a bound by counting springs and gravity, keep the rigid-stop travel
reach with its known Ant violations stated, add the healthy pitch window to the planar forward range, validate
against rollouts, regenerate, and update the doc.

**Architecture:** `darb.analytic.model` gains closed-form spring and gravity torque bounds that feed
`joint_speed_ceilings`; `joint_speed_limits` is otherwise unchanged. `forward_bound` gains the pitch window for
healthy-terminated planar models. Slow rollout tests in `tests/test_analytic_validation.py` check every ceiling.

**Tech Stack:** Python, MuJoCo 4.1.0, Gymnasium 1.4.0, numpy, pytest, uv (no scipy).

**Spec:** `docs/superpowers/specs/2026-12-03-soft-stop-and-pitch-window-design.md` (read its Revision section
first; it supersedes the spec's goal 1 and fallback).

## Global Constraints

- Terminal ceiling per actuated dof: `terminal_j = (gear_j·max|ctrlrange_j| + spring_j + gravity_j) / damping_j`.
  - `spring_j = jnt_stiffness_j · max(|lo − qpos_spring_j|, |hi − qpos_spring_j|)` over `jnt_range`; an unlimited
    joint with stiffness > 0 raises `UnboundedBoundError`; stiffness 0 gives 0.
  - `gravity_j = |g| · Σ_{b in subtree(j)} mass_b · ρ_b`, where `ρ_b` is the length of the kinematic path from the
    joint anchor (`xanchor` frame: the joint's `jnt_pos` in its body) to `b`'s COM, summed along the tree (the
    `|jnt_pos|`-adjusted `body_pos` offsets of each body on the path below j's body, plus `|body_ipos_b|`). By the
    triangle inequality it bounds the gravity torque about the joint axis in every configuration and root
    orientation. Label `closed form`.
  - Inertial coupling and constraint forces (contact, weld, joint limits) stay out of the terminal speed: stated
    assumption, checked by the rollouts.
- Travel reach `√(2αθ)` and its rigid-stop assumption unchanged (no soft-stop module). The notes and doc state the
  known Ant violations: the reset transient (Ant's `init_qpos` ankles at 0° lie outside their ±[30°, 70°] ranges;
  ~21 rad/s expulsion, excluded because no action causes it, author 2026-12-04) and the steady-state soft-stop
  excess (ankle ≤ 15.18 rad/s against 14.58).
- Pitch window only when `terminate_when_unhealthy` and `healthy_angle_range` exist; `W = hi − lo`;
  `w_max = √(2·α_pitch·W)`; `α_pitch` over welded modes and flight on the forward-rate domain, with joint-limit
  constraint forces left out (rigid-stop assumption, stated); `v_max` = max over configurations of the vertex max of
  `‖G·q̇‖` over the box `|q̇_j| ≤ ceiling_j` ∩ slab `|c·q̇| ≤ w_max` (`c` = pitch row of the welded root map);
  forward range = `v_max + max|Δf|` on terminating tasks.
- Validation tests never set values. Every task passes except Ant's joint-speed check, which is
  `xfail(strict=True)` with the known violations in its reason. Any other failure: stop and report.
- Grid rule `GridSpec(9, 65, 0.01)` and the `combine_mode_maxima` ruling unchanged; labels kept; clean
  provenance; code review before regeneration; no CoRL; don't push.

## Review Focus

1. Gravity lever on a joint whose anchor is offset in its body (`jnt_pos ≠ 0`): `ρ_b` must start at the anchor —
   Task 1 test compares against sampled `qfrc_bias` over random configurations and root orientations.
2. Spring reference not at the range centre (`qpos_spring` from `qpos0`/`springref`): Task 1 test changes `springref`.
3. Ant hips also exceed their rigid ceiling slightly (≈18.2 against 17.90): the xfail reason and the doc must name
   hips and ankles with their sizes.
4. Pitch window on Ant/HalfCheetah: not applied — Task 2 test.
5. Rollout speeds above ceilings on any non-Ant task — Task 1/2 slow validation tests.

---

### Task 1: spring and gravity in the terminal ceiling

**Files:** modify `src/darb/analytic/model.py`, `src/darb/analytic/bounds.py` (`joint_speed_limits` notes and the
ceiling assumption text), `tests/test_analytic_model.py`, `tests/test_analytic_bounds.py`,
`tests/test_analytic_validation.py`.

**Interfaces (produces):**
```python
@dataclass(frozen=True)
class TerminalTorque:
    actuator: float; spring: float; gravity: float   # N·m bounds about the joint axis
def terminal_torques(model: MjModel) -> dict[int, TerminalTorque]: ...   # actuated dofs
def joint_speed_ceilings(model: MjModel) -> dict[int, float]: ...      # (actuator + spring + gravity) / damping
```

- [ ] **Step 1: Tests.**
  - HalfCheetah `terminal_torques`: `spring` = 252.0, 141.3, 94.2, 180.0, 144.0, 30.0 for dofs 3–8 (rel 1e-3);
    Hopper and Ant `spring == 0`.
  - Changing a joint's `qpos_spring` (springref) changes its `spring` as the formula says.
  - `gravity` ≥ the max `|qfrc_bias_j|` at `qvel = 0` over 2000 seeded random leg configurations within range and
    random root orientations (planar: rooty in [−π, π]; Ant: random unit quaternion), on all four tasks; and
    `gravity` ≤ 3× that sampled max (guards against a wildly loose lever).
  - Unlimited joint with stiffness > 0 raises `UnboundedBoundError`.
  - Update the existing `joint_speed_ceilings` expectations to the new formula.
  - Validation: Ant joint-speed check marked via `request.applymarker(pytest.mark.xfail(strict=True, reason=...))`
    inside `test_joint_speed_within_ceiling`, so other Ant tests are unaffected. The reason names the reset
    transient (ankles start ~30° outside their range) and the steady-state soft-stop excess (ankles ≤ 15.18 vs
    14.58, hips ≈ 18.2 vs 17.90).
- [ ] **Step 2: Implement** `TerminalTorque`, `terminal_torques`, the new `joint_speed_ceilings`; update the
  docstrings (springs and gravity now in; coupling and constraint forces out) and the ceiling assumption text in
  `_FORWARD_ASSUMPTIONS`, including the Ant violations. `joint_speed_limits` notes gain one line per dof with the
  three torque parts.
- [ ] **Step 3: Run** unit tests, ruff, ty, then `uv run pytest -m slow tests/test_analytic_validation.py -q`:
  Hopper, Walker2d, HalfCheetah pass; Ant xfails. Anything else: STOP, report BLOCKED with the numbers.
- [ ] **Step 4: Commit** `feat(analytic): spring and gravity torques in the terminal joint ceiling`.

### Task 2: pitch window

**Files:** modify `src/darb/analytic/bounds.py` (`forward_bound`), `tests/test_analytic_bounds.py`,
`tests/test_analytic_validation.py`.

**Interfaces (produces):** `forward_bound` notes gain `pitch window W, alpha_pitch, w_max` lines; range =
`v_max + max|Δf|` with both parts in notes when the window applies.

- [ ] **Step 1: Tests.** Hopper COARSE `range_max` < the no-window value and `range_max ==
  v_max_window + max_abs_df` (from notes or a helper); Ant and HalfCheetah notes contain no pitch window; slow
  validation: torso pitch rate ≤ `w_max` while healthy (Hopper, Walker2d) and `|x_velocity| ≤ range_max` on all
  four tasks.
- [ ] **Step 2: Implement.** `α_pitch` via the `_mode_search` pattern on the pitch row (joint-limit constraint
  forces left out, stated); `v_max` by vertex enumeration of box ∩ slab.
- [ ] **Step 3: Run** unit + slow validation. If pitch-rate validation fails: STOP, report (spec: drop the window).
- [ ] **Step 4: Commit** `feat(analytic): healthy pitch window on the planar forward range`.

### Task 3: carry-over fixes

**Files:** `src/darb/analytic/bounds.py` (`forward_bound` Raises docstring → names `combine_mode_maxima`),
`tests/test_analytic_bounds.py` (`test_ceiling_scales_with_sqrt_travel`: compare `reach/√(2·accel)` ratios so √
scaling is actually tested, or rename), `studies/analytic_gradients/run.py` (`cmd_tightness` docstring ≤ 120 chars).
- [ ] Fix, run `uv run pytest -q`, ruff, ty; commit `chore(analytic): review carry-overs`.

### Task 4: review gate and regeneration (controller)

- [ ] Review Tasks 1–3 before compute; then `uv run python studies/analytic_gradients/run.py all --config
  studies/analytic_gradients/config.yaml` on a clean tree; check sidecars clean, all grids converged; commit
  `results(analytic): regenerate with spring/gravity ceilings and pitch window`.

### Task 5: doc, ADR-017, issues

**Files:** `docs/analytic_gradients.md`, `docs/analytic_gradients_sources.yaml` (env `healthy_angle_range` lines,
MuJoCo joint `stiffness`/`springref` and gravity sources as needed), `docs/project_notes/decisions.md`,
`docs/project_notes/issues.md`, `tests/test_analytic_doc.py`.
- [ ] Rewrite assumption 2: terminal = (actuator + spring + gravity)/damping with per-task parts; rigid-stop reach
  as an assumption with the Ant violations and their sizes (reset transient excluded, and why; steady-state
  excess); the validation tests and their margins per task; remove the "conservative" claim; label Ant
  `α ≈ τ/armature` as an observation. New assumption for the pitch window and the terminal-step `+ max|Δf|`.
  HalfCheetah paragraph: stroke-energy integral considered (≈4% on one joint) and the measured-peak forward range
  (±73.3 m/s) showing the remaining looseness is gait-level. Regenerate tables from CSVs.
- [ ] ADR-017 (2026-12-04): spring/gravity terminal, rigid-stop fallback with stated violations, pitch window;
  revises ADR-013 and ADR-016; records the framing (analytic where dynamics allow, online DARB in stage-2 spec 4
  where not; every task compares analytic vs observed `k_c` and performance, with HalfCheetah expected to be
  the motivating example).
- [ ] Issues entry with links. Run `uv run pytest -q`, ruff; commit
  `docs(analytic): spring/gravity ceilings, pitch window, ADR-017`.
