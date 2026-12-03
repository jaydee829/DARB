# Soft stops and healthy pitch window Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the joint speed ceiling sound under MuJoCo's soft joint stops, add the healthy pitch-window cap to
the planar forward range, validate both against rollouts, regenerate, and update the doc.

**Architecture:** A new module `src/darb/analytic/softstop.py` holds the 1-D constraint-space stop model and the
cycle fixed point; `joint_speed_limits` uses it. `forward_bound` gains the pitch window for healthy-terminated planar
models. Slow rollout tests in `tests/test_analytic_validation.py` check every ceiling.

**Tech Stack:** Python, MuJoCo 4.1.0, Gymnasium 1.4.0, numpy, scipy only if already a dependency (check
`pyproject.toml`; otherwise numpy root-finding/bisection), pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-03-soft-stop-and-pitch-window-design.md`

## Global Constraints

- In-limit dynamics: `r̈ = (1 − d)·u + d·(−b·ṙ − k·r)`, `u ∈ [−α, α]`, with `b = 2/(dmax·timeconst)`,
  `k = d(r)/(dmax²·timeconst²·dampratio²)` from MuJoCo's soft-constraint model (`solref` positive form; `solimp`
  `(dmin, dmax, width, midpoint, power)`; `timeconst` clamped to `≥ 2·timestep` unless `refsafe` is disabled), as in
  https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters (eq. 2) and the computation chapter's
  reference acceleration `aref = −b·(Jv) − k·r` with constrained acceleration `(1 − d)·a0 + d·aref`; cite both in the doc. Negative (direct) `solref`
  → raise `UnboundedBoundError`-style error ("unsupported solref form").
- Worst-case exit: bang-bang `u` with at most one switch; search the switch time. Integrate with the model's
  integrator semantics at `model.opt.timestep` (discrete map), not only the continuous ODE.
- Ceiling = `min(terminal, v*)`, `v*` the cycle fixed point `v² = g(v)² + 2·α·θ` (largest stable fixed point from
  `v_0 = √(2αθ)` upward); no fixed point → raise, never return a fitted value.
- Pitch window only when `terminate_when_unhealthy` and `healthy_angle_range` exist; `W = hi − lo`;
  `α_pitch` over welded modes and flight, configurations on the forward-rate domain, including joint-limit
  constraint forces bounded by the soft-stop model's max constraint acceleration; forward range =
  `v_max + max|Δf|` on terminating tasks.
- Validation tests never set values. If they fail, stop and report (fallback rulings are the author's; see spec).
- Grid rule `GridSpec(9, 65, 0.01)` and the `combine_mode_maxima` ruling unchanged; labels kept; clean
  provenance; code review before regeneration; no CoRL; don't push.

## Review Focus

1. Joint with `solimp` width ≪ penetration (all four envs): `d = dmax` region dominates — Task 1 test pins `d(r)`.
2. Pumping (exit faster than entry): fixed point must be the stable one or raise — Task 1 test with a synthetic
   undamped stop (dampratio → small) raises.
3. HalfCheetah's soft `solimplimit` (0, 0.8, 0.03): ceiling still damping-bound — Task 1 test.
4. Pitch window on Ant/HalfCheetah: not applied — Task 2 test.
5. Rollout speeds above ceilings on any task — Task 1/2 slow validation tests.

---

### Task 1: soft-stop ceiling + joint-speed validation

**Files:** Create `src/darb/analytic/softstop.py`, `tests/test_analytic_softstop.py`,
`tests/test_analytic_validation.py`; modify `src/darb/analytic/bounds.py` (`joint_speed_limits`,
`JointSpeedLimit` gains `soft_stop: float` = v*), `tests/test_analytic_bounds.py`.

**Interfaces (produces):**
```python
@dataclass(frozen=True)
class StopModel:
    b: float; k_of_r: Callable[[float], float]; d_of_r: Callable[[float], float]; timestep: float; integrator: str
def stop_model(model: MjModel, dof: int) -> StopModel: ...
def exit_speed(stop: StopModel, alpha: float, v_in: float) -> tuple[float, float]:  # (max exit speed, max penetration)
def cycle_speed(stop: StopModel, alpha: float, travel: float) -> float:  # v*, raises SoftStopError if none
```

- [ ] **Step 1: Validation test first (RED on Ant).** `tests/test_analytic_validation.py`, `@pytest.mark.slow`,
  parametrized over the four tasks: seeded bang-bang rollouts (actions ±1 held 1, 3, 5, 10 steps; 20 episodes each,
  stop at termination), track `|qvel|` of actuated dofs at every physics substep; assert `≤ ceiling` from
  `joint_speed_limits(u)` (default GridSpec). Expect Ant to FAIL (21.07 vs 14.58).
- [ ] **Step 2: Unit tests.** `stop_model` reads `jnt_solref`/`jnt_solimp` (change them → `b`, `k` change as the
  formulas say); `exit_speed` with `alpha=0` and critically damped stop returns ≤ entry speed; `exit_speed` is
  ≥ the one-switch value found by a dense brute-force switch grid (≤ 0.5% short); `cycle_speed` raises on a stop
  with `dampratio = 0.05`; `cycle_speed ≥ √(2αθ)`; HalfCheetah `joint_speed_limits` still all `binding == "damping"`.
- [ ] **Step 3: Implement** `softstop.py`; `joint_speed_limits` sets `reach = cycle_speed(...)` (keep the rigid
  `√(2αθ)` in notes for comparison) and `binding = "travel"` iff reach < terminal.
- [ ] **Step 4: Run** unit tests, then the slow validation test. Joint speeds must now pass on all four tasks.
  If Ant still fails, or the derivation needed a constant not read from the model: STOP, report
  BLOCKED with the numbers (controller applies the spec's fallback).
- [ ] **Step 5: Commit** `feat(analytic): soft-stop joint speed ceiling with rollout validation`.

### Task 2: pitch window

**Files:** modify `src/darb/analytic/bounds.py` (`forward_bound`), `tests/test_analytic_bounds.py`,
`tests/test_analytic_validation.py`.

**Interfaces (produces):** `forward_bound` notes gain `pitch window W, alpha_pitch, w_max` lines; range =
`v_max + max|Δf|` with both parts in notes when the window applies.

- [ ] **Step 1: Tests.** Hopper COARSE `range_max` < the no-window value and `range_max ==
  v_max_window + max_abs_df` (from notes or a helper); Ant and HalfCheetah notes contain no pitch window; slow
  validation: torso pitch rate ≤ `w_max` while healthy and `|x_velocity| ≤ range_max` on all tasks.
- [ ] **Step 2: Implement.** `α_pitch` via the Task-1 `_mode_search` pattern on the pitch row (add the
  joint-limit constraint-force term bounded by the stop model's max constraint acceleration over the cycle);
  `v_max` by vertex enumeration of box ∩ slab (`c` = pitch row of `WeldedStance.root_map`).
- [ ] **Step 3: Run** unit + slow validation. If pitch-rate validation fails: STOP, report (spec fallback: drop
  the window).
- [ ] **Step 4: Commit** `feat(analytic): healthy pitch window on the planar forward range`.

### Task 3: carry-over fixes

**Files:** `src/darb/analytic/bounds.py` (`forward_bound` Raises docstring → names `combine_mode_maxima`),
`tests/test_analytic_bounds.py` (`test_ceiling_scales_with_sqrt_travel`: compare `reach/√(2·accel)` ratios so √
scaling is actually tested, or rename), `studies/analytic_gradients/run.py` (`cmd_tightness` docstring ≤ 120 chars).
- [ ] Fix, run `uv run pytest -q`, ruff, ty; commit `chore(analytic): review carry-overs`.

### Task 4: review gate and regeneration (controller)

- [ ] Review Tasks 1–3 before compute; then `uv run python studies/analytic_gradients/run.py all --config
  studies/analytic_gradients/config.yaml` on a clean tree; check sidecars clean, all grids converged; commit
  `results(analytic): regenerate with soft stops and pitch window`.

### Task 5: doc, ADR-017, issues

**Files:** `docs/analytic_gradients.md`, `docs/analytic_gradients_sources.yaml` (MuJoCo soft-constraint doc
citation, env `healthy_angle_range` lines), `docs/project_notes/decisions.md`, `docs/project_notes/issues.md`,
`tests/test_analytic_doc.py`.
- [ ] Rewrite assumption 2 (soft-stop model, its parameters per task, `v*` vs rigid reach, the decomposition
  that motivated it); new assumption for the pitch window and the terminal-step `+ max|Δf|`; remove the
  "conservative" claim; describe the validation tests and their margins; regenerate tables from CSVs.
- [ ] ADR-017 (2026-12-03): soft-stop ceiling and pitch window, revising ADR-016; note the fallback if used.
- [ ] Issues entry with links. Run `uv run pytest -q`, ruff; commit `docs(analytic): soft stops, pitch window, ADR-017`.
