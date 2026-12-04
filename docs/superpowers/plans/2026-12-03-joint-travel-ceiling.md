# Travel-limited joint speed ceilings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cap each actuated joint's speed ceiling by what it can reach across its own travel, so the forward
`v_max` reflects joint limits, then regenerate the spec-1 results and fix the doc's K presentation.

**Architecture:** A new `joint_speed_limits` in `src/darb/analytic/bounds.py` grids the largest joint
acceleration per dof over the same modes and domain as the forward rate (reusing `_mode_search`), and returns
`min(terminal, √(2·α·θ))` per dof. `forward_bound` passes those ceilings to `_StancePoint`. The study's
tightness rows drop `K`/`k`, and a dense-swing diagnostic table is added.

**Tech Stack:** Python, MuJoCo 4.1.0, Gymnasium 1.4.0, numpy, pandas, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-03-joint-travel-ceiling-design.md` (follow-on to
`docs/superpowers/specs/2026-12-02-analytic-gradients-design.md`).

## Global Constraints

- Ceiling per actuated dof: `q̇max_j = min(gear_j·|ctrl|max_j / damping_j, √(2·α_j·θ_j))`; `θ_j` = XML range
  width; unlimited joint → `θ = ∞` → terminal ceiling alone.
- `α_j` = max over modes (each welded foot via `WeldedStance`, and flight `A = M⁻¹`), configurations (the
  forward-rate domain: per foot chain grid × 3-point non-chain grid with top-3 refinement; flight 3-point all
  legs, refined over each chain) and ctrl-box sign vertices of `|(A · (B·τmax·a + qfrc_passive − qfrc_bias))_j|`
  with `qvel = 0`.
- `max|Δf|`, ctrl and contact bounds unchanged. Range kind stays `dynamics`; forward range labels stay
  `("assumption", "grid max")`.
- Grid rule unchanged: `GridSpec(9, 65, 0.01)`, two settled refinements ≤ 1%, raise at cap.
- ADR-014's `K = Σ k_gym·span` stays in the analytic arm (`analytic_bounds.csv` keeps `K`, `k`).
- Code review before the regeneration run (Task 3 step 4). Results sidecars must be clean (no untracked files
  under the repo; delete stray `results/` at the repo root if a test created one).
- No CoRL; don't push.

## Review Focus

1. Joint whose terminal ceiling is below its reach (HalfCheetah): ceiling must equal `gear/damping` exactly —
   Task 1 test `test_halfcheetah_ceilings_unchanged`.
2. Unlimited joint: travel infinite, no `nan`/overflow — Task 1 test `test_unlimited_joint_uses_terminal`.
3. Caching keyed wrongly so modes or configurations collide (wrong `α`) — Task 1 test
   `test_accel_covers_sampled_configurations_fast`.
4. Ceilings read the model, not hard-coded constants — Task 1 test `test_ceiling_scales_with_sqrt_travel`.
5. Doc values drifting from the regenerated CSVs — existing `test_doc_values_match_results`,
   `test_doc_tightness_matches_results` (Task 4).

---

### Task 1: `joint_speed_limits`

**Files:**
- Modify: `src/darb/analytic/bounds.py`
- Test: `tests/test_analytic_bounds.py`

**Interfaces:**
- Consumes: `_mode_search`, `_joint_range`, `grid_max`, `GridSpec`, `WeldedStance`, `inverse_mass`,
  `actuation_matrix`, `torque_limits`, `joint_speed_ceilings` (terminal), `stance_bodies`, `chain_dofs`,
  `leg_dofs`, `set_configuration`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class JointSpeedLimit:
      dof: int
      terminal: float      # gear*|ctrl|max/damping
      accel: float         # alpha_j, rad/s^2
      travel: float        # theta_j, rad (inf if unlimited)
      reach: float         # sqrt(2*accel*travel) (inf if unlimited)
      ceiling: float       # min(terminal, reach)
      binding: str         # "damping" or "travel"

  def joint_speed_limits(u: Any, spec: GridSpec = GridSpec()) -> dict[int, JointSpeedLimit]: ...
  def joint_accel(model: MjModel, data: MjData, body: int | None) -> np.ndarray:
      """Per actuated dof, max over ctrl vertices of |(A(B*tau*a + qfrc_passive - qfrc_bias))_j| at the
      current configuration with qvel = 0 (order of actuated_dofs)."""
  ```

- [ ] **Step 1: Write the failing tests**

```python
def test_halfcheetah_ceilings_unchanged():
    lim = joint_speed_limits(unwrapped("HalfCheetah-v5"), COARSE)
    term = joint_speed_ceilings(unwrapped("HalfCheetah-v5").model)
    assert {d: l.ceiling for d, l in lim.items()} == pytest.approx(term)
    assert all(l.binding == "damping" for l in lim.values())

def test_ant_ceilings_travel_bound():
    lim = joint_speed_limits(unwrapped("Ant-v5"), COARSE)
    assert all(l.binding == "travel" for l in lim.values())
    assert all(10.0 < l.ceiling < 25.0 for l in lim.values())
    for l in lim.values():
        assert l.ceiling == pytest.approx(math.sqrt(2 * l.accel * l.travel))

def test_ceiling_scales_with_sqrt_travel():
    u = unwrapped("Ant-v5")
    base = joint_speed_limits(u, COARSE)
    j = u.model.dof_jntid[6]
    lo, hi = u.model.jnt_range[j]
    mid = 0.5 * (lo + hi)
    u.model.jnt_range[j] = (mid - (hi - lo) / 8, mid + (hi - lo) / 8)  # quarter travel
    new = joint_speed_limits(u, COARSE)
    assert new[6].travel == pytest.approx(base[6].travel / 4)
    assert new[6].reach == pytest.approx(math.sqrt(2 * new[6].accel * new[6].travel))

def test_unlimited_joint_uses_terminal():
    u = unwrapped("Hopper-v5")
    u.model.jnt_limited[u.model.dof_jntid[3]] = 0
    lim = joint_speed_limits(u, COARSE)[3]
    assert math.isinf(lim.travel) and lim.ceiling == pytest.approx(lim.terminal) and lim.binding == "damping"

def test_accel_includes_gravity():
    # Hopper at qpos0, flight: alpha with gravity differs from the actuator-only value.
    u = unwrapped("Hopper-v5"); m, d = u.model, MjData(u.model)
    set_configuration(m, d, {})
    with_g = joint_accel(m, d, None)
    m.opt.gravity[:] = 0
    set_configuration(m, d, {})
    assert not np.allclose(with_g, joint_accel(m, d, None))

def test_accel_covers_sampled_configurations_fast():
    # 60 uniform leg configurations x every mode never exceed the gridded alpha by more than 1%.
    ...  # mirror _sampled_rate_max in this file, using joint_accel; assert per-dof sample max <= 1.01 * accel
```

- [ ] **Step 2: Run** `uv run pytest tests/test_analytic_bounds.py -q -k "ceilings or travel or unlimited or accel"` — expect FAIL (names undefined).
- [ ] **Step 3: Implement** `joint_accel` and `joint_speed_limits`. For each actuated dof run `_mode_search`
  over the forward-rate domain with `fn = q -> joint_accel(...)[i]`; memoize `joint_accel` per
  `(mode, rounded configuration tuple)` so the per-dof searches share evaluations. Set `qvel = 0` and call
  `mj_forward` before reading `qfrc_passive`/`qfrc_bias`. `binding = "travel"` iff `reach < terminal`.
  Zero damping still raises `UnboundedBoundError` (via `joint_speed_ceilings`).
- [ ] **Step 4: Run** the step-2 command, then `uv run pytest -q` — all pass.
- [ ] **Step 5: Commit** `feat(analytic): travel-limited joint speed ceilings`.

### Task 2: forward `v_max` uses the new ceilings

**Files:**
- Modify: `src/darb/analytic/bounds.py` (`_StancePoint`, `forward_bound`, `_FORWARD_ASSUMPTIONS`),
  `tests/test_analytic_bounds.py`

**Interfaces:**
- Consumes: `joint_speed_limits` (Task 1).
- Produces: `forward_bound(u, spec)` unchanged signature; `notes` gain one line per dof
  (`dof d: terminal …, accel …, travel …, reach …, ceiling … (binding)`).

- [ ] **Step 1: Update tests.**
  - `test_forward_bound_hopper_labels_and_sign`: replace `range_max == approx(400)` with
    `20 < range_max < 100`.
  - `test_forward_range_reads_model`: travel now binds on Hopper and damping does not enter `α` (zero joint
    velocity), so doubling `dof_damping[3:6]` must leave `range_max` unchanged (`rel=1e-6`); and doubling
    `actuator_gear` must raise it (`>` base).
  - New `test_forward_range_ant`: `forward_bound(unwrapped("Ant-v5"), COARSE).range_max` in `(8, 20)`.
  - `test_forward_notes_state_domain_modes_and_assumptions`: add phrases `"travel"`, `"Coriolis"`,
    `"critically damped"`.
- [ ] **Step 2: Run** `uv run pytest tests/test_analytic_bounds.py -q` — expect the updated tests to FAIL.
- [ ] **Step 3: Implement.** `_StancePoint` takes a `ceilings: Mapping[int, float]` argument for
  `_qdot_max`; `forward_bound` computes `joint_speed_limits(u, spec)` once and passes the ceilings. Replace
  the `"joint-speed ceiling gear*max|ctrlrange|/damping; …"` assumption with: joint-speed ceiling is
  `min(gear*max|ctrlrange|/damping, sqrt(2*alpha*travel))`; a stroke starts from rest (joint stops use
  MuJoCo's default solref damping ratio 1, critically damped, no bounce) and covers at most the travel;
  alpha includes gravity and springs at zero joint velocity, Coriolis and centrifugal terms left out; alpha
  is a grid max over the forward-rate domain.
- [ ] **Step 4: Run** `uv run pytest -q` — all pass (the doc tests may fail until Task 4; if so, list them
  in the report and continue).
- [ ] **Step 5: Commit** `feat(analytic): forward range from travel-limited ceilings`.

### Task 3: study tables and regeneration

**Files:**
- Modify: `studies/analytic_gradients/run.py`, `tests/test_analytic_study.py`
- Regenerate: `studies/analytic_gradients/results/*`

**Interfaces:**
- Produces: `tightness.csv` without `K` and `k` columns (keeps `raw_weight`); new
  `results/dense_swing.csv` with columns `task, source, default_swing, analytic_swing, ratio` where
  `default_swing = Σ k_gym·span_source`, `analytic_swing = Σ analytic_raw_weight·span_source`, sources
  `bound`, `numerical`, `probe`; written by the `tightness` command with a `.meta.json` sidecar.

- [ ] **Step 1: Tests.** Rename `test_tightness_rows_report_K_k_and_raw_weight_per_source` →
  `test_tightness_rows_report_raw_weight_per_source`, asserting `"K" not in df` and `"k" not in df`. New
  `test_dense_swing_rows`: for a 2-term toy input with `k_gym={"forward": 1, "ctrl": 0.001}`, spans
  `{forward: 5, ctrl: 3}` and analytic raw weights `{forward: 0.9993, ctrl: 0.1917}`, assert
  `default_swing == approx(5.003)`, `analytic_swing == approx(0.9993*5 + 0.1917*3)`.
- [ ] **Step 2: Run** `uv run pytest tests/test_analytic_study.py -q` — FAIL; implement
  `dense_swing_rows(task, analytic_raw: Mapping[str, float], k_gym, spans_by_source: Mapping[str, Mapping[str, float]]) -> pd.DataFrame`
  and wire it into `cmd_tightness`; drop `K`/`k` from `_source_rows`. Run again — PASS; `uv run pytest -q`,
  `uv run ruff check . && uv run ty check` clean. Commit `feat(study): dense swing table, drop K from tightness`.
- [ ] **Step 3: Slow tests** `uv run pytest -m slow -q` — pass.
- [ ] **Step 4: Review gate** (controller): code review of Tasks 1–3 before regeneration.
- [ ] **Step 5: Regenerate** `uv run python studies/analytic_gradients/run.py all --config studies/analytic_gradients/config.yaml`
  on a clean tree; confirm every grid converged and sidecars show a clean `git_sha`. Commit
  `results(analytic): regenerate with travel-limited ceilings`.

### Task 4: doc, ADRs, issues

**Files:**
- Modify: `docs/analytic_gradients.md`, `docs/analytic_gradients_sources.yaml` (new citations for joint
  ranges if quoted), `docs/project_notes/decisions.md`, `docs/project_notes/issues.md`

- [ ] **Step 1: Doc.**
  - Assumption 2 rewritten for the travel-limited ceiling with its assumptions; per-task ceiling table
    (dof, terminal, α, travel, reach, ceiling, binding) from the forward notes.
  - Assumption 7 numbers (column sum, Ant speed-norm comparison) recomputed from the new ceilings.
  - Every final-values and tightness table regenerated from the CSVs; tightness tables lose `K`, `k`.
  - Notation: state `raw_i / raw_j = (k_c,i/span_i)/(k_c,j/span_j)`, independent of K; K sets only the dense
    group's scale against survive. Note that ADR-014's K rule is under revisit (2026-12-03).
  - New "Dense swing per step" subsection with `dense_swing.csv`, labelled diagnostic only.
  - Update the "forward spans are very loose" limit with the new looseness ratios.
- [ ] **Step 2: ADRs.** Add ADR-016 (2026-12-03): travel-limited joint ceiling, revising ADR-013's
  declared-limit extremes (joint limits now folded in; gravity and springs in α; Coriolis out). Mark
  ADR-014 "under revisit (2026-12-03): k_gym-matched K inherits loose spans; to be redecided on ADR-016
  numbers".
- [ ] **Step 3: Issues.** Log the follow-on under the STAGE2 spec-1 entry with links to the design and plan.
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run ruff check .` — all pass. Commit
  `docs(analytic): travel-limited ceilings, K presentation, ADR-016`.
