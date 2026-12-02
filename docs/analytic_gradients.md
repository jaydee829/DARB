# Analytic max-gradient bounds for the MuJoCo v5 tasks

Stage 2, spec 1 (`docs/superpowers/specs/2026-12-02-analytic-gradients-design.md`). This document derives, for
every dense reward term of four tasks, the two quantities the DARB weight needs: the range of the unweighted term
`f` and the largest change `|Δf|` one action can cause in one env step. Each constant is cited to a line of the
Gymnasium source or the MuJoCo model XML.

## Versions and conventions

**Versions.** Every value below is for:

- Hopper-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)
- Walker2d-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)
- HalfCheetah-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)
- Ant-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

All at default constructor kwargs. The env id fixes the reward rules, the Gymnasium version fixes the cited lines
and XML values, and the MuJoCo version fixes the numerical tightness values. The installed copies of the cited
files are byte-identical to the `v1.4.0` tag (checked 2026-12-02). The MuJoCo XMLs ship inside Gymnasium
(`gymnasium/envs/mujoco/assets/`), so all citations are Gymnasium permalinks.

**Citations.** `[src:<id>]` links to a GitHub permalink at `v1.4.0` with a line anchor. The ids, files, lines and
expected text are in `docs/analytic_gradients_sources.yaml`. `tests/test_analytic_doc.py` checks that each
snippet is on its cited line of the installed file and that the doc cites only ids listed there.

**Numbers.** Every number in the tables is the committed CSV value printed with Python's `f"{x:.4g}"`: 4
significant figures, trailing zeros dropped, ASCII minus. `tests/test_analytic_doc.py` reads
`studies/analytic_gradients/results/analytic_bounds.csv` and `tightness.csv`, applies that rule, and checks that
every row appears in its task's table. The CSVs carry `.meta.json` provenance sidecars (git sha, config hash,
package versions). Regenerate them with
`uv run python studies/analytic_gradients/run.py all --config studies/analytic_gradients/config.yaml` (about 10
min: the bounds take about 2 min, the numerical tightness simulation the rest).

**Notation.**

- `f` is the unweighted component: the env's reward term divided by its weight. `f_forward` is the env's
  `x_velocity`, `f_ctrl = −Σ a_j²`, and `f_contact = −Σ clip(cfrc_ext, lo, hi)²`.
- `Δt` is one env step, `model.opt.timestep × frame_skip` [src:mujoco_env.dt].
- Every `max|Δf|` is per env step, not per second, and enters `calculate_weights(..., del_t=1.0)`.
- `w_i = max|Δf_i| / (max f_i − min f_i)` (dissertation Eq. 15) and `k_c,i = (1 − w_i/Σw) / (n − 1)`.
- `K = Σ k_gym,i · range(f_i)` over the dense terms (ADR-014), `k_i = K · k_c,i` (with `k_p = 1` and `Σ k_c = 1`),
  and the raw env weight is `k_i / range(f_i)`.
- Survive is excluded: it is a lone sparse term (ADR-004).

**Labels.** Each derived number carries derivation labels from {`closed form`, `assumption`, `grid max`,
`numerical`}, and each range a kind from {`dynamics`, `task`}:

- `closed form`: an exact expression in model constants.
- `assumption`: closed form under a stated assumption below.
- `grid max`: needs a max over configurations, taken on a fixed grid.
- `numerical`: tightness check only. Never used by the analytic arm.

A grid max or numerical value is never labelled `closed form`.

## Assumptions

These are the author's rulings (ADR-013, spec 1) and the controller's planning and final-review rulings. The code
states each of them in the `notes` of the bound it applies to (`src/darb/analytic/bounds.py`), together with the
model's integrator, and they are repeated in `analytic_bounds.csv`.

1. **Welded stance foot.** A stance foot neither slips nor rotates. The bound is the max over feet, one stance
   foot at a time. The stance bodies are the leaf bodies of the model tree. A point or rolling contact would
   leave an unactuated, undamped pivot and no finite bound. Multi-foot (closed-chain) stances are a stated limit,
   quantified by the tightness check.
   - With the foot welded, the torso's velocity is a linear map `G(q)` of the chain joint speeds. Each column
     `G[:, j]` has norm equal to the distance from joint j's axis to the torso origin, which the tests pin
     (`test_root_velocity_map_hand_check_hopper`).
   - **Projected dynamics.** Under the weld, a generalized force `τ` produces the acceleration `A τ`, with
     `A = M⁻¹ − M⁻¹Jᵀ(J M⁻¹ Jᵀ)⁻¹ J M⁻¹`. `J` is the weld Jacobian: rows rot-y, lin-x, lin-z for the planar models
     and all 6 rows for Ant. `M` is MuJoCo's mass matrix, which includes joint armature.
   - **Integrator.** Hopper, Walker2d and Ant use RK4, which applies joint damping explicitly, so `M` is the
     mass matrix the integrator uses. HalfCheetah uses Euler, which treats joint damping implicitly, so its
     step's effective mass is `M + h·D` (`h` the timestep, `D` the joint damping). `A` uses the plain `M`. In
     the Loewner order `M + h·D ⪰ M`, so `(M + h·D)⁻¹ ⪯ M⁻¹`. That is not proven to carry over to the
     root-linear rows of the projected `A`, so it was checked numerically on HalfCheetah (2026-12-02, default
     grid): with `M + h·D` the forward rate is 4.12 (`bfoot`) and 3.957 (`ffoot`) on the chain grid with the
     other leg at `qpos0`, against 4.952 and 4.733 with `M`. Over this document's full domain (assumption 6) it is
     4.318, 4.218 and 3.224 (flight), against 5.169, 5.114 and 4.145 with `M`. So using `M` is conservative
     here, but only as checked.
   - **Velocity-product term.** The weld's `J̇ q̇` term is dropped as a higher-order term, not excluded by
     definition: the action changes `q̇` by zero at the start of the step (`δq̇(0) = 0`), so its effect on
     `J̇ q̇` is second order in `Δt`.
   - **Flight.** With no foot welded, `A = M⁻¹`. The forward rate takes this as one more mode, beside each
     welded foot. The range does not: joint motion alone is assumed not to raise the forward point's speed
     above the welded-chain `v_max` in flight. This is a stated assumption, not derived.
2. **Declared-limit extremes.** Each actuated joint's speed ceiling is `q̇_max,j = gear_j · max|ctrlrange_j| /
   damping_j`: the terminal speed under full torque against viscous damping. Springs (HalfCheetah stiffness
   60–240), gravity, coupling torques between links and joint-limit impulses are not folded in.
3. **Action-driven Δf.** `max|Δf|` counts only the change the action causes in one step, relative to zero action
   from the same state. Touchdown impacts and other state-driven jumps are excluded. This holds for every term,
   Ant contact included.
   - **Forward `f` is a step average.** It is `Δx / Δt` over the env step
     ([src:hopper.x_velocity] and the matching lines per task). An action held over the step changes the
     velocity linearly in time, so it changes the step average by about `½ · a · Δt`, where `a` is the
     action-driven acceleration. The bound uses `a · Δt`, the velocity change at the end of the step, so it can
     be up to 2× loose on this account alone.
4. **ctrl box.** The ctrl range and change are exact closed forms. The ctrl box is symmetric, `[−1, 1]` per
   actuator, in all four models. The forward rate is a norm, which is convex in the action, so its max over the
   box is at a vertex. The code takes the `2^nu` sign vertices of `±gear · max|ctrlrange|`, which is the box's
   vertex set only because the box is symmetric.
5. **Range rule.** A range is `dynamics` when the system itself limits it (here: speed under a welded stance,
   the ctrl box, the contact clip). It is `task` when it describes where the agent operates. Every range in this
   document is `dynamics`.
6. **Grid rule.** Configuration maxima are taken on a deterministic tensor grid over each chain joint's XML
   `range` (one revolution for an unlimited joint; none of the chain joints here is unlimited).
   - Points per joint go 9, 17, 33, 65 (cap). Each grid contains the previous one, so the history never
     decreases.
   - The grid stops once two consecutive refinements each change the max by at most 1% of the newer max. It
     raises rather than return a value if the cap is reached first.
   - Every grid in this document converged at 33 points per joint. The histories are in the CSV `notes`.
   - A grid max is a lower estimate of the max over the continuum. Convergence only says refinement stopped
     moving it.
   - **Forward max|Δf| domain.** The rate depends on every leg joint through `A`, so its domain is wider than
     one chain's grid:
     - Each welded foot: the joints of the other legs (the non-chain hinges) take a 3-point grid each (low, mid
       and high of the XML `range`). Every combination is scored by the max over the 9-point chain grid. The top
       3 combinations are then refined on the converged chain grid, with the non-chain joints held.
     - Flight: every leg joint takes the 3-point grid. The top 3 combinations are refined on the converged grid
       over each leg's chain in turn, with the other joints held. This covers the most influential leg without
       choosing it. Refinements that would repeat the same grid run once (Hopper's single leg covers every joint).
     - This is still a max over a finite domain, not a proof that it bounds the continuum. A seeded uniform
       sample of 9000 full leg configurations (2026-12-02) found welded rates slightly above it: 1.821 against
       1.82 on Walker2d (`foot_left`) and 5.178 against 5.169 on HalfCheetah (`bfoot`). On Ant the sample's
       3.721 stays below the bound's 3.739. Each foot's and
       flight's value, the top coarse scores and every refinement's history are in the CSV `notes`.
7. **Speed norm, column sum and the chain-only speed grid.** The forward bounds start from the norm of the forward
   point's linear velocity, the (x, z) speed for the planar models and the 3-D speed for Ant, not its x
   component. The norm does not change under rigid rotation of the root, so the grid only needs the chain
   joints, and `|v_x| ≤ ‖v‖` keeps the bound valid.
   - **The range formula is the column-norm sum**, not the max speed norm itself:
     `v_max = max_feet max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (`forward_bound`, `src/darb/analytic/bounds.py`; the
     spec's `Σ_j |J_j| · q̇_max,j`). By the triangle inequality, `‖G q̇‖ ≤ Σ_j ‖G[:, j]‖ · |q̇_j|`, so this is a
     relaxation of the max speed norm over the speed box.
   - The two are equal only when the columns of `G` are parallel. That holds for the straight-legged Hopper and
     Walker2d (every joint moves the torso along x). It does not hold on Ant: there the hip and ankle columns are
     orthogonal at every hip angle, so the speed-norm max is `150 · √(0.2828² + 0.5657²) = 94.87`, against the
     column sum's 127.28. The bound gives up that tighter figure.
   - Both steps (the norm instead of `|v_x|`, the column sum instead of the norm) add looseness, which the
     tightness check reports.
   - `G` depends only on the chain joints: the other legs' joints do not move the welded foot relative to the
     torso (`test_root_velocity_map_ignores_non_chain_joints`). So the `v_max` grid covers the chain joints alone.
     The forward rate's `A` does depend on the other legs' joints, which is why its domain (assumption 6) covers
     them too.
8. **Contact summing (Ant).** The contact set is the four feet.
   - Each foot is welded alone. The per-step change of its 6 clipped `cfrc_ext` entries is computed from the
     weld wrench, `λ = −(J M⁻¹ Jᵀ)⁻¹ J M⁻¹ B τ`, shifted to `cfrc_ext`'s com-based convention (pinned by
     `test_constraint_wrench_matches_cfrc_ext`). Per entry, `ΔF_max,e = max_grid Σ_i |S[e, i]| · τ_max,i`.
   - The four feet's bounds are summed. This conservatively covers multi-foot stances.
   - Per entry, the largest change of `clip(F)²` when `F` moves by at most `ΔF` is `2d − d²` with
     `d = min(ΔF, clip)`, for a symmetric clip of 1.
   - Non-foot `cfrc_ext` entries are treated as unchanged by the action. Contact by the torso or thighs is crash
     or fall contact (ADR-005).
   - The rigid weld ignores contact softness (solref/solimp). This holds for the forward bound's weld too.
   - Every entry of every foot saturates (below), so each foot's sum is already at its ceiling `6 · clip²`. No
     configuration of the joints off the foot's chain, which the contact grid holds at `qpos0`, can raise it.

**Tightness sources.** Each task's tightness table puts three sources side by side, recomputing `w`, `k_c`, `K`,
`k` and the raw weight within each source, with the same helpers as the analytic arm (`K` is `Σ k_gym · span`
over that source's spans). The `K`, `k` and raw-weight columns show the typical-reward shift each set of values
would give (ADR-014). These rows are reported only; they never feed the analytic arm (ADR-010).

- `bound`: the analytic values above.
- `numerical`: direct one-step simulation. States come from seeded random-action rollouts: 2000 states, seed 0,
  the first 20 steps of each episode skipped, then every 5th state kept. From each state, the env is stepped once
  under zero action and once under each vertex of the action box. The `max|Δf|` is the max of
  `|f(s, a) − f(s, 0)|`, and the span is the min-to-max of `f` over those outcomes.
- `probe`: the stage-1 trained-policy probe (`studies/env_selection/results/gradient_stats.csv`, variant
  `exclude_sparse_event_steps`, seed mean of per-seed maxima). Its range ends are not recorded, only its span.
  - **The probe's `|Δf|` is not the same quantity as the bound's.** It is the total change between consecutive
    steps, which includes passive dynamics and impacts. The bound and numerical values are action-driven. A
    probe value above the bound (Ant contact, 25.82 against 24) therefore does not mean the bound is violated.

Ratio columns are `Δf ÷ bound` (source `max|Δf|` over the bound's) and `span ÷ bound` (source span over the
bound's span).

## Hopper-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

**Step.** `Δt` = timestep 0.002 [src:hopper.xml.timestep] × frame_skip 4 [src:hopper.frame_skip] = 0.008 s.

**Weights.** forward 1 [src:hopper.forward_weight], ctrl 0.001 [src:hopper.ctrl_weight].

**Stance chain.**

- One stance body, `foot`. The chain is `foot_joint`, `leg_joint`, `thigh_joint` (dofs 5, 4, 3), up to the torso.
- The root is planar: `rootx`, `rootz`, `rooty` [src:hopper.xml.rootx]. The weld holds rot-y, lin-x, lin-z.
- The forward point is the torso origin. `f = (qpos[0]_after − qpos[0]_before) / Δt` [src:hopper.x_before]
  [src:hopper.x_velocity], and `qpos[0]` is the `rootx` slide, the torso origin's x.

**forward range** (`assumption; grid max`, `dynamics`).

- Speed ceilings: gear 200 and ctrlrange ±1 on each motor [src:hopper.xml.motor_thigh]
  [src:hopper.xml.motor_leg] [src:hopper.xml.motor_foot]. The actuator lines override the default ±0.4
  [src:hopper.xml.motor_default]. Joint damping 1 and armature 1 [src:hopper.xml.joint_default]. So
  `q̇_max = 200 × 1 / 1 = 200 rad/s` for all three joints.
- Lever arms with the leg straight (all chain joints at 0), in world z, with the torso origin at 1.25
  [src:hopper.xml.torso]:
  - `thigh_joint` is at the thigh body origin, 0.2 below the torso [src:hopper.xml.thigh_body]
    [src:hopper.xml.thigh_joint]. Arm 0.2 m.
  - `leg_joint`: the leg body is 0.7 below the thigh, and the joint is 0.25 above the leg body origin
    [src:hopper.xml.leg_body] [src:hopper.xml.leg_joint]. That puts it at z = 0.6. Arm 0.65 m.
  - `foot_joint`: the foot body is at (0.13, −0.35) from the leg, and the joint is at (−0.13, 0.1) from the foot
    [src:hopper.xml.foot_body] [src:hopper.xml.foot_joint]. That puts it at (x, z) = (0, 0.1). Arm 1.15 m.
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7), and `‖G[:, j]‖` is joint j's arm.
  `v_max = 200 × (0.2 + 0.65 + 1.15) = 200 × 2.0 = 400 m/s`. The straight leg maximizes every arm (triangle
  inequality along the chain), and 0 lies in every joint's range (−150..0, −150..0, −45..45 degrees). So the
  grid max attains the hand value: history 400, 400, 400 at 9, 17 and 33 points per joint. With the leg straight
  all three columns are parallel (each joint moves the torso along x), so here the column sum equals the max
  speed norm.
- Range `[−400, 400]`.

**forward max|Δf|** (`assumption; grid max`).

- The quantity is `max over grid and a ∈ {±1}³ of ‖(A · B · diag(τ_max) · a)[rootx, rootz]‖ · Δt`, with
  `τ_max = 200` N·m.
- This needs `M(q)` and has no short hand form. Reproduce it with `darb.analytic.bounds.forward_bound`.
- Welded foot: history 0.5741, 0.5754, 0.5756 at 9, 17 and 33 points per joint. Hopper has one leg, so there
  are no non-chain joints.
- Flight (`A = M⁻¹`): 0.4068, below the welded value. The bound is 0.5756.

**ctrl** (`closed form`, `dynamics`).

- `f = −Σ a_j²` [src:hopper.control_cost], over the ±1 box of 3 motors. Range `[−3, 0]`.
- One action can move from 0 to a box corner, so `max|Δf| = 3`.

**Final values** (`K` = 1 × 800 + 0.001 × 3 = 800.003):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -400 | 400 | 0.5756 | 0.0007195 | 0.9993 | 799.4 | 0.9993 | 1 |
| ctrl | -3 | 0 | 3 | 1 | 0.000719 | 0.5752 | 0.1917 | 0.001 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | K | k | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | bound | 800 | 0.5756 | 0.0007195 | 0.9993 | 800 | 799.4 | 0.9993 | 1 | 1 |
| forward | numerical | 4.995 | 0.1683 | 0.03369 | 0.9674 | 4.998 | 4.835 | 0.968 | 0.2923 | 0.006244 |
| forward | probe | 4.725 | 0.5615 | 0.1188 | 0.8928 | 4.728 | 4.221 | 0.8934 | 0.9755 | 0.005906 |
| ctrl | bound | 3 | 3 | 1 | 0.000719 | 800 | 0.5752 | 0.1917 | 1 | 1 |
| ctrl | numerical | 3 | 3 | 1 | 0.03259 | 4.998 | 0.1629 | 0.0543 | 1 | 1 |
| ctrl | probe | 2.998 | 2.968 | 0.9901 | 0.1072 | 4.728 | 0.5067 | 0.169 | 0.9894 | 0.9993 |
## Walker2d-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

**Step.** `Δt` = 0.002 [src:walker2d.xml.timestep] × 4 [src:walker2d.frame_skip] = 0.008 s.

**Weights.** forward 1 [src:walker2d.forward_weight], ctrl 0.001 [src:walker2d.ctrl_weight].

**Stance chains.**

- Two stance bodies, `foot` and `foot_left`, each with a three-hinge chain to the torso: dofs 3–5 and 6–8.
- Planar root [src:walker2d.xml.rootx]. `f` is the `rootx` displacement over `Δt` [src:walker2d.x_before]
  [src:walker2d.x_velocity].

**forward range** (`assumption; grid max`, `dynamics`).

- Speed ceilings: gear 100 and ctrlrange ±1 on all six motors [src:walker2d.xml.motor_thigh]
  [src:walker2d.xml.motor_leg] [src:walker2d.xml.motor_foot] [src:walker2d.xml.motor_thigh_left]
  [src:walker2d.xml.motor_leg_left] [src:walker2d.xml.motor_foot_left]. Damping 0.1 and armature 0.01
  [src:walker2d.xml.joint_default]. So `q̇_max = 100 × 1 / 0.1 = 1000 rad/s`.
- Lever arms with the leg straight, torso origin at z = 1.25 [src:walker2d.xml.torso]:
  - right leg: thigh joint 0.2 below the torso [src:walker2d.xml.thigh_body] [src:walker2d.xml.thigh_joint];
    leg joint at z = 1.25 − 0.2 − 0.7 + 0.25 = 0.6 [src:walker2d.xml.leg_body] [src:walker2d.xml.leg_joint];
    foot joint at (0.2 − 0.2, −0.35 + 0.1) from the leg body, i.e. (x, z) = (0, 0.1)
    [src:walker2d.xml.foot_body] [src:walker2d.xml.foot_joint]. Arms 0.2, 0.65 and 1.15 m.
  - left leg: the same geometry [src:walker2d.xml.thigh_left_body] [src:walker2d.xml.thigh_left_joint]
    [src:walker2d.xml.leg_left_body] [src:walker2d.xml.leg_left_joint] [src:walker2d.xml.foot_left_body]
    [src:walker2d.xml.foot_left_joint].
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7) `= 1000 × 2.0 = 2000 m/s` for either foot. As
  for Hopper, the straight-leg columns are parallel, so this equals the max speed norm. Grid history 2000, 2000, 2000. Range `[−2000, 2000]`.

**forward max|Δf|** (`assumption; grid max`). Same form as Hopper, with `τ_max = 100` N·m and `a ∈ {±1}⁶`.
Both feet give 1.82 (mirror images). The best combination holds the other leg's thigh at −75° (the mid of
its −150..0° range) with leg and foot at 0. Its chain-grid history is 1.8172, 1.8172, 1.8203. Flight gives
1.801. The bound is 1.82, against 1.534 with the other leg at `qpos0`.

**ctrl** (`closed form`). `f = −Σ a_j²` [src:walker2d.control_cost] over 6 motors at ±1: range `[−6, 0]`,
`max|Δf| = 6`.

**Final values** (`K` = 1 × 4000 + 0.001 × 6 = 4000.006):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -2000 | 2000 | 1.82 | 0.0004551 | 0.9995 | 3998 | 0.9995 | 1 |
| ctrl | -6 | 0 | 6 | 1 | 0.0004549 | 1.819 | 0.3032 | 0.001 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | K | k | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | bound | 4000 | 1.82 | 0.0004551 | 0.9995 | 4000 | 3998 | 0.9995 | 1 | 1 |
| forward | numerical | 4.603 | 0.5742 | 0.1248 | 0.8891 | 4.609 | 4.097 | 0.8902 | 0.3154 | 0.001151 |
| forward | probe | 7 | 1.02 | 0.1458 | 0.8577 | 7.006 | 6.009 | 0.8584 | 0.5605 | 0.00175 |
| ctrl | bound | 6 | 6 | 1 | 0.0004549 | 4000 | 1.819 | 0.3032 | 1 | 1 |
| ctrl | numerical | 6 | 6 | 1 | 0.1109 | 4.609 | 0.5112 | 0.0852 | 1 | 1 |
| ctrl | probe | 5.903 | 5.187 | 0.8786 | 0.1423 | 7.006 | 0.9968 | 0.1689 | 0.8645 | 0.9839 |
## HalfCheetah-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

**Step.** `Δt` = 0.01 [src:half_cheetah.xml.timestep] × 5 [src:half_cheetah.frame_skip] = 0.05 s.

**Weights.** forward 1 [src:half_cheetah.forward_weight], ctrl 0.1 [src:half_cheetah.ctrl_weight].

**Stance chains.**

- Two stance bodies: `bfoot` (chain `bthigh`, `bshin`, `bfoot`, dofs 3–5) and `ffoot` (chain `fthigh`, `fshin`,
  `ffoot`, dofs 6–8).
- Planar root at the torso origin [src:half_cheetah.xml.torso] [src:half_cheetah.xml.rootx]. `f` is the `rootx`
  displacement over `Δt` [src:half_cheetah.x_before] [src:half_cheetah.x_velocity].

**forward range** (`assumption; grid max`, `dynamics`).

- ctrlrange ±1 comes from the motor default [src:half_cheetah.xml.motor_default]. Armature 0.1
  [src:half_cheetah.xml.joint_default]. Each joint overrides the default damping 0.01 with its own value.
- Speed ceilings `gear / damping`:

  | joint | gear | damping | q̇_max (rad/s) | sources |
  |---|---|---|---|---|
  | bthigh | 120 | 6 | 20 | [src:half_cheetah.xml.motor_bthigh] [src:half_cheetah.xml.bthigh_joint] |
  | bshin | 90 | 4.5 | 20 | [src:half_cheetah.xml.motor_bshin] [src:half_cheetah.xml.bshin_joint] |
  | bfoot | 60 | 3 | 20 | [src:half_cheetah.xml.motor_bfoot] [src:half_cheetah.xml.bfoot_joint] |
  | fthigh | 120 | 4.5 | 26.67 | [src:half_cheetah.xml.motor_fthigh] [src:half_cheetah.xml.fthigh_joint] |
  | fshin | 60 | 3 | 20 | [src:half_cheetah.xml.motor_fshin] [src:half_cheetah.xml.fshin_joint] |
  | ffoot | 30 | 1.5 | 20 | [src:half_cheetah.xml.motor_ffoot] [src:half_cheetah.xml.ffoot_joint] |

- The joint stiffnesses (240, 180, 120, 180, 120, 60 on those same lines; default 8
  [src:half_cheetah.xml.stiffness_default]) are ignored (assumption 2).
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7). The lever arms depend on the bend of the leg, so
  it has no single closed form. The grid gives 43.76
  (`bfoot`) and 44.71 (`ffoot`). The bound is the larger, 44.71. Hand bracket for a reviewer, from the body
  offsets [src:half_cheetah.xml.bthigh_body] [src:half_cheetah.xml.bshin_body] [src:half_cheetah.xml.bfoot_body]
  [src:half_cheetah.xml.fthigh_body] [src:half_cheetah.xml.fshin_body] [src:half_cheetah.xml.ffoot_body]:
  - Lower: the column sum at `qpos0`. The code's arms there are 0.5, 0.422 and 0.732 m (back), giving 33.09,
    and 0.5, 0.433 and 0.645 m (front), giving 34.89. This is the column sum, not the speed at `qpos0`: the
    columns are not parallel, and the max speed norm there is 31.88 (back) and 33.08 (front).
  - Upper, by the triangle inequality along each chain:
    - back: arms ≤ 0.5, 0.5 + |(0.16, −0.25)| = 0.7968 and 0.7968 + |(−0.28, −0.14)| = 1.1099, so
      `20 × 2.4067 = 48.13`;
    - front: arms ≤ 0.5, 0.5 + |(−0.14, −0.24)| = 0.7778 and 0.7778 + |(0.13, −0.18)| = 0.9999, so
      `26.67 × 0.5 + 20 × 1.7777 = 48.89`.
  - The grid maxima (43.76, 44.71) fall inside these brackets. The joint ranges stop the links from lining up,
    so the upper bracket is not reached.
- Grid histories: `bfoot` 43.759 at all three levels; `ffoot` 44.701, 44.707, 44.711. Range `[−44.71, 44.71]`.

**forward max|Δf|** (`assumption; grid max`). Same form as Hopper over `a ∈ {±1}⁶`. `bfoot` gives 5.169 and
`ffoot` 5.114, and flight 4.145. The bound is 5.169, against 4.952 with the other leg at `qpos0`.

**ctrl** (`closed form`). `f = −Σ a_j²` [src:half_cheetah.control_cost] over 6 motors at ±1: range `[−6, 0]`,
`max|Δf| = 6`.

**Final values** (`K` = 1 × 89.42 + 0.1 × 6 = 90.02):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -44.71 | 44.71 | 5.169 | 0.05781 | 0.9453 | 85.1 | 0.9517 | 1 |
| ctrl | -6 | 0 | 6 | 1 | 0.05465 | 4.92 | 0.82 | 0.1 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | K | k | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | bound | 89.42 | 5.169 | 0.05781 | 0.9453 | 90.02 | 85.1 | 0.9517 | 1 | 1 |
| forward | numerical | 6.009 | 1.499 | 0.2495 | 0.8003 | 6.609 | 5.29 | 0.8802 | 0.29 | 0.0672 |
| forward | probe | 5.805 | 3.298 | 0.5681 | 0.6107 | 6.397 | 3.907 | 0.673 | 0.6379 | 0.06492 |
| ctrl | bound | 6 | 6 | 1 | 0.05465 | 90.02 | 4.92 | 0.82 | 1 | 1 |
| ctrl | numerical | 6 | 6 | 1 | 0.1997 | 6.609 | 1.32 | 0.22 | 1 | 1 |
| ctrl | probe | 5.922 | 5.278 | 0.8913 | 0.3893 | 6.397 | 2.49 | 0.4205 | 0.8796 | 0.9869 |
## Ant-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

**Step.** `Δt` = 0.01 [src:ant.xml.timestep] × 5 [src:ant.frame_skip] = 0.05 s.

**Weights.** forward 1 [src:ant.forward_weight], ctrl 0.5 [src:ant.ctrl_weight], contact 0.0005
[src:ant.contact_weight].

**Stance chains.**

- The root is a free joint on the torso [src:ant.xml.torso] [src:ant.xml.root]. The weld holds all 6 rows, and
  the speed norm is 3-D.
- `f` is the x component of the main body's (body 1, the torso [src:ant.main_body]) xy displacement over `Δt`
  [src:ant.xy_before] [src:ant.xy_velocity] [src:ant.x_velocity].
- The four stance bodies are the unnamed foot bodies, ids 4, 7, 10 and 13, one per leg. Each chain is a hip and
  an ankle hinge, e.g. `hip_1`, `ankle_1` (dofs 6, 7).

**forward range** (`assumption; grid max`, `dynamics`).

- Speed ceilings: gear 150 and ctrlrange ±1 on all eight motors [src:ant.xml.motor_hip_1]
  [src:ant.xml.motor_ankle_1] [src:ant.xml.motor_hip_2] [src:ant.xml.motor_ankle_2] [src:ant.xml.motor_hip_3]
  [src:ant.xml.motor_ankle_3] [src:ant.xml.motor_hip_4] [src:ant.xml.motor_ankle_4]. Damping 1 and armature 1
  [src:ant.xml.joint_default]. So `q̇_max = 150 rad/s`.
- Lever arms, front-left leg:
  - The leg body sits at the torso origin [src:ant.xml.leg1_body]. `aux_1` is at (0.2, 0.2, 0)
    [src:ant.xml.aux1_body], and `hip_1` turns about z there [src:ant.xml.hip1_joint]. Arm `0.2√2 = 0.2828` m.
  - The foot body is a further (0.2, 0.2, 0) along [src:ant.xml.foot1_body], and `ankle_1` turns about
    (−1, 1, 0) there [src:ant.xml.ankle1_joint]. The torso origin is offset (−0.4, −0.4, 0) from it, which is
    perpendicular to that axis. Arm `0.4√2 = 0.5657` m at hip angle 0.
  - A hip angle θ shortens the ankle arm to `√(0.16(1 + cos θ) − 0.08 sin²θ)` (0.5278 at ±30°). The ankle angle
    does not change either arm. 0 lies in the hip range (−30..30 degrees).
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7) `= 150 × (0.2√2 + 0.4√2) = 150 × 0.8485 =
  127.28 m/s`, attained at hip angle 0.
- This column sum is not attained as a speed. The hip and ankle columns are orthogonal at every hip angle, so
  the max speed norm is `150 × √(0.08 + 0.32) = 94.87 m/s`. The bound keeps the column sum (the spec's formula)
  and gives up this tighter figure (assumption 7).
- The other three legs are mirror images
  [src:ant.xml.leg2_body] [src:ant.xml.aux2_body] [src:ant.xml.foot2_body] [src:ant.xml.leg3_body]
  [src:ant.xml.aux3_body] [src:ant.xml.foot3_body] [src:ant.xml.leg4_body] [src:ant.xml.aux4_body]
  [src:ant.xml.foot4_body], and all four feet give 127.279 at every grid level. Range `[−127.3, 127.3]`.

**forward max|Δf|** (`assumption; grid max`). Same form, over `a ∈ {±1}⁸` with `τ_max = 150` N·m. All four feet
give 3.739 (3.657 with the other legs at `qpos0`), and flight 1.32. The bound is 3.739.

**ctrl** (`closed form`). `f = −Σ a_j²` [src:ant.control_cost] over 8 motors at ±1: range `[−8, 0]`,
`max|Δf| = 8`.

**contact range** (`closed form`, `dynamics`).

- `f = −Σ clip(cfrc_ext, lo, hi)²`, from [src:ant.contact_forces] [src:ant.contact_clip] [src:ant.contact_cost]
  [src:ant.contact_square], with `(lo, hi) = (−1, 1)` by default [src:ant.contact_force_range].
- `cfrc_ext` has one row per body (14 × 6). The world row is always 0 [src:ant.world_cfrc_zero]. That leaves 13
  bodies: the torso plus, for each of the four legs, the leg body, the `aux` body and the foot.
- Range `[−13 × 6 × 1², 0] = [−78, 0]`.
- Reachability note: nothing here shows that all 13 bodies can sit at the clip at once. The numerical span (28)
  and the probe span (26.16) are both below 78. The range keeps the declared value (ADR-010).

**contact max|Δf|** (`assumption; grid max`).

- Each foot is welded alone, and the grid is over its two chain joints.
- The per-entry maxima `ΔF_max` ([torque; force], N·m and N) are 18.82, 18.82, 37.63, 36.95, 36.95 and 62.31,
  identical for all four feet. So the per-foot ΔF_max is about 19–62 N, far above the clip of 1.
- Every entry therefore saturates: `d = min(ΔF, 1) = 1`, and each entry contributes `2·1 − 1² = 1` = clip².
- Per foot that is 6 (grid history 6, 6, 6). Over the 4 feet × 6 entries, `max|Δf| = 24`.
- So `max|Δf| = 24` is the full clipped swing of the 24 foot entries. It is set against a range of 78, which
  spans all 13 bodies. Non-foot entries are treated as unchanged by the action (assumption 8).

**Final values** (`K` = 1 × 254.56 + 0.5 × 8 + 0.0005 × 78 = 258.6):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -127.3 | 127.3 | 3.739 | 0.01469 | 0.4944 | 127.9 | 0.5023 | 1 |
| ctrl | -8 | 0 | 8 | 1 | 0.1219 | 31.52 | 3.94 | 0.5 |
| contact | -78 | 0 | 24 | 0.3077 | 0.3837 | 99.21 | 1.272 | 0.0005 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | K | k | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | bound | 254.6 | 3.739 | 0.01469 | 0.4944 | 258.6 | 127.9 | 0.5023 | 1 | 1 |
| forward | numerical | 6.852 | 1.302 | 0.1901 | 0.4536 | 10.87 | 4.929 | 0.7193 | 0.3484 | 0.02692 |
| forward | probe | 8.467 | 3.144 | 0.3713 | 0.4153 | 12.26 | 5.093 | 0.6016 | 0.841 | 0.03326 |
| ctrl | bound | 8 | 8 | 1 | 0.1219 | 258.6 | 31.52 | 3.94 | 1 | 1 |
| ctrl | numerical | 8 | 8 | 1 | 0.2558 | 10.87 | 2.779 | 0.3474 | 1 | 1 |
| ctrl | probe | 7.568 | 6.312 | 0.8341 | 0.3098 | 12.26 | 3.799 | 0.502 | 0.7891 | 0.946 |
| contact | bound | 78 | 24 | 0.3077 | 0.3837 | 258.6 | 99.21 | 1.272 | 1 | 1 |
| contact | numerical | 28 | 24 | 0.8571 | 0.2907 | 10.87 | 3.158 | 0.1128 | 1 | 0.359 |
| contact | probe | 26.16 | 25.82 | 0.9872 | 0.2749 | 12.26 | 3.371 | 0.1289 | 1.076 | 0.3353 |
## Results across tasks

- **Forward spans are very loose.** The bound spans are 800 (Hopper), 4000 (Walker2d), 89.42 (HalfCheetah) and
  254.6 (Ant). The numerical spans are 4.6–6.9, and the bound spans are 15× (HalfCheetah) to 870× (Walker2d)
  larger. So `w_forward` is 7.2e-4 (Hopper) and 4.6e-4 (Walker2d), and the analytic `k_c` puts almost all of the
  dense gain on forward there: 0.9993 and 0.9995.
- **Forward max|Δf|** from the bound is 2.9× (Ant) to 3.4× (Hopper, HalfCheetah) the numerical value. Up to 2× of that
  is the step-average factor (assumption 3).
- **ctrl** is exact. The bound, numerical and box values agree to float32 rounding.
- **k_c ordering.**
  - The bound's ordering matches the numerical ordering in all four tasks.
  - It matches the probe in Hopper, Walker2d and HalfCheetah (forward > ctrl).
  - On Ant, bound and numerical both rank forward > contact > ctrl, while the probe ranks forward > ctrl >
    contact (0.3098 against 0.2749). The two Ant probe weights are 0.8341 and 0.9872. The study runner's
    reorder check fires only when the bound disagrees with both other sources, so it did not fire.
- **Per-source K, k and raw weight.** Each source's `K` is its own `Σ k_gym · span`, so the numerical and probe
  `K` are 4.6–12 against the bound's 90–4000. The tables show the raw weights each set of values would give;
  for ctrl the numerical and probe raw weights are 0.05–0.5, against the bound's 0.19–3.9.
- **Magnitudes differ.** Even where the ordering agrees, the bound's `k_c` values are far more extreme than the
  numerical or probe ones (Hopper forward 0.9993 against 0.9674 and 0.8928). This looseness is the price of
  dynamics-based bounds under these assumptions.
- **Raw env weights, analytic arm against the defaults:**
  - Hopper: forward 0.9993 (default 1), ctrl 0.1917 (default 0.001).
  - Walker2d: forward 0.9995 (1), ctrl 0.3032 (0.001).
  - HalfCheetah: forward 0.9517 (1), ctrl 0.82 (0.1).
  - Ant: forward 0.5023 (1), ctrl 3.94 (0.5), contact 1.272 (0.0005).
  - K holds the maximum possible dense reward at its default scale (ADR-014). The typical per-step reward moves
    toward the terms with tighter ranges.

## What a reviewer can check by hand

1. **Step length.** `Δt = timestep × frame_skip` [src:mujoco_env.dt]:
   - Hopper 0.002 × 4 = 0.008 s [src:hopper.xml.timestep] [src:hopper.frame_skip];
   - Walker2d 0.002 × 4 = 0.008 s [src:walker2d.xml.timestep] [src:walker2d.frame_skip];
   - HalfCheetah 0.01 × 5 = 0.05 s [src:half_cheetah.xml.timestep] [src:half_cheetah.frame_skip];
   - Ant 0.01 × 5 = 0.05 s [src:ant.xml.timestep] [src:ant.frame_skip].
2. **Forward `f` is a step-averaged x velocity**: [src:hopper.x_velocity] [src:walker2d.x_velocity]
   [src:half_cheetah.x_velocity] [src:ant.xy_velocity] [src:ant.x_velocity], entering the reward with weight 1
   [src:hopper.forward_reward] [src:walker2d.forward_reward] [src:half_cheetah.forward_reward]
   [src:ant.forward_reward].
3. **ctrl spans are 3, 6, 6 and 8.** `f = −Σ a²` [src:hopper.control_cost] [src:walker2d.control_cost]
   [src:half_cheetah.control_cost] [src:ant.control_cost], over boxes of 3, 6, 6 and 8 motors, all ±1
   [src:hopper.xml.motor_thigh] [src:walker2d.xml.motor_thigh] [src:half_cheetah.xml.motor_default]
   [src:ant.xml.motor_hip_1]. One action moves from 0 to a corner, so `max|Δf|` equals the span.
4. **Hopper speed ceiling.** `200 rad/s` = gear 200 [src:hopper.xml.motor_thigh] × ctrl 1 / damping 1
   [src:hopper.xml.joint_default].
5. **Hopper v_max is 400 m/s.** `v_max` is the column sum `Σ_j arm_j · q̇_max,j` (assumption 7). The
   straight-leg lever arms are 0.2, 0.65 and 1.15 m [src:hopper.xml.torso]
   [src:hopper.xml.thigh_body] [src:hopper.xml.leg_body] [src:hopper.xml.leg_joint] [src:hopper.xml.foot_body]
   [src:hopper.xml.foot_joint], so `v_max = 200 × 2.0 = 400`. Walker2d is the same geometry with
   `100 / 0.1 = 1000 rad/s` [src:walker2d.xml.motor_thigh] [src:walker2d.xml.joint_default], giving 2000.
6. **Ant v_max is 127.28 m/s.** The arms are `0.2√2` [src:ant.xml.aux1_body] [src:ant.xml.hip1_joint] and
   `0.4√2` [src:ant.xml.foot1_body] [src:ant.xml.ankle1_joint], with `q̇_max = 150 / 1`
   [src:ant.xml.motor_hip_1] [src:ant.xml.joint_default]. So the column sum is `150 × 0.6√2 = 127.28`. The two
   columns are orthogonal, so a hand recomputation of the max speed norm gives the tighter
   `150 × √(0.08 + 0.32) = 94.87`. The bound uses the column sum (assumption 7).
7. **HalfCheetah bracket.** The ceilings are `gear / damping` (20, 20, 20, 26.67, 20, 20)
   [src:half_cheetah.xml.motor_bthigh] [src:half_cheetah.xml.bthigh_joint] [src:half_cheetah.xml.motor_fthigh]
   [src:half_cheetah.xml.fthigh_joint]. The triangle-inequality upper brackets are 48.13 and 48.89, and the grid
   maxima 43.76 and 44.71 lie below them.
8. **Ant contact range is 78.** That is `13 × 6 × 1²` [src:ant.contact_force_range] [src:ant.contact_clip]
   [src:ant.contact_square] [src:ant.world_cfrc_zero].
9. **Ant contact max|Δf| is 24.** The per-foot ΔF_max (about 19–62 N) is far above the clip of 1, so each of the
   4 feet × 6 entries contributes clip² = 1.
10. **The DARB arithmetic** for any task, from its final-values table:
    - `w = max|Δf| / (range max − range min)`;
    - `k_c = (1 − w/Σw) / (n − 1)`;
    - `K = Σ k_gym · span`;
    - `k = K · k_c`;
    - raw weight `= k / span`.
    - For example, Hopper: `w = 0.5756 / 800 = 7.195e-4` and `3 / 3 = 1`, so `k_c = 1 − 7.195e-4 / 1.0007195 =
      0.9993`. Then `k = 800.003 × 0.9993 = 799.4`, and the raw weight is `799.4 / 800 = 0.9993`.

The grid maxima that have no hand form (forward `max|Δf|` in every task, HalfCheetah `v_max`, the Ant `ΔF_max`)
are reproduced by `darb.analytic.bounds.forward_bound` and `contact_bound`. Their refinement histories are in the
`notes` column of `analytic_bounds.csv`.

<!-- Citation link targets. Each must match docs/analytic_gradients_sources.yaml (checked by the tests). -->

[src:mujoco_env.dt]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/mujoco_env.py#L191
[src:hopper.frame_skip]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L166
[src:hopper.forward_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L168
[src:hopper.ctrl_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L169
[src:hopper.control_cost]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L253
[src:hopper.x_before]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L284
[src:hopper.x_velocity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L287
[src:hopper.forward_reward]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L305
[src:hopper.xml.joint_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L9
[src:hopper.xml.motor_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L11
[src:hopper.xml.timestep]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L13
[src:hopper.xml.torso]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L20
[src:hopper.xml.rootx]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L22
[src:hopper.xml.thigh_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L26
[src:hopper.xml.thigh_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L27
[src:hopper.xml.leg_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L29
[src:hopper.xml.leg_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L30
[src:hopper.xml.foot_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L32
[src:hopper.xml.foot_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L33
[src:hopper.xml.motor_thigh]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L41
[src:hopper.xml.motor_leg]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L42
[src:hopper.xml.motor_foot]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/hopper.xml#L43
[src:walker2d.frame_skip]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L175
[src:walker2d.forward_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L177
[src:walker2d.ctrl_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L178
[src:walker2d.control_cost]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L258
[src:walker2d.x_before]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L285
[src:walker2d.x_velocity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L288
[src:walker2d.forward_reward]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L306
[src:walker2d.xml.joint_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L10
[src:walker2d.xml.timestep]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L13
[src:walker2d.xml.thigh_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L23
[src:walker2d.xml.thigh_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L24
[src:walker2d.xml.leg_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L26
[src:walker2d.xml.leg_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L27
[src:walker2d.xml.foot_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L29
[src:walker2d.xml.foot_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L30
[src:walker2d.xml.thigh_left_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L36
[src:walker2d.xml.leg_left_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L39
[src:walker2d.xml.leg_left_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L40
[src:walker2d.xml.foot_left_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L42
[src:walker2d.xml.foot_left_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L43
[src:walker2d.xml.motor_thigh]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L52
[src:walker2d.xml.motor_leg]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L53
[src:walker2d.xml.motor_foot]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L54
[src:walker2d.xml.motor_thigh_left]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L55
[src:walker2d.xml.motor_leg_left]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L56
[src:walker2d.xml.motor_foot_left]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L57
[src:half_cheetah.frame_skip]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L156
[src:half_cheetah.forward_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L158
[src:half_cheetah.ctrl_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L159
[src:half_cheetah.control_cost]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L221
[src:half_cheetah.x_before]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L225
[src:half_cheetah.x_velocity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L228
[src:half_cheetah.forward_reward]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py#L240
[src:half_cheetah.xml.joint_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L38
[src:half_cheetah.xml.stiffness_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L38
[src:half_cheetah.xml.motor_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L40
[src:half_cheetah.xml.timestep]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L43
[src:half_cheetah.xml.torso]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L54
[src:half_cheetah.xml.rootx]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L56
[src:half_cheetah.xml.bthigh_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L62
[src:half_cheetah.xml.bshin_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L65
[src:half_cheetah.xml.bfoot_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L68
[src:half_cheetah.xml.fthigh_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L74
[src:half_cheetah.xml.fshin_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L77
[src:half_cheetah.xml.ffoot_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L80
[src:walker2d.xml.torso]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L17
[src:walker2d.xml.rootx]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L19
[src:walker2d.xml.thigh_left_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/walker2d_v5.xml#L37
[src:half_cheetah.xml.bthigh_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L63
[src:half_cheetah.xml.bshin_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L66
[src:half_cheetah.xml.bfoot_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L69
[src:half_cheetah.xml.fthigh_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L75
[src:half_cheetah.xml.fshin_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L78
[src:half_cheetah.xml.ffoot_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L81
[src:half_cheetah.xml.motor_bthigh]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L89
[src:half_cheetah.xml.motor_bshin]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L90
[src:half_cheetah.xml.motor_bfoot]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L91
[src:half_cheetah.xml.motor_fthigh]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L92
[src:half_cheetah.xml.motor_fshin]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L93
[src:half_cheetah.xml.motor_ffoot]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L94
[src:ant.frame_skip]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L231
[src:ant.forward_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L233
[src:ant.ctrl_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L234
[src:ant.contact_weight]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L235
[src:ant.main_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L237
[src:ant.contact_force_range]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L240
[src:ant.control_cost]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L324
[src:ant.contact_forces]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L329
[src:ant.contact_clip]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L331
[src:ant.contact_cost]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L336
[src:ant.contact_square]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L337
[src:ant.world_cfrc_zero]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L204
[src:ant.xy_before]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L349
[src:ant.xy_velocity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L353
[src:ant.x_velocity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L354
[src:ant.forward_reward]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L374
[src:ant.xml.timestep]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L3
[src:ant.xml.joint_default]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L8
[src:ant.xml.torso]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L21
[src:ant.xml.root]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L24
[src:ant.xml.leg1_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L25
[src:ant.xml.aux1_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L27
[src:ant.xml.hip1_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L28
[src:ant.xml.foot1_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L30
[src:ant.xml.ankle1_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L31
[src:ant.xml.leg2_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L36
[src:ant.xml.aux2_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L38
[src:ant.xml.foot2_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L41
[src:ant.xml.leg3_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L47
[src:ant.xml.aux3_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L49
[src:ant.xml.foot3_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L52
[src:ant.xml.leg4_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L58
[src:ant.xml.aux4_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L60
[src:ant.xml.foot4_body]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L63
[src:ant.xml.motor_hip_4]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L72
[src:ant.xml.motor_ankle_4]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L73
[src:ant.xml.motor_hip_1]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L74
[src:ant.xml.motor_ankle_1]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L75
[src:ant.xml.motor_hip_2]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L76
[src:ant.xml.motor_ankle_2]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L77
[src:ant.xml.motor_hip_3]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L78
[src:ant.xml.motor_ankle_3]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L79
