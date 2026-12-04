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
`studies/analytic_gradients/results/analytic_bounds.csv`, `tightness.csv` and `dense_swing.csv`, applies that rule,
and checks that every row appears in its table. The joint-speed ceiling, terminal-torque and pitch-window tables
come from the forward rows' `notes` in `analytic_bounds.csv` (6 significant figures there) and are checked the same
way. The CSVs carry `.meta.json` provenance sidecars (git sha, config hash, package versions). Regenerate them with
`uv run python studies/analytic_gradients/run.py all --config studies/analytic_gradients/config.yaml` (last run
2026-12-04 at `d7b52aa`).

Numbers outside the tables are either copies of a table value or carry one of these tags:

- `closed form`: arithmetic shown in full on cited constants, table values or compiled model values (MuJoCo's
  compiled `body_mass`, `body_ipos`), each named where used.
- `assumption`: a stated premise, not derived.
- `grid max`: as defined under Labels below; its histories are in the notes.
- `prototype check`: a one-off script run on the stated date, not a committed artifact and not a result.
- `observation`: measured in the slow rollout checks (`tests/test_analytic_validation.py`) or another sampled
  check on the stated date. Observations validate the derivation. They never set a value.

**Notation.**

- `f` is the unweighted component: the env's reward term divided by its weight. `f_forward` is the env's
  `x_velocity`, `f_ctrl = −Σ a_j²`, and `f_contact = −Σ clip(cfrc_ext, lo, hi)²`.
- `Δt` is one env step, `model.opt.timestep × frame_skip` [src:mujoco_env.dt].
- Every `max|Δf|` is per env step, not per second, and enters `calculate_weights(..., del_t=1.0)`.
- `w_i = max|Δf_i| / (max f_i − min f_i)` (dissertation Eq. 15) and `k_c,i = (1 − w_i/Σw) / (n − 1)`.
- `K = Σ k_gym,i · range(f_i)` over the dense terms (ADR-014), `k_i = K · k_c,i` (with `k_p = 1` and `Σ k_c = 1`),
  and the raw env weight is `k_i / range(f_i)`.
- So `raw_i / raw_j = (k_c,i / span_i) / (k_c,j / span_j)`: the balance within the dense group does not depend on
  `K`. `K` sets only the dense group's total scale against the survive bonus. ADR-014's rule for `K` is under
  revisit (2026-12-03).
- Survive is excluded: it is a lone sparse term (ADR-004).

**Labels.** Each derived number carries derivation labels from {`closed form`, `assumption`, `grid max`,
`numerical`}, and each range a kind from {`dynamics`, `task`}:

- `closed form`: an exact expression in model constants.
- `assumption`: closed form under a stated assumption below.
- `grid max`: needs a max over configurations, taken on a fixed grid (the histories are in the CSV `notes`).
- `numerical`: tightness check only. Never used by the analytic arm.

A grid max or numerical value is never labelled `closed form`.

## Assumptions

These are the author's rulings (ADR-013, revised by ADR-016 and ADR-017) and the controller's planning and
final-review rulings. The code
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
2. **Joint-speed ceiling** (ADR-017, revising ADR-013's terminal speed and keeping ADR-016's travel reach). Each
   actuated joint's speed ceiling is `q̇_max,j = min(terminal_j, √(2 · α_j · θ_j))`. Each task's ceiling table
   lists both terms and which one binds, and its terminal-torque table lists the parts of the terminal speed.
   - **Terminal speed** (`closed form`). `terminal_j = (actuator_j + spring_j + gravity_j) / damping_j`, the speed
     at which the joint's viscous damping balances the largest drive about its axis. Each part bounds its torque
     over the joint's range and every configuration and root orientation (`terminal_torques`,
     `src/darb/analytic/model.py`):
     - `actuator_j = gear_j · max|ctrlrange_j|`.
     - `spring_j = stiffness_j · max(|lo − qpos_spring_j|, |hi − qpos_spring_j|)` over the joint's `range`.
       `qpos_spring` is the joint's `springref`, 0 here (no model sets one). A sprung joint with no range raises
       `UnboundedBoundError`; stiffness 0 gives 0. Only HalfCheetah's actuated joints have springs.
     - `gravity_j = |g| · Σ_b mass_b · ρ_b` over the bodies `b` of joint j's subtree. `ρ_b` is the length of the
       kinematic path from j's anchor to b's COM, summed hop by hop down the tree: each body's offset from its
       parent's entry point to its own joint anchor, then its anchor to its COM (`body_ipos`). A hinge anchor is
       fixed in both bodies' frames, so each hop has a constant length whatever the joint angles. By the
       triangle inequality `ρ_b` bounds the distance from j's axis to b's COM, and the sum bounds the gravity
       torque about the axis in every configuration and root orientation (`_subtree_levers`).
     - `|g| = 9.81` m/s², MuJoCo's default gravity. HalfCheetah states it [src:half_cheetah.xml.gravity]; the
       other three XMLs leave the default. Masses are MuJoCo's compiled `body_mass`.
     - Hand check (`closed form`, compiled model values): Hopper's `foot_joint` subtree is the foot body alone,
       mass 5.316 kg with its COM 0.065 m from the anchor, so `gravity = 9.81 × 5.316 × 0.065 = 3.389` N·m (the
       table's value).
   - **Left out of the terminal speed** (`assumption`): inertial coupling from the other moving joints and
     constraint forces (contact, the weld, joint limits). The rollout check below tests this.
   - **Travel reach** (`assumption`). The reach is the speed a stroke from rest gains across the joint's travel
     `θ_j` (its XML `range` width) at its largest acceleration `α_j`. Its premises: a stroke starts at rest, at a
     joint stop or at an interior reversal, covers at most the travel, and ends at a rigid stop. MuJoCo's limits
     are soft, though: a joint can press past its range and be pushed back out with speed. The rigid-stop reach
     does not model that, and Ant violates it (below). Leaving damping out of the stroke raises the reach, but
     that does not make the ceiling a bound once the premises fail.
   - **Stops are not critically damped in effect.** The nominal `solref` damping ratio of the joint limits is 1.
     MuJoCo's effective limit impedance `d_eff = I / (I + ρ·(1 − I))` (`ρ = invweight0 / A`) changes that: the
     stops are underdamped on Walker2d (`ζ_eff` down to about 0.46) and HalfCheetah (about 0.62) (`prototype
     check`, 2026-12-03, from the first, abandoned soft-stop attempt; see the spec's Revision section). So a stop
     can return speed there too, not only on Ant. Walker2d's travel-bound dof 8 passes the rollout check by only
     1.4% (rollout validation, below). HalfCheetah's ceilings are damping-bound, so its stops do not set them.
   - **α.** `α_j = max |(A · (B · diag(τ_max) · a + qfrc_passive − qfrc_bias))_j|` over modes (each welded foot
     and flight), configurations (the forward `max|Δf|` domain, assumption 6) and the ctrl-box vertices. Gravity
     and springs are included, because the ceiling is about which speeds are reachable, not what the action alone
     changes (`Δf` stays action-driven, assumption 3).
   - α is taken at zero joint velocity. Coriolis and centrifugal terms are left out, and so is the damping of
     other moving dofs, which would couple in through A's off-diagonal terms.
   - α holds the root orientation at `qpos0` for the gravity term; only the leg joints are gridded. Gravity's
     generalized force depends on that orientation. Sampled checks (`observation`, 2026-12-03; 300 uniform leg
     configurations × all modes; not committed artifacts) put the ratio of α with a free root orientation to α
     at `qpos0` at ≤ 1.003 (Hopper), ≤ 1.000 (Walker2d) and ≤ 1.03 (HalfCheetah, one dof; reach ≤ 1.5% higher),
     with the root pitch drawn from [−π, π], and ≤ 1.0017 (Ant, reach ≤ 0.08%), with a uniformly random root
     quaternion. This stays a scoped assumption.
   - An unlimited joint has unbounded travel, and the terminal term applies alone. No actuated joint here is
     unlimited.
   - **Known violations on Ant** (`observation`, from the slow rollout check below):
     - Reset transient. Ant's `init_qpos` is the model's `qpos0` [src:mujoco_env.init_qpos], which puts every
       ankle at 0 rad. That is outside every ankle's range: [0.524, 1.222] rad on ankles 1 and 4, mirrored to
       [−1.222, −0.524] on ankles 2 and 3 [src:ant.xml.ankle1_joint] [src:ant.xml.ankle2_joint]
       [src:ant.xml.ankle3_joint] [src:ant.xml.ankle4_joint]. The reset noise is uniform ±0.1 rad
       [src:ant.reset_qpos] [src:ant.reset_noise_scale], so every episode starts at least 0.524 − 0.1 = 0.424
       rad past a stop (`closed form`). The soft stop expels the ankle at about 21 rad/s.
     - This is a Gymnasium quirk. `ant.xml` declares `<numeric name="init_qpos">` with the ankles at ±1 rad,
       inside their ranges [src:ant.xml.init_qpos_numeric]. Gymnasium ignores it: `mujoco_env.py` sets
       `init_qpos` from `data.qpos`, which is `qpos0` [src:mujoco_env.init_qpos].
     - The reset transient is excluded from the ceiling (author ruling, 2026-12-04): no action causes it, and
       `k_c` measures how much the state changes due to control.
     - Steady state, after about 20 physics steps: ankles reach ≤ 15.18 rad/s against their 14.58 ceiling, and
       hips about 18.2 against 17.9. This is the soft-limit penetration the rigid-stop reach does not model. It
       is a known violation, not excluded: the ankle ceilings are about 4% low (15.18 / 14.58 = 1.041) and the hip
       ceilings about 1.7% low (18.2 / 17.9 = 1.017).
     - Ant's joint-speed check is marked `xfail(strict=True)` with both violations in its reason, so a future fix
       shows up as an unexpected pass. Ant's forward-velocity check must still pass.
   - **Rollout validation** (`observation`, `tests/test_analytic_validation.py`, `uv run pytest -m slow`). Seeded
     bang-bang rollouts: random corners of the ctrl box, each held 1, 3, 5 or 10 env steps, 20 episodes per hold.
     The check compares each actuated joint's peak speed at any physics substep with its ceiling. Every task
     passes except Ant (above). Peaks against ceilings:
     - Hopper: 12.6, 14.0 and 13.75 rad/s against 34.37, 34.41 and 25.03.
     - Walker2d: closest are dof 8, 109.16 against 110.7 (1.4% margin), and dof 5, 99.49 against 110.7. Both are
       travel-bound. A different seed or more episodes could break dof 8.
     - HalfCheetah: 29.6–40.5 against 40.48–69.32. The closest is dof 8, 33.2 against 40.48. The spec-1 terminal
       `gear / damping` (20–26.67 rad/s) was below every one of these peaks, so it was not a bound. That is why
       springs and gravity are now in the terminal.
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
   - Every forward and contact grid in this document converged at 33 points per joint. The histories are in the
     CSV `notes`.
   - **Deviation for α** (from the raise-at-the-cap rule above; controller ruling, 2026-12-03). An α mode whose
     grid reaches the cap unconverged is accepted if its last value is below
     half the dof's max over the converged modes. The notes record it as "not converged, not binding". If such a
     mode is within 2× of that max, or the max itself is unconverged, the search raises as above. α is the max
     over modes, so a mode far below it cannot set it; if this is wrong, α is low for that dof. It applies to
     Walker2d only: with a foot welded, that foot's own joint (dofs 5 and 8) rises from 802.7 to 819.3 rad/s²
     over the 9–65 point grids, against the dof's α of 3902 from another mode.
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
   - **Without a pitch window the range formula is the column-norm sum**, not the max speed norm itself:
     `v_max = max_feet max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (`forward_bound`, `src/darb/analytic/bounds.py`; the
     spec's `Σ_j |J_j| · q̇_max,j`). By the triangle inequality, `‖G q̇‖ ≤ Σ_j ‖G[:, j]‖ · |q̇_j|`, so this is a
     relaxation of the max speed norm over the speed box. HalfCheetah and Ant use it. Hopper and Walker2d use the
     exact vertex max over the box cut by the pitch slab instead (assumption 9).
   - The two are equal only when the columns of `G` are parallel. That holds for the straight-legged Hopper and
     Walker2d (every joint moves the torso along x). It does not hold on Ant: there the hip and ankle columns are
     orthogonal at every hip angle, so the speed-norm max is `√((0.2828 × 17.9)² + (0.5657 × 14.58)²) = 9.676`,
     against the column sum's 13.31. The bound gives up that tighter figure.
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
9. **Pitch window** (Hopper and Walker2d; ADR-017). It applies only when the env terminates when unhealthy and has
   a `healthy_angle_range`: Hopper [src:hopper.terminate_when_unhealthy] [src:hopper.healthy_angle_range]
   [src:hopper.healthy_angle] [src:hopper.terminated] and Walker2d [src:walker2d.terminate_when_unhealthy]
   [src:walker2d.healthy_angle_range] [src:walker2d.healthy_angle] [src:walker2d.terminated]. HalfCheetah never
   terminates, and Ant has no angle range. The window width is `W = hi − lo`.
   - **Backward-time argument.** While the episode runs, the torso pitch has been inside `(lo, hi)` at every
     env-step boundary since reset. Take a state with pitch `θ` and rate `ω > 0`, with `|pitch acceleration| ≤
     α_pitch`. Running time back by `s`, the pitch was at most `θ − ω·s + ½·α_pitch·s²`, and it had to stay at or
     above `lo`. At `s = ω / α_pitch` this gives `ω ≤ √(2·α_pitch·(θ − lo)) ≤ √(2·α_pitch·W)`. The upper edge
     gives the same for `ω < 0`.
   - **Checks only at step boundaries.** Health is checked once per env step `Δt`, so the pitch can leave the
     window and come back between checks. The parabola's excursion between two checks is at most
     `α_pitch·Δt²/8`, so `w_max = √(2·α_pitch·(W + α_pitch·Δt²/8))`. At a mid-step state the pitch can exceed `hi`
     by up to `α_pitch·Δt²/8`. With `ω > 0` there, a healthy next check forces `ω < α_pitch·Δt/2`, so the cap
     still holds.
   - **Reset noise.** The reset adds uniform noise of at most 0.005 to each qvel [src:hopper.reset_qvel]
     [src:hopper.reset_noise_scale] [src:walker2d.reset_qvel] [src:walker2d.reset_noise_scale]. A starting pitch
     rate `ω0` adds `ω0² ≤ 0.005²` to `w_max²`, which is negligible and left out.
   - **α_pitch** (`assumption; grid max`) is the largest |torso pitch acceleration|, the pitch row of the same
     `A · (B · diag(τ_max) · a + qfrc_passive − qfrc_bias)` as the joint α, over the ctrl vertices, each welded
     foot and flight, on the forward-rate domain (assumption 6). Gravity and springs are in. It is taken at zero
     velocity, so the velocity-product (Coriolis and centrifugal) terms and the damping of the moving dofs are
     left out. The damping also projects into the pitch through `A`. Its size is about `damping × ceiling`: about
     34 N·m on Hopper (17% of the 200 N·m actuator) and about 13 N·m on Walker2d (13% of 100) (reviewer's
     estimate, `prototype check`, 2026-12-04). The rollouts show about 2× margin on `w_max` (below). Joint-limit
     constraint forces are left out too: this is the rigid-stop assumption of the joint ceilings (assumption 2).
     Impacts are excluded.
   - **v_max with the window** (`grid max`). With a foot welded the pitch rate is `c · q̇`, where `c` is the pitch
     row of the welded root map. So `v_max` is the max over the chain grid of the vertex max of `‖G q̇‖` over the
     box `|q̇_j| ≤ q̇_max,j` cut by the slab `|c · q̇| ≤ w_max` (`slab_box_max_norm`). The norm is convex, so the
     max is at a vertex: a box corner inside the slab, or a point where a box edge crosses a slab plane.
   - This is the exact box max, not the column-norm sum of assumption 7, so two things changed at once. A review
     check (`prototype check`, 2026-12-03) separated them. It ran on the test COARSE grid (`GridSpec(3, 9, 1.0)`),
     with α and the ceilings taken on that grid and before the `α_pitch·Δt²/8` term, so its numbers do not
     compare with this document's tables. Without the slab, the exact box max was 58.018 (Hopper) and 231.67
     (Walker2d), the same as the column-norm sums on that grid; with the slab it was 39.84 and 171.54. The slab
     accounts for the whole drop.
   - **The terminating step** (`assumption`). The step that leaves the window still pays forward reward, so the
     range is `±(v_max + max|Δf|)`. The `max|Δf|` term covers only the action-driven change in that step.
     Gravity adds about `|g| · Δt = 9.81 × 0.008 = 0.078` m/s (`closed form`), and contacts can add more. Neither
     is counted.
   - **Rollout validation** (`observation`, the same slow rollouts as assumption 2). The pitch-rate peak while
     the pitch is inside the window is 9.17 rad/s on Hopper and 49.70 on Walker2d, against `w_max` 18.31 and
     87.18: about 2× margin on both.
   - The forward-velocity check (`observation`) is weak. Its `|x_velocity|` peaks are 2.97 (Hopper), 3.88
     (Walker2d), 4.25 (HalfCheetah) and 4.87 (Ant) m/s, against ranges of 13.31 to 174.1. It catches only gross
     errors.

**Tightness sources.** Each task's tightness table puts three sources side by side, recomputing `w`, `k_c` and the
raw weight within each source, with the same helpers as the analytic arm. A source's raw weights use its own
`K = Σ k_gym · span`, so only their ratios compare across sources (Notation). `K` and `k` are left out: each is in
the units of its own source's spans. These rows are reported only; they never feed the analytic arm (ADR-010).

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

- Actuators: gear 200 and ctrlrange ±1 on each motor [src:hopper.xml.motor_thigh] [src:hopper.xml.motor_leg]
  [src:hopper.xml.motor_foot]. The actuator lines override the default ±0.4 [src:hopper.xml.motor_default]. Joint
  damping 1 and armature 1, no stiffness [src:hopper.xml.joint_default].
- Terminal speeds (assumption 2): actuator 200 N·m plus gravity, over damping 1. No spring.

  | dof | joint | actuator (N·m) | spring (N·m) | gravity (N·m) | damping (N·m·s/rad) | terminal (rad/s) |
  |---|---|---|---|---|---|---|
  | 3 | `thigh_joint` | 200 | 0 | 80.98 | 1 | 281 |
  | 4 | `leg_joint` | 200 | 0 | 36.28 | 1 | 236.3 |
  | 5 | `foot_joint` | 200 | 0 | 3.389 | 1 | 203.4 |

- Travels: −150..0, −150..0 and −45..45 degrees [src:hopper.xml.thigh_joint] [src:hopper.xml.leg_joint]
  [src:hopper.xml.foot_joint]. The travel binds on every joint:

  | dof | joint | terminal (rad/s) | α (rad/s²) | travel (rad) | reach (rad/s) | ceiling (rad/s) | binding |
  |---|---|---|---|---|---|---|---|
  | 3 | `thigh_joint` | 281 | 225.7 | 2.618 | 34.37 | 34.37 | travel |
  | 4 | `leg_joint` | 236.3 | 226.2 | 2.618 | 34.41 | 34.41 | travel |
  | 5 | `foot_joint` | 203.4 | 199.4 | 1.571 | 25.03 | 25.03 | travel |

- The ceilings are the same as before springs and gravity entered the terminal, since travel binds.
- Lever arms with the leg straight (all chain joints at 0), in world z, with the torso origin at 1.25
  [src:hopper.xml.torso]:
  - `thigh_joint` is at the thigh body origin, 0.2 below the torso [src:hopper.xml.thigh_body]
    [src:hopper.xml.thigh_joint]. Arm 0.2 m.
  - `leg_joint`: the leg body is 0.7 below the thigh, and the joint is 0.25 above the leg body origin
    [src:hopper.xml.leg_body] [src:hopper.xml.leg_joint]. That puts it at z = 0.6. Arm 0.65 m.
  - `foot_joint`: the foot body is at (0.13, −0.35) from the leg, and the joint is at (−0.13, 0.1) from the foot
    [src:hopper.xml.foot_body] [src:hopper.xml.foot_joint]. That puts it at (x, z) = (0, 0.1). Arm 1.15 m.
- Without the window, `v_max` is the column sum (assumption 7):
  `0.2 × 34.37 + 0.65 × 34.41 + 1.15 × 25.03 = 58.03 m/s` (`closed form` on the table values). The straight leg
  maximizes every arm (triangle inequality along the chain), the ceilings do not depend on the configuration, and
  0 lies in every joint's range. So the grid max attains the hand value at every grid level. With the leg straight
  all three columns are parallel (each joint moves the torso along x), so the column sum equals the max speed norm.

**Pitch window** (assumption 9). Hopper terminates when the torso pitch leaves `healthy_angle_range` (−0.2, 0.2)
[src:hopper.healthy_angle_range] [src:hopper.healthy_angle] [src:hopper.terminated].

| healthy range (rad) | W (rad) | α_pitch (rad/s²) | w_max (rad/s) | v_max with window (m/s) | v_max without (m/s) | max abs Δf | range max |
|---|---|---|---|---|---|---|---|
| -0.2..0.2 | 0.4 | 415.7 | 18.31 | 39.89 | 58.03 | 0.5756 | 40.46 |

- `w_max = √(2 × 415.7 × (0.4 + 415.7 × 0.008² / 8)) = 18.31 rad/s` (`closed form` on the table values).
- Hand check of `v_max` (`closed form`). With the leg straight, `G = (0.2, 0.65, 1.15)` along x and the pitch row
  is `c = (1, 1, 1)`: each joint turns the torso one-for-one. Maximize `0.2·q̇_3 + 0.65·q̇_4 + 1.15·q̇_5` under the
  box and `|q̇_3 + q̇_4 + q̇_5| ≤ 18.31`. The vertex takes the longest arm at its ceiling (`q̇_5 = 25.03`), the
  shortest at its negative ceiling (`q̇_3 = −34.37`), and sets `q̇_4 = 18.31 + 34.37 − 25.03 = 27.65` on the slab
  plane. That gives `−6.874 + 17.97 + 28.78 = 39.88` m/s, the grid value 39.89 up to rounding of the inputs.
- Range `±(v_max + max|Δf|) = ±(39.89 + 0.5756) = ±40.46` m/s.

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

**Final values** (`K` = 1 × 80.92 + 0.001 × 3 = 80.93):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -40.46 | 40.46 | 0.5756 | 0.007113 | 0.9929 | 80.35 | 0.993 | 1 |
| ctrl | -3 | 0 | 3 | 1 | 0.007063 | 0.5716 | 0.1905 | 0.001 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|
| forward | bound | 80.92 | 0.5756 | 0.007113 | 0.9929 | 0.993 | 1 | 1 |
| forward | numerical | 4.995 | 0.1683 | 0.03369 | 0.9674 | 0.968 | 0.2923 | 0.06173 |
| forward | probe | 4.725 | 0.5615 | 0.1188 | 0.8928 | 0.8934 | 0.9755 | 0.05839 |
| ctrl | bound | 3 | 3 | 1 | 0.007063 | 0.1905 | 1 | 1 |
| ctrl | numerical | 3 | 3 | 1 | 0.03259 | 0.0543 | 1 | 1 |
| ctrl | probe | 2.998 | 2.968 | 0.9901 | 0.1072 | 0.169 | 0.9894 | 0.9993 |

## Walker2d-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)

**Step.** `Δt` = 0.002 [src:walker2d.xml.timestep] × 4 [src:walker2d.frame_skip] = 0.008 s.

**Weights.** forward 1 [src:walker2d.forward_weight], ctrl 0.001 [src:walker2d.ctrl_weight].

**Stance chains.**

- Two stance bodies, `foot` and `foot_left`, each with a three-hinge chain to the torso: dofs 3–5 and 6–8.
- Planar root [src:walker2d.xml.rootx]. `f` is the `rootx` displacement over `Δt` [src:walker2d.x_before]
  [src:walker2d.x_velocity].

**forward range** (`assumption; grid max`, `dynamics`).

- Actuators: gear 100 and ctrlrange ±1 on all six motors [src:walker2d.xml.motor_thigh]
  [src:walker2d.xml.motor_leg] [src:walker2d.xml.motor_foot] [src:walker2d.xml.motor_thigh_left]
  [src:walker2d.xml.motor_leg_left] [src:walker2d.xml.motor_foot_left]. Damping 0.1 and armature 0.01, no
  stiffness [src:walker2d.xml.joint_default].
- Terminal speeds (assumption 2): actuator 100 N·m plus gravity, over damping 0.1. No spring.

  | dof | joint | actuator (N·m) | spring (N·m) | gravity (N·m) | damping (N·m·s/rad) | terminal (rad/s) |
  |---|---|---|---|---|---|---|
  | 3 | `thigh_joint` | 100 | 0 | 60.68 | 0.1 | 1607 |
  | 4 | `leg_joint` | 100 | 0 | 25.46 | 0.1 | 1255 |
  | 5 | `foot_joint` | 100 | 0 | 3.107 | 0.1 | 1031 |
  | 6 | `thigh_left_joint` | 100 | 0 | 60.68 | 0.1 | 1607 |
  | 7 | `leg_left_joint` | 100 | 0 | 25.46 | 0.1 | 1255 |
  | 8 | `foot_left_joint` | 100 | 0 | 3.107 | 0.1 | 1031 |
- Travels: −150..0, −150..0 and −45..45 degrees on each leg [src:walker2d.xml.thigh_joint]
  [src:walker2d.xml.leg_joint] [src:walker2d.xml.foot_joint] [src:walker2d.xml.thigh_left_joint]
  [src:walker2d.xml.leg_left_joint] [src:walker2d.xml.foot_left_joint]. The light links and small armature give α
  in the thousands, so the reach is still 110–134 rad/s, though the travel binds on every joint. Dofs 5 and 8
  carry the unconverged, non-binding α modes (assumption 6):

  | dof | joint | terminal (rad/s) | α (rad/s²) | travel (rad) | reach (rad/s) | ceiling (rad/s) | binding |
  |---|---|---|---|---|---|---|---|
  | 3 | `thigh_joint` | 1607 | 3426 | 2.618 | 133.9 | 133.9 | travel |
  | 4 | `leg_joint` | 1255 | 2746 | 2.618 | 119.9 | 119.9 | travel |
  | 5 | `foot_joint` | 1031 | 3902 | 1.571 | 110.7 | 110.7 | travel |
  | 6 | `thigh_left_joint` | 1607 | 3426 | 2.618 | 133.9 | 133.9 | travel |
  | 7 | `leg_left_joint` | 1255 | 2746 | 2.618 | 119.9 | 119.9 | travel |
  | 8 | `foot_left_joint` | 1031 | 3902 | 1.571 | 110.7 | 110.7 | travel |

- Lever arms with the leg straight, torso origin at z = 1.25 [src:walker2d.xml.torso]:
  - right leg: thigh joint 0.2 below the torso [src:walker2d.xml.thigh_body] [src:walker2d.xml.thigh_joint];
    leg joint at z = 1.25 − 0.2 − 0.7 + 0.25 = 0.6 [src:walker2d.xml.leg_body] [src:walker2d.xml.leg_joint];
    foot joint at (0.2 − 0.2, −0.35 + 0.1) from the leg body, i.e. (x, z) = (0, 0.1)
    [src:walker2d.xml.foot_body] [src:walker2d.xml.foot_joint]. Arms 0.2, 0.65 and 1.15 m.
  - left leg: the same geometry [src:walker2d.xml.thigh_left_body] [src:walker2d.xml.thigh_left_joint]
    [src:walker2d.xml.leg_left_body] [src:walker2d.xml.leg_left_joint] [src:walker2d.xml.foot_left_body]
    [src:walker2d.xml.foot_left_joint].
- Without the window, `v_max` is the column sum (assumption 7), `0.2 × 133.9 + 0.65 × 119.9 + 1.15 × 110.7 =
  232.0 m/s` for either foot (`closed form` on the table values). As for Hopper, the straight-leg columns are
  parallel, so this equals the max speed norm.

**Pitch window** (assumption 9). Walker2d terminates when the torso pitch leaves `healthy_angle_range` (−1, 1)
[src:walker2d.healthy_angle_range] [src:walker2d.healthy_angle] [src:walker2d.terminated].

| healthy range (rad) | W (rad) | α_pitch (rad/s²) | w_max (rad/s) | v_max with window (m/s) | v_max without (m/s) | max abs Δf | range max |
|---|---|---|---|---|---|---|---|
| -1..1 | 2 | 1886 | 87.18 | 172.3 | 232 | 1.82 | 174.1 |

- `w_max = √(2 × 1886 × (2 + 1886 × 0.008² / 8)) = 87.18 rad/s` (`closed form` on the table values).
- Hand check of `v_max` (`closed form`), as for Hopper with `G = (0.2, 0.65, 1.15)` and `c = (1, 1, 1)`:
  `q̇_5 = 110.7`, `q̇_3 = −133.9` and `q̇_4 = 87.18 + 133.9 − 110.7 = 110.4` (inside its 119.9 ceiling). That
  gives `−26.78 + 71.76 + 127.3 = 172.3` m/s for either foot.
- Range `±(v_max + max|Δf|) = ±(172.3 + 1.82) = ±174.1` m/s. Walker2d is still the loosest task (Results).

**forward max|Δf|** (`assumption; grid max`). Same form as Hopper, with `τ_max = 100` N·m and `a ∈ {±1}⁶`.
Both feet give 1.82 (mirror images). The best combination holds the other leg's thigh at −75° (the mid of
its −150..0° range) with leg and foot at 0. Its chain-grid history is 1.8172, 1.8172, 1.8203. Flight gives
1.801. The bound is 1.82, against 1.534 with the other leg at `qpos0`.

**ctrl** (`closed form`). `f = −Σ a_j²` [src:walker2d.control_cost] over 6 motors at ±1: range `[−6, 0]`,
`max|Δf| = 6`.

**Final values** (`K` = 1 × 348.2 + 0.001 × 6 = 348.2):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -174.1 | 174.1 | 1.82 | 0.005227 | 0.9948 | 346.4 | 0.9948 | 1 |
| ctrl | -6 | 0 | 6 | 1 | 0.0052 | 1.811 | 0.3018 | 0.001 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|
| forward | bound | 348.2 | 1.82 | 0.005227 | 0.9948 | 0.9948 | 1 | 1 |
| forward | numerical | 4.603 | 0.5742 | 0.1248 | 0.8891 | 0.8902 | 0.3154 | 0.01322 |
| forward | probe | 7 | 1.02 | 0.1458 | 0.8577 | 0.8584 | 0.5605 | 0.0201 |
| ctrl | bound | 6 | 6 | 1 | 0.0052 | 0.3018 | 1 | 1 |
| ctrl | numerical | 6 | 6 | 1 | 0.1109 | 0.0852 | 1 | 1 |
| ctrl | probe | 5.903 | 5.187 | 0.8786 | 0.1423 | 0.1689 | 0.8645 | 0.9839 |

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
  [src:half_cheetah.xml.joint_default]. Each joint overrides the default damping 0.01 and stiffness 8
  [src:half_cheetah.xml.stiffness_default] with its own values.
- Per joint, gear [src:half_cheetah.xml.motor_bthigh] [src:half_cheetah.xml.motor_bshin]
  [src:half_cheetah.xml.motor_bfoot] [src:half_cheetah.xml.motor_fthigh] [src:half_cheetah.xml.motor_fshin]
  [src:half_cheetah.xml.motor_ffoot], and damping, stiffness and range [src:half_cheetah.xml.bthigh_joint]
  [src:half_cheetah.xml.bshin_joint] [src:half_cheetah.xml.bfoot_joint] [src:half_cheetah.xml.fthigh_joint]
  [src:half_cheetah.xml.fshin_joint] [src:half_cheetah.xml.ffoot_joint]:
  - bthigh: gear 120, damping 6, stiffness 240, range −0.52..1.05;
  - bshin: gear 90, damping 4.5, stiffness 180, range −0.785..0.785;
  - bfoot: gear 60, damping 3, stiffness 120, range −0.4..0.785;
  - fthigh: gear 120, damping 4.5, stiffness 180, range −1..0.7;
  - fshin: gear 60, damping 3, stiffness 120, range −1.2..0.87;
  - ffoot: gear 30, damping 1.5, stiffness 60, range −0.5..0.5.
- Terminal speeds (assumption 2). The spring part is `stiffness × max(|lo|, |hi|)`, since the spring reference
  is 0: for bthigh, `240 × 1.05 = 252` N·m (`closed form`). On every joint the spring part is at least the
  actuator part.

  | dof | joint | actuator (N·m) | spring (N·m) | gravity (N·m) | damping (N·m·s/rad) | terminal (rad/s) |
  |---|---|---|---|---|---|---|
  | 3 | `bthigh` | 120 | 252 | 17.19 | 6 | 64.86 |
  | 4 | `bshin` | 90 | 141.3 | 6.893 | 4.5 | 52.93 |
  | 5 | `bfoot` | 60 | 94.2 | 1.091 | 3 | 51.76 |
  | 6 | `fthigh` | 120 | 180 | 11.6 | 4.5 | 69.24 |
  | 7 | `fshin` | 60 | 144 | 3.957 | 3 | 69.32 |
  | 8 | `ffoot` | 30 | 30 | 0.7221 | 1.5 | 40.48 |

- Travels are the `range` widths. The heavy damping binds on every joint: the reach is above every terminal
  speed:

  | dof | joint | terminal (rad/s) | α (rad/s²) | travel (rad) | reach (rad/s) | ceiling (rad/s) | binding |
  |---|---|---|---|---|---|---|---|
  | 3 | `bthigh` | 64.86 | 2005 | 1.57 | 79.34 | 64.86 | damping |
  | 4 | `bshin` | 52.93 | 2426 | 1.57 | 87.28 | 52.93 | damping |
  | 5 | `bfoot` | 51.76 | 1727 | 1.185 | 63.97 | 51.76 | damping |
  | 6 | `fthigh` | 69.24 | 1805 | 1.7 | 78.35 | 69.24 | damping |
  | 7 | `fshin` | 69.32 | 2103 | 2.07 | 93.3 | 69.32 | damping |
  | 8 | `ffoot` | 40.48 | 1110 | 1 | 47.13 | 40.48 | damping |

- The spec-1 terminal, `gear / damping` alone, was 20 rad/s on five joints and 26.67 on fthigh (`closed form`).
  Bang-bang rollouts exceed it on every joint (assumption 2), so springs and gravity are now in.
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7). The lever arms depend on the bend of the leg, so
  it has no single closed form. The grid gives 120.6 (`bfoot`) and 117.6 (`ffoot`). The bound is the larger,
  120.6. Hand bracket for a reviewer, from the body offsets [src:half_cheetah.xml.bthigh_body]
  [src:half_cheetah.xml.bshin_body] [src:half_cheetah.xml.bfoot_body] [src:half_cheetah.xml.fthigh_body]
  [src:half_cheetah.xml.fshin_body] [src:half_cheetah.xml.ffoot_body]:
  - Lower: the column sum at `qpos0`. The code's arms there are 0.5, 0.422 and 0.732 m (back), giving 92.69,
    and 0.5, 0.433 and 0.645 m (front), giving 90.74. This is the column sum, not the speed at `qpos0`: the
    columns are not parallel, and the max speed norm there is 89.03 (back) and 86.24 (front) (computed with the
    code's `G` at `qpos0`, 2026-12-04).
  - Upper, by the triangle inequality along each chain (`closed form` on the table values):
    - back: arms ≤ 0.5, 0.5 + |(0.16, −0.25)| = 0.7968 and 0.7968 + |(−0.28, −0.14)| = 1.1099, so
      `0.5 × 64.86 + 0.7968 × 52.93 + 1.1099 × 51.76 = 132.1`;
    - front: arms ≤ 0.5, 0.5 + |(−0.14, −0.24)| = 0.7778 and 0.7778 + |(0.13, −0.18)| = 0.9999, so
      `0.5 × 69.24 + 0.7778 × 69.32 + 0.9999 × 40.48 = 129.0`.
  - The grid maxima (120.6, 117.6) fall inside these brackets. The joint ranges stop the links from lining up,
    so the upper bracket is not reached.
- Grid histories: `bfoot` 120.612 at all three levels; `ffoot` 117.533, 117.545, 117.553. Range
  `[−120.6, 120.6]`. HalfCheetah never terminates, so there is no pitch window.
- **Why HalfCheetah stays loose.** Its forward span is 40× the numerical span (the inverse of the tightness
  table's 0.02491), the widest gap after Walker2d. Two tighter routes were tried and are not used:
  - Considered and not taken (`prototype check`, 2026-12-04): integrating the acceleration along the stroke,
    `v² ≤ 2 ∫ α(q) dq`, with or without the joint's own damping. It lowers the ceilings by about 4%, on one joint
    only, because the acceleration is mostly the motor driving light limbs.
  - `prototype check` (2026-12-04): even joint ceilings set equal to the measured rollout peaks give a forward
    range of ±73.3 m/s. Trained agents run at roughly 10–15 m/s (a rough figure from general knowledge of
    published results, not measured here). So the remaining looseness is gait-level: the bound has every chain
    joint at its peak at once, in the best pose. Gait-level speed limits are a non-goal of this follow-on.
  - HalfCheetah is the task to watch when the analytic `k_c` is compared with the observed one (ADR-017).

**forward max|Δf|** (`assumption; grid max`). Same form as Hopper over `a ∈ {±1}⁶`. `bfoot` gives 5.169 and
`ffoot` 5.114, and flight 4.145. The bound is 5.169, against 4.952 with the other leg at `qpos0`.

**ctrl** (`closed form`). `f = −Σ a_j²` [src:half_cheetah.control_cost] over 6 motors at ±1: range `[−6, 0]`,
`max|Δf| = 6`.

**Final values** (`K` = 1 × 241.2 + 0.1 × 6 = 241.8):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -120.6 | 120.6 | 5.169 | 0.02143 | 0.979 | 236.8 | 0.9815 | 1 |
| ctrl | -6 | 0 | 6 | 1 | 0.02098 | 5.074 | 0.8456 | 0.1 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|
| forward | bound | 241.2 | 5.169 | 0.02143 | 0.979 | 0.9815 | 1 | 1 |
| forward | numerical | 6.009 | 1.499 | 0.2495 | 0.8003 | 0.8802 | 0.29 | 0.02491 |
| forward | probe | 5.805 | 3.298 | 0.5681 | 0.6107 | 0.673 | 0.6379 | 0.02406 |
| ctrl | bound | 6 | 6 | 1 | 0.02098 | 0.8456 | 1 | 1 |
| ctrl | numerical | 6 | 6 | 1 | 0.1997 | 0.22 | 1 | 1 |
| ctrl | probe | 5.922 | 5.278 | 0.8913 | 0.3893 | 0.4205 | 0.8796 | 0.9869 |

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

- Actuators: gear 150 and ctrlrange ±1 on all eight motors [src:ant.xml.motor_hip_1]
  [src:ant.xml.motor_ankle_1] [src:ant.xml.motor_hip_2] [src:ant.xml.motor_ankle_2] [src:ant.xml.motor_hip_3]
  [src:ant.xml.motor_ankle_3] [src:ant.xml.motor_hip_4] [src:ant.xml.motor_ankle_4]. Damping 1 and armature 1, no
  stiffness [src:ant.xml.joint_default].
- Terminal speeds (assumption 2): actuator 150 N·m plus a small gravity part, over damping 1.

  | dof | joint | actuator (N·m) | spring (N·m) | gravity (N·m) | damping (N·m·s/rad) | terminal (rad/s) |
  |---|---|---|---|---|---|---|
  | 6 | `hip_1` | 150 | 0 | 0.4294 | 1 | 150.4 |
  | 7 | `ankle_1` | 150 | 0 | 0.1875 | 1 | 150.2 |
  | 8 | `hip_2` | 150 | 0 | 0.4294 | 1 | 150.4 |
  | 9 | `ankle_2` | 150 | 0 | 0.1875 | 1 | 150.2 |
  | 10 | `hip_3` | 150 | 0 | 0.4294 | 1 | 150.4 |
  | 11 | `ankle_3` | 150 | 0 | 0.1875 | 1 | 150.2 |
  | 12 | `hip_4` | 150 | 0 | 0.4294 | 1 | 150.4 |
  | 13 | `ankle_4` | 150 | 0 | 0.1875 | 1 | 150.2 |

- Travels: hips −30..30 degrees [src:ant.xml.hip1_joint] and ankles 30..70 degrees [src:ant.xml.ankle1_joint]; the
  other legs' ranges have the same widths. The travel binds on every joint, so the ceilings are as before:

  | dof | joint | terminal (rad/s) | α (rad/s²) | travel (rad) | reach (rad/s) | ceiling (rad/s) | binding |
  |---|---|---|---|---|---|---|---|
  | 6 | `hip_1` | 150.4 | 153 | 1.047 | 17.9 | 17.9 | travel |
  | 7 | `ankle_1` | 150.2 | 152.2 | 0.6981 | 14.58 | 14.58 | travel |
  | 8 | `hip_2` | 150.4 | 153 | 1.047 | 17.9 | 17.9 | travel |
  | 9 | `ankle_2` | 150.2 | 152.2 | 0.6981 | 14.58 | 14.58 | travel |
  | 10 | `hip_3` | 150.4 | 153 | 1.047 | 17.9 | 17.9 | travel |
  | 11 | `ankle_3` | 150.2 | 152.2 | 0.6981 | 14.58 | 14.58 | travel |
  | 12 | `hip_4` | 150.4 | 153 | 1.047 | 17.9 | 17.9 | travel |
  | 13 | `ankle_4` | 150.2 | 152.2 | 0.6981 | 14.58 | 14.58 | travel |

- `observation`, not a derivation: α is within 2% of `τ_max / armature = 150 / 1 = 150` rad/s² (153 and 152.2).
  The grid max sets α; the ratio only suggests the armature dominates each joint's inertia.
- These ceilings are the rigid-stop reach, and MuJoCo's soft stops exceed them: the reset transient (excluded)
  and a steady-state excess of about 4% on the ankles and 1.7% on the hips (assumption 2, known violations).
- Lever arms, front-left leg:
  - The leg body sits at the torso origin [src:ant.xml.leg1_body]. `aux_1` is at (0.2, 0.2, 0)
    [src:ant.xml.aux1_body], and `hip_1` turns about z there [src:ant.xml.hip1_joint]. Arm `0.2√2 = 0.2828` m.
  - The foot body is a further (0.2, 0.2, 0) along [src:ant.xml.foot1_body], and `ankle_1` turns about
    (−1, 1, 0) there [src:ant.xml.ankle1_joint]. The torso origin is offset (−0.4, −0.4, 0) from it, which is
    perpendicular to that axis. Arm `0.4√2 = 0.5657` m at hip angle 0.
  - A hip angle θ shortens the ankle arm to `√(0.16(1 + cos θ) − 0.08 sin²θ)` (0.5278 at ±30°). The ankle angle
    does not change either arm. 0 lies in the hip range (−30..30 degrees).
- `v_max = max_grid Σ_j ‖G[:, j]‖ · q̇_max,j` (assumption 7) `= 0.2√2 × 17.9 + 0.4√2 × 14.58 = 13.31 m/s`,
  attained at hip angle 0.
- This column sum is not attained as a speed. The hip and ankle columns are orthogonal at every hip angle, so
  the max speed norm is `√((0.2828 × 17.9)² + (0.5657 × 14.58)²) = 9.676 m/s`. The bound keeps the column sum
  (the spec's formula) and gives up this tighter figure (assumption 7).
- The other three legs are mirror images
  [src:ant.xml.leg2_body] [src:ant.xml.aux2_body] [src:ant.xml.foot2_body] [src:ant.xml.leg3_body]
  [src:ant.xml.aux3_body] [src:ant.xml.foot3_body] [src:ant.xml.leg4_body] [src:ant.xml.aux4_body]
  [src:ant.xml.foot4_body], and all four feet give 13.309 at every grid level. Range `[−13.31, 13.31]`.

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

**Final values** (`K` = 1 × 26.62 + 0.5 × 8 + 0.0005 × 78 = 30.66):

| component | range min | range max | max abs Δf | w | k_c | k | raw weight | default k_gym |
|---|---|---|---|---|---|---|---|---|
| forward | -13.31 | 13.31 | 3.739 | 0.1404 | 0.4515 | 13.84 | 0.52 | 1 |
| ctrl | -8 | 0 | 8 | 1 | 0.1547 | 4.744 | 0.593 | 0.5 |
| contact | -78 | 0 | 24 | 0.3077 | 0.3938 | 12.07 | 0.1548 | 0.0005 |

**Tightness:**

| component | source | span | max abs Δf | w | k_c | raw weight | Δf ÷ bound | span ÷ bound |
|---|---|---|---|---|---|---|---|---|
| forward | bound | 26.62 | 3.739 | 0.1404 | 0.4515 | 0.52 | 1 | 1 |
| forward | numerical | 6.852 | 1.302 | 0.1901 | 0.4536 | 0.7193 | 0.3484 | 0.2574 |
| forward | probe | 8.467 | 3.144 | 0.3713 | 0.4153 | 0.6016 | 0.841 | 0.3181 |
| ctrl | bound | 8 | 8 | 1 | 0.1547 | 0.593 | 1 | 1 |
| ctrl | numerical | 8 | 8 | 1 | 0.2558 | 0.3474 | 1 | 1 |
| ctrl | probe | 7.568 | 6.312 | 0.8341 | 0.3098 | 0.502 | 0.7891 | 0.946 |
| contact | bound | 78 | 24 | 0.3077 | 0.3938 | 0.1548 | 1 | 1 |
| contact | numerical | 28 | 24 | 0.8571 | 0.2907 | 0.1128 | 1 | 0.359 |
| contact | probe | 26.16 | 25.82 | 0.9872 | 0.2749 | 0.1289 | 1.076 | 0.3353 |

## Results across tasks

- **Forward spans are still loose.** The bound spans are 80.92 (Hopper), 348.2 (Walker2d), 241.2 (HalfCheetah)
  and 26.62 (Ant). The tightness tables' `span ÷ bound` for the numerical source is 0.06173, 0.01322, 0.02491
  and 0.2574, so the bound spans are about 16× (Hopper), 76× (Walker2d), 40× (HalfCheetah) and 3.9× (Ant) the
  numerical spans (inverses of those ratios).
  - The pitch window narrowed Hopper and Walker2d (assumption 9).
  - HalfCheetah widened about 2.7× (`v_max` 120.6 against 44.71 before). Its spec-1 terminal `gear / damping`
    was not a bound (assumption 2). With springs and gravity the terminal speeds are 2.0× to 3.5× the old ones.
    The remaining looseness is gait-level (HalfCheetah section).
  - Ant is unchanged: travel binds on every joint, and it has no pitch window.
  - `w_forward` is 0.007113 (Hopper), 0.005227 (Walker2d) and 0.02143 (HalfCheetah), and the analytic `k_c`
    still puts almost all of the dense gain on forward there: 0.9929, 0.9948 and 0.979.
- **Forward max|Δf|** from the bound is 2.9× (Ant) to 3.4× (Hopper, HalfCheetah) the numerical value (inverses of
  the `Δf ÷ bound` column). Up to 2× of that is the step-average factor (assumption 3).
- **ctrl** is exact. The bound, numerical and box values agree to float32 rounding.
- **k_c ordering.**
  - The bound's ordering matches the numerical ordering in all four tasks.
  - It matches the probe in Hopper, Walker2d and HalfCheetah (forward > ctrl).
  - On Ant, bound and numerical both rank forward > contact > ctrl, while the probe ranks forward > ctrl >
    contact (0.3098 against 0.2749). The two Ant probe weights are 0.8341 and 0.9872. The study runner's
    reorder check fires only when the bound disagrees with both other sources, so it did not fire.
- **Per-source raw weight.** Each source's raw weights use its own `K = Σ k_gym · span`, so their level moves
  with that source's spans. Only the ratios within a source compare across sources (Notation).
- **Magnitudes differ.** Even where the ordering agrees, the bound's `k_c` values in Hopper, Walker2d and
  HalfCheetah are far more extreme than the numerical or probe ones (Hopper forward 0.9929 against 0.9674 and
  0.8928; HalfCheetah 0.979 against 0.8003 and 0.6107). On Ant the forward `k_c` nearly matches the numerical one
  (0.4515 against 0.4536), but ctrl stays lower (0.1547 against 0.2558). This looseness is the price of
  dynamics-based bounds under these assumptions.
- **Raw env weights, analytic arm against the defaults:**
  - Hopper: forward 0.993 (default 1), ctrl 0.1905 (default 0.001).
  - Walker2d: forward 0.9948 (1), ctrl 0.3018 (0.001).
  - HalfCheetah: forward 0.9815 (1), ctrl 0.8456 (0.1).
  - Ant: forward 0.52 (1), ctrl 0.593 (0.5), contact 0.1548 (0.0005).
  - K holds the maximum possible dense reward at its default scale (ADR-014, under revisit since 2026-12-03). The
    typical per-step reward moves toward the terms with tighter ranges (next subsection).
- **What the analytic arm is for** (author, 2026-12-04; ADR-017). Where the dynamics give a good gradient
  approximation, analytic DARB saves work. Where they are complex or hard to measure, that motivates online DARB
  (stage 2, spec 4; ADR-008). Every task gets the analytic-against-observed comparison of `k_c` and of
  performance. The author expects HalfCheetah to be the one to watch and the motivating example.
  - This document's numbers fit that expectation: HalfCheetah's spring parts are at least its actuator parts on
    every joint, and its forward span stays gait-level loose (HalfCheetah section).

### Dense swing per step

Diagnostic only: no arm uses these numbers. The swing is `Σ_c weight_c · span_c` over the dense terms, the
largest change in total dense reward across each term's span. `default` uses the env weights `k_gym`, `analytic`
the analytic arm's raw weights. Both use the spans of the row's source. The analytic weights are the same for
every source, since they come from the bound. The ratio is `default ÷ analytic`: below 1, the analytic weights
give a larger swing than the defaults. On the bound's own spans both swings equal `K`, so its ratio is 1 by
construction. The headline source is `numerical`, the spans one action-sampled step actually reaches.

| task | source | default swing | analytic swing | default ÷ analytic |
|---|---|---|---|---|
| Hopper-v5 | bound | 80.93 | 80.93 | 1 |
| Hopper-v5 | numerical | 4.998 | 5.532 | 0.9036 |
| Hopper-v5 | probe | 4.728 | 5.263 | 0.8984 |
| Walker2d-v5 | bound | 348.2 | 348.2 | 1 |
| Walker2d-v5 | numerical | 4.609 | 6.39 | 0.7213 |
| Walker2d-v5 | probe | 7.006 | 8.745 | 0.8011 |
| HalfCheetah-v5 | bound | 241.8 | 241.8 | 1 |
| HalfCheetah-v5 | numerical | 6.609 | 10.97 | 0.6024 |
| HalfCheetah-v5 | probe | 6.397 | 10.7 | 0.5976 |
| Ant-v5 | bound | 30.66 | 30.66 | 1 |
| Ant-v5 | numerical | 10.87 | 12.64 | 0.8597 |
| Ant-v5 | probe | 12.26 | 12.94 | 0.9479 |

ADR-014's rule for `K` is under revisit on these numbers (2026-12-03); this document does not choose a new rule.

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
4. **Hopper speed ceiling.** The terminal speed is `(200 + 0 + 80.98) / 1 = 281 rad/s`: gear 200
   [src:hopper.xml.motor_thigh] × ctrl 1, no spring, the thigh's gravity part, over damping 1
   [src:hopper.xml.joint_default]. The gravity part is `9.81 × Σ mass × lever` over the thigh, leg and foot
   (compiled masses 4.058, 2.781 and 5.316 kg at path levers 0.225, 0.7 and 1.015 m from the thigh anchor), which
   gives 80.98 N·m. The thigh's travel is 150° = 2.618 rad [src:hopper.xml.thigh_joint], and with its grid-max α
   of 225.7 the reach is `√(2 × 225.7 × 2.618) = 34.37 rad/s`, which binds. α itself has no hand form.
5. **Hopper v_max is 39.89 m/s with the window, 58.03 without.** The straight-leg lever arms are 0.2, 0.65 and
   1.15 m [src:hopper.xml.torso] [src:hopper.xml.thigh_body] [src:hopper.xml.leg_body] [src:hopper.xml.leg_joint]
   [src:hopper.xml.foot_body] [src:hopper.xml.foot_joint]. Without the window the column sum is
   `0.2 × 34.37 + 0.65 × 34.41 + 1.15 × 25.03 = 58.03`. With it, the slab `|q̇_3 + q̇_4 + q̇_5| ≤ 18.31` cuts this
   to 39.89, and the range adds `max|Δf|` 0.5756 to give 40.46 (Hopper section). Walker2d is the same geometry
   with ceilings 133.9, 119.9 and 110.7 rad/s and `w_max` 87.18, giving 232.0 without the window and 172.3 with
   it.
6. **Pitch window cap.** `w_max = √(2 · α_pitch · (W + α_pitch · Δt² / 8))` (assumption 9). Hopper:
   `√(2 × 415.7 × (0.4 + 0.003326)) = 18.31` rad/s, with `W = 0.2 − (−0.2)` [src:hopper.healthy_angle_range].
   Walker2d: `√(2 × 1886 × (2 + 0.01509)) = 87.18`, with `W = 1 − (−1)` [src:walker2d.healthy_angle_range].
   α_pitch itself has no hand form.
7. **Ant v_max is 13.31 m/s.** The arms are `0.2√2` [src:ant.xml.aux1_body] [src:ant.xml.hip1_joint] and
   `0.4√2` [src:ant.xml.foot1_body] [src:ant.xml.ankle1_joint], with ceilings 17.9 (hip) and 14.58 (ankle) rad/s.
   So the column sum is `0.2√2 × 17.9 + 0.4√2 × 14.58 = 13.31`. The two columns are orthogonal, so a hand
   recomputation of the max speed norm gives the tighter `√(5.063² + 8.246²) = 9.676`. The bound uses the column
   sum (assumption 7).
8. **HalfCheetah bracket.** The ceilings are the terminal speeds 64.86, 52.93, 51.76, 69.24, 69.32 and 40.48
   rad/s. The spring part is `stiffness × max(|lo|, |hi|)`, e.g. `240 × 1.05 = 252` N·m on bthigh
   [src:half_cheetah.xml.motor_bthigh] [src:half_cheetah.xml.bthigh_joint]. The triangle-inequality upper
   brackets are 132.1 and 129.0, and the grid maxima 120.6 and 117.6 lie below them.
9. **Ant contact range is 78.** That is `13 × 6 × 1²` [src:ant.contact_force_range] [src:ant.contact_clip]
   [src:ant.contact_square] [src:ant.world_cfrc_zero].
10. **Ant contact max|Δf| is 24.** The per-foot ΔF_max (about 19–62 N) is far above the clip of 1, so each of the
   4 feet × 6 entries contributes clip² = 1.
11. **The DARB arithmetic** for any task, from its final-values table:
    - `w = max|Δf| / (range max − range min)`;
    - `k_c = (1 − w/Σw) / (n − 1)`;
    - `K = Σ k_gym · span`;
    - `k = K · k_c`;
    - raw weight `= k / span`.
    - For example, Hopper: `w = 0.5756 / 80.92 = 0.007113` and `3 / 3 = 1`, so `k_c = 1 − 0.007113 / 1.007113 =
      0.9929`. Then `K = 1 × 80.92 + 0.001 × 3 = 80.93`, `k = 80.93 × 0.9929 = 80.35`, and the raw weight is
      `80.35 / 80.92 = 0.993`.

The grid maxima that have no hand form (forward `max|Δf|` in every task, HalfCheetah `v_max`, the windowed
`v_max`, the Ant `ΔF_max`) are reproduced by `darb.analytic.bounds.forward_bound` and `contact_bound`. Their
refinement histories are in the `notes` column of `analytic_bounds.csv`. Every α is reproduced by
`darb.analytic.bounds.joint_speed_limits`, and α_pitch by `pitch_window`; the notes give their values and the
histories of the unconverged modes only. The terminal-torque parts are reproduced by
`darb.analytic.model.terminal_torques`.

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
[src:ant.reset_noise_scale]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L241
[src:ant.reset_qpos]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py#L410
[src:ant.xml.ankle2_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L42
[src:ant.xml.ankle3_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L53
[src:ant.xml.ankle4_joint]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L64
[src:half_cheetah.xml.gravity]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml#L43
[src:hopper.healthy_angle]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L267
[src:hopper.healthy_angle_range]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L174
[src:hopper.reset_noise_scale]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L175
[src:hopper.reset_qvel]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L329
[src:hopper.terminate_when_unhealthy]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L171
[src:hopper.terminated]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py#L291
[src:mujoco_env.init_qpos]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/mujoco_env.py#L81
[src:walker2d.healthy_angle]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L269
[src:walker2d.healthy_angle_range]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L182
[src:walker2d.reset_noise_scale]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L183
[src:walker2d.reset_qvel]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L329
[src:walker2d.terminate_when_unhealthy]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L180
[src:walker2d.terminated]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py#L292
[src:ant.xml.init_qpos_numeric]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/ant.xml#L5
