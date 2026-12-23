# Architectural Decision Records

This file documents key architectural decisions, their context, and trade-offs.

## Templates

### ADR-XXX: Decision Title (YYYY-MM-DD)

**Context:**
- Why the decision was needed
- What problem it solves

**Decision:**
- What was chosen

**Alternatives Considered:**
- Option 1 -> Why rejected
- Option 2 -> Why rejected

**Consequences:**
- Benefits
- Trade-offs

## Decisions

<!-- Newest first. -->

### ADR-001: Gymnasium + Stable-Baselines3, no CoRL (2026-12-01)
**Context:**
- Move DARB off CoRL/RLlib onto standard tooling for research reach.
**Decision:**
- Gymnasium envs + SB3 (PPO, CPU) + PyTorch; uv-managed Python 3.12.
**Alternatives Considered:**
- CoRL/RLlib -> Narrow audience; explicitly excluded.
**Consequences:**
- Pros: Widely used, simple callbacks/wrappers. Trade-offs: revisit if stage 2 needs training-loop changes SB3 can't express.

### ADR-002: Stage-1 environment family = Gymnasium MuJoCo v5 (2026-12-02)
**Context:**
- Env-selection study (`studies/env_selection/report.md`): does DARB have something to balance, and does reweighting move learning?
**Decision:**
- MuJoCo v5 (Hopper, Walker2d, HalfCheetah, Ant); Ant is the main stage-2 testbed. highway-fast-v0 ranked second (spread 1.018, null P4).
**Alternatives Considered:**
- DMC, Gymnasium-Robotics, Meta-World -> rejected at desk screen; MO-Gymnasium -> fallback only (`desk_screen.md`).
**Consequences:**
- Pros: All four tasks have k_c spread CI excluding 1 and a P4 effect. Trade-offs: aerospace envs deferred.

### ADR-003: DARB weight uses Eq. 15 reward range; analytic bounds where declared (2026-12-01)
**Context:**
- Reference CoRL wrapper double-normalizes (reward range then state range); see `docs/theory_check.md`.
**Decision:**
- w_i = max|Δf_i| / range(f_i); range = analytic bound where one exists, observed range otherwise (forward velocity).
**Alternatives Considered:**
- State-range convention (reference wrapper) -> disagrees with Eq. 15. Observed range everywhere -> unstable ctrl weights.
**Consequences:**
- Bound vs reachable range is an open theory question (Ant contact 78 vs 26 observed).

### ADR-004: Sparse terms never mixed with dense; lone sparse excluded (2026-12-01)
**Context:**
- Sparse/dense combination is an open DARB research question.
**Decision:**
- Balance dense terms among themselves; lone sparse terms (MuJoCo reward_survive, highway collision) keep default weight in every arm; highway on_road is a multiplicative gate outside balancing.
**Consequences:**
- Follow-up: balance sparse and dense groups independently, then prioritize between groups (author's suggestion).

### ADR-005: Crash/fall steps excluded from dense gradient stats for DARB arms (2026-12-01)
**Decision:**
- `arm_variant: exclude_sparse_event_steps` (author ruling); both variants always reported.

### ADR-006: Trained-policy probes use the stochastic policy (2026-12-01)
**Decision:**
- deterministic=False: the action distribution training explores is DARB's "achievable change".

### ADR-007: Code review before compute (2026-12-01)
**Decision:**
- No experiment/training beyond a smoke test until reward/env code, configs and metric logging are reviewed (user rule, `~/.claude/CLAUDE.md`).


### ADR-008: Stage 2 split into four specs (2026-12-02)
**Context:**
- Stage 2 = online DARB vs an analytic-gradient DARB baseline on MuJoCo v5, compared on training efficiency, gradient convergence and eval performance.

**Decision:**
- Spec 1: analytic max-gradient derivations (doc citing Gymnasium v5 code lines + model XML; tested code computing bounds from the model).
- Spec 2: infrastructure: MLflow tracking, analysis code (paired bootstrap, IQM, convergence plots), runner scheduling/breaks, passive gradient tracker (logs only).
- Spec 3: baseline runs: default + analytic-DARB arms, tracker in shadow mode, fixed eval start states.
- Spec 4: online DARB: tracker updates `k_c` during training (statistic, cadence, reset/vector-env handling are research questions).

**Alternatives Considered:**
- Tracker built in spec 4 -> rejected: the baseline would need rerunning to get shadow convergence curves.

**Consequences:**
- Order is 1 -> 2 -> 3 -> 4; spec 4 reuses spec 3's seeds, so shared code (PPO settings, eval, wrappers) freezes once spec 3 runs; changing it means rerunning the baseline.

### ADR-009: Online, not probe-fixed, observed gradients (2026-12-02)
**Decision:**
- The observed-gradient arm updates `k_c` online during training (roadmap direction 1).

**Alternatives Considered:**
- Weights fixed from a prior probe -> rejected (author): limited to wherever the probe went in state space.

### ADR-010: Analytic arm uses dynamics-derived bounds, not probe observations (2026-12-02)
**Decision:**
- Analytic DARB uses ranges/max gradients derived from the dynamics and env code (e.g. Ant contact 78, not the 26.16 probe value); probe values are not valid for the analytic arm (author ruling).
- Spec 1 still documents how each bound is derived and whether it is reachable (e.g. entries that can never be nonzero), so the analytic number is defensible.

### ADR-011: Stage-2 seeds, budget and pairing (2026-12-02)
**Decision:**
- 15 seeds per arm, ~1M steps per run (to convergence; final budget set from a pilot), est. ~22 h at 6 parallel jobs for 3 arms x 4 tasks.
- Paired seeds across arms (same seed -> same network init and early env randomness); common fixed eval episode seeds for all arms; paired bootstrap / signed-rank analysis, report between-arm correlation; IQM + bootstrap CIs (rliable practice).
- Seeds run in blocks (0-4, 5-9, 10-14). Any seed-count change is decided from variance only, by a rule written down before seeing results.

**Alternatives Considered:**
- 3 seeds (stage 1) -> too few for comparison claims; 10 seeds -> viable fallback (~15 h).

### ADR-012: Compute runs on the author's schedule (2026-12-02)
**Decision:**
- Runner gets a stop file (finish current runs, then stop), a `--jobs` override (e.g. 2 jobs, low priority during the day), and seed-block batches; author supplies a schedule of when the machine is needed and Claude runs within it.

**Consequences:**
- Runs are cached per (task, arm, seed); an interruption loses only in-flight runs unless mid-run checkpoint resume is added (spec 2 decides).

### ADR-013: Analytic bounds use welded stance feet, declared-limit extremes, action-driven Δf (2026-12-02)
**Status:** Joint-speed terminal revised by ADR-016 (travel reach) and ADR-017 (springs and gravity in the terminal, 2026-12-04).

**Decision:**
- Forward-velocity bound: no-slip with the stance foot welded (no rotation), max over feet, one at a time; joint-speed ceilings are gear·ctrl_max/damping, with springs, gravity and coupling stated as assumptions (author ruling, spec 1 builder check).
- Max |Δf| counts only the change an action can cause in one step (DARB is defined via ∂s/∂a); impacts and other state-driven jumps are excluded, for every term including Ant contact.

**Alternatives Considered:**
- Point/rolling contact -> rejected: unactuated undamped pivot gives no finite bound.
- True worst-case bounds (energy-based) -> rejected: not hand-verifiable; HalfCheetah springs exceed motor torque.
- Including touchdown impacts -> rejected: not controllable by the action; would collapse k_c.

### ADR-014: Analytic-arm K matched to default scale (2026-12-02)
**Status:** Confirmed for stage-2 spec 3 (author, 2026-12-07): kept so the analytic arm has a similar dense-vs-survive scale to default; a survive-protecting K (a softer min = −1) is a possible later ablation, since min = −1 on the analytic bounds would shrink dense against survive 41× (Hopper), 175× (Walker2d), 24× (Ant). History: under revisit (2026-12-03): k_gym-matched K inherits loose spans; to be redecided on ADR-016 numbers (`dense_swing.csv`). Stays in force until then. Deferred to stage-2 spec 3 (author, 2026-12-04); the author's min = −1 idea (dense minimum at −1 per step against survive) is the leading candidate.

**Decision:**
- K = Σ k_gym·range(f) over dense terms (stage-1 formula, analytic ranges). k_gym sets only the dense group's total scale vs the sparse term; within-dense ratios come from k_c alone. Held at default as a control so the analytic arm differs from the default arm only in within-dense balance (author ruling).

**Alternatives Considered:**
- k_gym-free K (e.g. dissertation's per-type max reward, normalized budget 1 per term) -> deferred as a future ablation: it also changes the dense-vs-survive balance, confounding DARB's effect.

**Consequences:**
- Preserves the max possible dense reward, not the typical per-step reward; loose analytic ranges shift typical reward toward tighter terms (reported by the spec-1 tightness check).
- On spec-1 numerical extremes the analytic arm's per-step dense minimum is more negative than default (Hopper −2.9 vs −2.3, Walker2d −4.8 vs −3.0, HalfCheetah −8.0 vs −3.6, Ant −10.8 vs −7.4), and Ant's best dense step drops from +3.5 to +1.8 (forward weight 0.52 vs 1.0); default minima are already below −1. Report alongside spec-3 results (2026-12-07).

### ADR-015: Spec-1 implementation rulings for the analytic bounds (2026-12-02)
**Decision (controller rulings during execution; see docs/analytic_gradients.md):**
- Forward rate uses the weld-constrained (projected) inverse mass A = M⁻¹ − M⁻¹Jᵀ(JM⁻¹Jᵀ)⁻¹JM⁻¹ as the exact form of the welded-foot assumption; flight (A = M⁻¹) is an extra mode in the rate max.
- Forward range is the column-norm sum Σ‖G_j‖·q̇max_j (triangle relaxation of the speed norm; Ant speed-norm max 94.87 vs 127.28 used).
- Rate domain: converged chain grid × 3-point grid over non-chain joints, top-3 refined; a 9000-sample probe still beats it by ≤0.17% (Walker2d, HalfCheetah), stated in the doc.
- Ant contact: 4 feet each welded alone, summed; per-entry 2d−d²; saturates at 24.
- Numerical tightness check = direct one-step simulation |f(s,a)−f(s,0)|; mjd_transitionFD not used (single linearized substep).
- Grid stop rule: two consecutive refinements ≤ 1%.

**Consequences:**
- All are bounds over finite domains under stated assumptions, not proofs; tightness.csv reports looseness per source.

### ADR-016: Travel-limited joint speed ceilings (2026-12-03)
**Status:** Revised by ADR-017 (2026-12-04): terminal now counts springs and gravity; travel reach kept as a rigid-stop assumption with stated Ant violations; pitch window added.

**Context:**
- ADR-013's ceiling gear·ctrl_max/damping ignored joint limits, so forward spans were 15×–870× the numerical spans (Ant joints at 150 rad/s across a 0.7–1.05 rad travel). That looseness skews the realized balance and made every K rule tried unworkable.

**Decision (revises ADR-013's declared-limit extremes):**
- Ceiling per actuated joint is min(gear·ctrl_max/damping, √(2·α·θ)), θ the XML range width. α is the largest joint acceleration at zero velocity over the forward-rate modes, configurations and ctrl vertices, with gravity and springs included; Coriolis/centrifugal terms out. Root orientation held at qpos0 (sampled checks 2026-12-03, 300 leg configurations × all modes, not committed: α ratio ≤ 1.003 Hopper, ≤ 1.000 Walker2d, ≤ 1.03 HalfCheetah with root pitch in [−π, π]; ≤ 1.0017 Ant with a random root quaternion). Max|Δf| (action-driven), ctrl and contact unchanged.
- α grid deviation: an unconverged mode is accepted as "not converged, not binding" if its last value is below half the converged max (Walker2d ankles).
- Tightness tables drop K and k; a diagnostic per-step dense swing (default vs analytic weights) is reported.

**Alternatives Considered:**
- Exact damped stroke -> rejected for now: needs an effective per-joint inertia the coupled model does not give cleanly.
- Episode-time reachability (α·T) -> rejected: never binds.

**Consequences:**
- Forward spans now 3.9× (Ant) to 101× (Walker2d) the numerical spans; HalfCheetah unchanged (damping binds). See `docs/analytic_gradients.md`, `docs/superpowers/specs/2026-12-03-joint-travel-ceiling-design.md`.

### ADR-017: Spring/gravity terminal, rigid-stop reach with stated violations, pitch window (2026-12-04)
**Context:**
- HalfCheetah's terminal `gear·ctrl_max/damping` (ADR-013) was not a bound: bang-bang rollout peaks 29.6–40.5 rad/s against 20–26.7. Its springs (stiffness 60–240) were left out.
- The soft-stop ceiling planned in `docs/superpowers/specs/2026-12-03-soft-stop-and-pitch-window-design.md` hit its fallback: MuJoCo's effective limit impedance makes Walker2d's and HalfCheetah's stops underdamped, so the one-switch worst case is not proven.
- Ant's 21 rad/s ankle peaks are the post-reset expulsion: `init_qpos` puts every ankle at 0 rad, outside its ±[0.524, 1.222] rad range.

**Decision (author rulings 2026-12-04; revises ADR-013 and ADR-016):**
- Terminal = (gear·max|ctrlrange| + spring + gravity)/damping, closed form. Spring = stiffness·max(|lo − ref|, |hi − ref|); gravity = |g|·Σ subtree mass × kinematic path lever from the joint anchor (configuration- and orientation-free). Inertial coupling and constraint forces left out (stated; rollout-checked).
- Travel reach √(2αθ) kept, labelled `assumption` (rigid stop). Known Ant violations stated: reset transient (~21 rad/s, excluded because no action causes it and k_c measures control-driven change) and steady-state soft-stop excess (ankles ≤ 15.18 against 14.58, hips ≈ 18.2 against 17.90; ankles ≈4% low, hips ≈1.7%).
- Pitch window on terminating tasks with `healthy_angle_range` (Hopper, Walker2d): w_max = √(2·α_pitch·(W + α_pitch·dt²/8)) by a backward-time argument; joint-limit forces and velocity-product terms left out of α_pitch (stated); v_max = vertex max of ‖Gq̇‖ over the speed box cut by the slab |c·q̇| ≤ w_max; range = v_max + max|Δf| (terminating step pays forward reward).
- Slow rollout validation (`tests/test_analytic_validation.py`) checks joint speed, pitch rate and x_velocity and never sets a value; Ant's joint-speed check is `xfail(strict=True)`.
- Framing (author): analytic DARB where the dynamics give a good gradient approximation; online DARB (stage 2, spec 4, ADR-008) where they are complex or hard to measure. Every task gets the analytic-vs-observed comparison of k_c and performance; HalfCheetah is expected to be the one to watch and the motivating example.

**Alternatives Considered:**
- Soft-stop cycle ceiling (MuJoCo solref/solimp model with bang-bang search) -> dropped: underdamped effective stops break the one-switch argument; would need unsupported guesses.
- Stroke-energy integral v² ≤ 2∫α(q)dq (with or without own damping) -> rejected: prototype (2026-12-04) moved HalfCheetah's ceilings ≈4% on one joint.
- Measured-peak ceilings -> rejected as a method (experience, not derivation); prototype gives HalfCheetah ±73.3 m/s even so, so the looseness is gait-level, a non-goal.

**Consequences:**
- Forward ranges: Hopper ±58.03 → ±40.46, Walker2d ±232 → ±174.1, HalfCheetah ±44.71 → ±120.6 (terminal now a bound, under the stated exclusions), Ant ±13.31 unchanged. ADR-014 stays under revisit.
- Walker2d dof 8 rollout peak 109.16 against 110.71 (1.4% margin); x_velocity validation is weak (peaks 3–5 m/s against ranges 13–174). See `docs/analytic_gradients.md`.

### ADR-018: Stage-2 infrastructure (2026-12-04)
**Context:**
- Spec 3 trains the baseline arms once and spec 4 reuses those seeds (ADR-008), so tracking, the passive tracker, evaluation, analysis and the runner had to exist and be fixed before any baseline run.

**Decision:**
- SB3 callbacks that read `info["darb_components"]` (`GradientTracker`, `LearningCurveEval`), not an env wrapper or post-hoc summaries: one place sees all vectorized envs, and spec 4's online update fits the same callback. Passivity is pinned by a test (same params with and without the callbacks).
- Two per-step changes are tracked (author): consecutive Δf = f[t] − f[t−1] (what a black-box online DARB can observe) and action-driven Δf = f(s,a) − f(s,0) (what spec 1's bound measures, ADR-013), the latter from a shadow env per training env. Comparing them sizes the gap spec 4 inherits.
- Shadow env copies the full MjData with `mj_copyData`, not a `mj_getState` spec: Ant's forward reward reads body `xpos`, which lags `qpos` by one `mj_step` and is in no `mj_getState` spec.
- MLflow: one SQLite store (`mlflow/mlflow.db`, gitignored) for the whole repo, one experiment per study, one run per task/arm/seed. `run.json` and committed CSVs stay the record; MLflow is the index and live view. The store and experiment are created in the parent before jobs launch (fresh-store migration race, `bugs.md`).
- `scipy` plus numpy reimplementations of the rliable definitions, not `rliable`: its newest release caps `arch < 8` and `arch` 7.2 fails to import under pandas 3 (checked 2026-12-04).
- Percentile bootstrap (10,000 resamples, paired, stratified by task for aggregates), no BCa: with 15 seeds the IQM bootstrap distribution is lumpy and BCa's correction terms are noisy (author and Claude).
- Headline efficiency measure is AUC of the eval curve (step 0 to budget, divided by budget); second measure is steps to threshold = default step-0 IQM + 0.9 × (default final IQM − step-0 IQM), unreached seeds counted at the budget. Evaluation includes a step-0 point (same policy per seed in every arm). Guard (controller ruling 2026-12-04, author confirmed 2026-12-07): when the default arm's final IQM ≤ its step-0 IQM for a task, steps to threshold is undefined there (NaN, `default_not_improved` = True); AUC is unaffected. Steps to threshold gets the same paired bootstrap interval and Wilcoxon signed-rank as AUC when defined. Steps to convergence (author, 2026-12-07) is reported on every task: first eval step where a seed's 3-point trailing mean reaches step-0 + 0.9 × (its best trailing mean − step-0); never-improving seeds count at the budget; read beside final return because it is self-referenced.
- The analytic reference (spec-1 ranges, max |Δf|, `k_c`) is read from `analytic_bounds.csv` at run start with its sha256 recorded; the raw log does not depend on it, so a spec-1 regeneration never forces a rerun.
- Runner: no mid-run resume (author: finishing a run is fine); a job starts only if the schedule cap admits it over its estimated duration × 1.25; the `--jobs` override never beats a 0-job window; STOP file blocks new starts only.

**Alternatives Considered:**
- Recording wrapper inside each env -> rejected: each env sees only its own history, so pooling needs a central piece anyway.
- Summaries only after training -> rejected: no live curves, and spec 4 needs the live computation, so it would be written twice.
- `rliable` -> rejected (pandas 3 break above). BCa intervals -> rejected (above).

**Consequences:**
- Smoke callback overhead (tracker + eval + MLflow) was 0.35–0.41 of training time at 16,384 steps (0.35 after the final-review fixes). It likely grows with run length because each rollout's `summarize` recomputes over all rows so far (O(T²) total); to be measured at full length in spec 3's pilot, and an incremental summary may be needed.
- The steps-to-threshold rule would degenerate to step 0 when the default arm's final IQM is at or below its step-0 IQM (seen at smoke size: the untrained Hopper policy stands and earns survive reward). The guard above makes it NaN instead (confirmed 2026-12-07); steps to convergence covers those tasks.
- Raw tracker logs are about 0.2 MB per 16,384-step Hopper run; spec 2 estimates about 6 GB across spec 3.
- Links: spec `docs/superpowers/specs/2026-12-04-stage2-infrastructure-design.md`, plan `docs/superpowers/plans/2026-12-04-stage2-infrastructure.md`.

### ADR-019: PPO settings from RL Zoo, one env, Ant without contact-force observations (2026-12-09)
**Context:**
- The SB3-default pilot (n_envs 4) missed RL Zoo's published PPO scores on Ant (never beat standing still) and HalfCheetah (~2,200 vs 5,819). The author required the published baseline to reproduce before more DARB work (a gap could hide another problem).
- Diagnostics (`studies/stage2_ant_diag/`, `studies/stage2_repro/`): n_envs 1 alone did not fix Ant; Ant-v5's default 105-dim observation (cfrc_ext, zeros in v3) did (259 vs 1,172 without it); HalfCheetah needed RL Zoo's tuned entry.

**Decision:**
- Every arm's PPO settings come from one source, RL Zoo `hyperparams/ppo.yml` at `eec15dc22e`, with SB3 2.9.2 defaults where an entry is silent; n_envs 1; VecNormalize with the task gamma (author, 2026-12-08).
- Walker2d and HalfCheetah use RL Zoo's tuned entries; Ant and Hopper its untuned `mujoco-defaults` entry. Hopper's tuned entry stood still in 7 of 7 seeds, in our pipeline and in plain SB3 on v4 and v5 (author, 2026-12-09).
- Ant-v5 runs with `include_cfrc_ext_in_observation: false` (27 dims, parity with the published baseline); contact cost stays in the reward (author, 2026-12-08).
- Full per-value provenance and evidence: `docs/hyperparameters.md`, pinned by `tests/test_stage2_configs.py`.

**Alternatives Considered:**
- Keep SB3 defaults with n_envs 4 -> rejected: does not reproduce published scores on 2 of 4 tasks.
- Mix sources or tune ourselves -> rejected (author): settings must be published and from one source.
- RL Zoo's tuned Hopper entry -> rejected: standing-still trap above.

**Consequences:**
- Supersedes the 2026-12-07/08 pilot's settings: its budgets (now `studies/stage2_pilot/results/superseded_sb3_defaults/budgets.csv`) are void, and the pilot must rerun under these settings before baseline budgets are set.
- Per-task rollouts differ (512 or 2048 steps), so `ppo_kwargs` may be set per task (`darb.arm_study` config).
- One env per job makes runs slower per step than the n_envs 4 pilot; schedule estimates need new timings.

### ADR-020: Baseline run procedure: pilot wall times for scheduling, blocks back to back (2026-12-12)
**Context:**
- The spec planned a baseline `timing` run, step costs from a solo-timing formula with a 1.3 concurrency factor, and each seed block started on a Friday 17:00.
- The pilot showed the formula ran 1.4-2.7x low at 4 jobs; the pilot's own wall times on the same settings were available.

**Decision:**
- No baseline `timing` run: every baseline budget is within the pilot's 2,990,080 steps, so the pilot's `timing.csv` already bounds overhead and memory (saved ~8 h).
- Per-task `step_cost_s` = the pilot's slowest run's s/step (`budgets.csv` `step_cost_s_max`), rounded up. It only feeds the runner's start-time check and never affects training.
- Seed blocks ran back to back under the normal schedule, since the runner starts a job only if it can finish before the next limit change (author approved, 2026-12-12).
- Fourth block per the spec rule: Walker2d (width 0.276) and Ant (1.192); only one extra block is allowed, so Ant's final width (1.040) is reported as is.

**Alternatives Considered:**
- Follow the header as written (timing run, Friday starts) -> rejected: about 3 weekends instead of about 5 days, with worse estimates.

**Consequences:**
- Spec 4 should schedule from these measured step costs (`key_facts.md`) and reuse the same seeds and shared code (ADR-008).
- Review: `.superpowers/sdd/2026-12-12-gate5/review.md`.

### ADR-021: Online DARB rule, arms and comparison (2026-12-22)
**Context:**
- Spec 4 replaces the analytic max gradients and ranges with quantities observed during training. Success means matching analytic DARB, not beating the default weights (author).
- Consecutive changes looked worse than action-driven ones on `k_c` (ADR-013, ADR-018), but for the running maximum, the statistic used, applied weights land closer to the analytic ratios in every row of the replay (`studies/stage2_online/results/weight_replay.csv`). This is not true of every statistic: Ant's contact cost disagrees for p99 under all five schedules and for the decayed max with 20k averaging.

**Decision:**
- Signal: consecutive change, sparse-event steps excluded; running max and observed ranges over the whole run, never reset. One update per rollout. `K` follows ADR-014's rule with observed ranges; `k_p` = 1 (author).
- Start: 2,048 warm-up steps in a separate env (seed 2,000,000 + seed), then even weights on range-normalized terms (author).
- Two arms: `online` applies each update in full; `online_averaged` moves towards it with a 20,000-step half-life (author asked for both; the half-life is Claude's, fixed for all tasks).
- Test: online matches analytic if the 90% interval of the pooled normalized-AUC difference lies inside ±0.15 (author, before any online run). Default and analytic runs are reused from the baseline, guarded by `studies/stage2_online/check_prefix.py`.

**Alternatives Considered:**
- Action-driven change -> rejected: needs a resettable simulator, and its weight ratios are further from analytic.
- p99, decayed max, running mean, freezing -> replay only, not trained.
- Start from the default weights -> rejected (author): they are human-tuned.
- Margin ±0.10 -> rejected: about 63% chance of passing if truly equal, against about 97% at ±0.15.

**Consequences:**
- With two dense terms the ranges cancel out of the weight ratio, so only Ant tests observed ranges beyond `K`.
- The reward is non-stationary; stability is compared through the largest fall and the explained variance.
- Follow-up: an Ant forward priority (`k_p`), applied to the analytic and online arms alike.

## Usage Tips

- Check this file **before** proposing an architectural change. If the proposal
  conflicts with an existing ADR, acknowledge the prior decision and explain why
  revisiting it is warranted.
- ADRs are lightweight and historical — keep all of them.
- Find decisions about a topic with
  `Grep(pattern="^### ADR-", path="docs/project_notes/decisions.md")` or a keyword search.
