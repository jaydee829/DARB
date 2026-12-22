# Work Log (Issues)

This file tracks work history and ticket references.

## Templates

### YYYY-MM-DD - TICKET-ID: Brief Description
- **Status**: Completed / In Progress / Blocked
- **Description**: 1-2 line summary
- **URL**: Link to ticket or PR
- **Notes**: Any important context

## Log

<!-- Newest first. -->

### 2026-12-22 - STAGE2-011: Spec-4 online DARB, code and smoke
- **Status**: In Progress. Code, replay, prefix check and smoke done; the 140 full runs wait for the author's go-ahead.
- **Description**: Online weight rule, two online arms, equivalence analysis, weight replay (ADR-021).
- **URL**: `docs/superpowers/specs/2026-12-22-online-darb-design.md`, `studies/stage2_online/`, `studies/stage2_online_smoke/`
- **Notes**: Prefix check: 8 of 8 short runs reproduce the stored baseline scores exactly. Smoke: 32 of 32 runs finished (4 arms, 2 seeds, 81,920 steps; too small to read as results).

### 2026-12-22 - OPEN: Ant forward priority (k_p) follow-up
- **Status**: Open
- **Description**: Give Ant's forward term a higher `k_p`, in the analytic and online arms alike, after the spec-4 runs (author). Motivated by the slower analytic arm on Ant in the baseline.

### 2026-12-17 - STAGE2-010: Spec-3 baseline runs and report
- **Status**: Done 2026-12-17. 140 runs (15 seeds; Walker2d and Ant got the fourth block, seeds 15-19), 367 job-hours; final analysis 8388b8e; report `docs/stage2_baseline_report.md`.
- **Notes**: Aggregate AUC difference −0.002 [−0.070, +0.061]; Ant analytic arm slower (steps to threshold +582k, p = 0.002), consistent with ADR-014's halved forward incentive. Ant's interval is still 1.04 wide after the single extra block the spec allows.

### 2026-12-09 - STAGE2-009: Pilot and baseline on RL Zoo settings; pilot rerun
- **Status**: Resolved 2026-12-12. 24 runs done (two overnight laptop shutdowns, ~23:30 on 12-09 and 12-10, cost restarts); default arm reproduces RL Zoo (final IQM 2,808 / 3,797 / 6,066 / 1,790). Budgets Hopper 1,310,720, Walker2d 1,433,600, HalfCheetah 1,597,440, Ant 2,908,160 (bce2dbb); copied to the baseline config (gate 5, b4b2e80, review `.superpowers/sdd/2026-12-12-gate5/review.md`). Baseline estimate 361-410 job-h. Next: baseline on author's go-ahead
- **Description**: Pilot/baseline configs take ADR-019's settings (`docs/hyperparameters.md`), n_envs 1, Ant without cfrc_ext; old SB3-default pilot results in `studies/stage2_pilot/results/superseded_sb3_defaults/` (budgets void), raw runs in `data/superseded_sb3_defaults/`.
- **Notes**: The old pilot runs stay in the `stage2_pilot` MLflow experiment beside the new ones (tell them apart by `n_envs` / `ppo_kwargs` params). Review `.superpowers/sdd/2026-12-08-zoo-check/review-pilot.md`: text fixes only; zoo_check estimate ~27 h for the pilot at 4 jobs. Per-task step_cost_s set from zoo_check 4-job rates, because the timing formula's 1.3 concurrency factor ran 1.4-2.7x low.

### 2026-12-09 - STAGE2-008: Our pipeline reproduces RL Zoo PPO except tuned Hopper (standing-still trap)
- **Status**: Resolved 2026-12-09 (author): Hopper on RL Zoo's untuned entry reproduces, final 1,866/3,432/1,643, 983,040-step point 3,224/3,429/2,050 (~47 min per run, 3 jobs); all four tasks now reproduce (ADR-019, `docs/hyperparameters.md`). Next: rerun the pilot under these settings
- **Description**: `studies/stage2_zoo_check/` (default arm, v5, RL Zoo `ppo.yml` settings, n_envs 1, seeds 200-202, final at 1,024,000 steps, 30 episodes): Walker2d 3,109/4,554/1,796 (RL Zoo 3,479 +/- 822), HalfCheetah 4,825/6,166/5,505 (5,819 +/- 664), Ant (27-dim obs) 747/2,780/1,731 (1,327 +/- 452), Hopper 982/1,000/69 (2,410 +/- 10).
- **Notes**: Hopper policies stand still (1,000 steps, x moved <0.2 m, return = survival bonus). Plain SB3 with the same tuned settings does the same on Hopper-v5 (1,008, 998) and Hopper-v4 (1,004, 987), all 1,000-step episodes, so it is the settings, not our pipeline or v5. RL Zoo's +/- 10 is over one agent's episodes, not seeds. Wall time 76-139 min per run at 4 jobs.

### 2026-12-08 - STAGE2-007: Published PPO scores reproduce with plain SB3 (seed 0, 1M steps)
- **Status**: Done; author to choose the baseline's Ant observation and HalfCheetah hyperparameters
- **Description**: `studies/stage2_repro/` (no DARB code, RL Zoo `ppo.yml` settings): Ant-v5 default obs 259 +/- 264 (fails like our pipeline), Ant-v4 1,671 +/- 554, Ant-v5 with `include_cfrc_ext_in_observation=False` 1,172 +/- 750 (RL Zoo Ant-v3 1,327 +/- 452); HalfCheetah-v5 with RL Zoo tuned settings 6,754 +/- 1,020 (5,819 +/- 664).
- **Notes**: Ant's failure is the v5 contact-force observation (78 extra nonzero dims; zeros in v3), not our pipeline or rollout size. HalfCheetah's gap is hyperparameters. One seed each; ~54-64 min per run at 4 jobs.

### 2026-12-08 - STAGE2-006: Pilot vs published PPO; Ant n_envs=1 diagnostic
- **Status**: Awaiting author decision (keep SB3 defaults, adopt RL Zoo per-task PPO settings, or fix Ant's initial action noise only)
- **Description**: Pilot default arm vs RL Zoo PPO at 1M: Hopper 2,604-3,717 (2,410), Walker2d 844-4,434 (3,479), HalfCheetah ~1,900 (5,819; analytic arm 5,100-5,700 at 3M), Ant 263-454 (1,327). Ant diagnostic (`studies/stage2_ant_diag/`, n_envs 1, seed 100, 983,040 steps): final default 143, analytic 85, both fall from the standing-still 1,000, so rollout size is not the cause.
- **Notes**: Likely cause: SB3 default initial action std 1 gives Ant-v5 control cost ~2.06/step (ctrl_cost_weight 0.5, clipped actions) against healthy reward 1.0, so early termination pays; std 0.135 gives ~0.07. Diagnostic wall time ~4,940 s per run, 2 jobs.

### 2026-12-07 - STAGE2-005: Spec-3 gate 4, incremental tracker summaries
- **Status**: Built on `stage2/spec3-baseline`; awaiting controller review, then pilot re-timing
- **Description**: `IncrementalSummary` in `src/darb/tracker_log.py` replaces per-rollout `summarize` in `GradientTracker` and `plots.tracker_curves`; bit-for-bit equal to `summarize` (tests + Hopper/Ant pilot timing logs, 240 points, 0 mismatches).
- **Notes**: Fitted summary slope fell from ~3.3e-6 to ~1-2e-7 s/row; extra RAM ~8 B x 4 x n components per pooled step (~290-380 MB at 2,990,080 steps).

### 2026-12-07 - STAGE2-004: Spec-3 baseline module, pilot and baseline configs ready
- **Status**: Built on branch `stage2/spec3-baseline` (PR #4 https://github.com/jaydee829/DARB/pull/4); whole-branch review (gate 2) resolved 2026-12-07; PR #3 merged to main the same day. No pilot or baseline compute run yet
- **Description**: `darb.arm_study` module built; `studies/stage2_pilot/` and `studies/stage2_baseline/` configs and schedules ready (author's 2026-12-07 schedule: 7 jobs overnight and weekends, 2 low-priority jobs weekdays 06:00-17:00).
- **URL**: `docs/superpowers/specs/2026-12-07-stage2-baseline-design.md`, `tests/test_stage2_configs.py`
- **Notes**: Baseline budgets and per-task `step_cost_s` are null placeholders until copied by hand from `studies/stage2_pilot/results/budgets.csv`; pilot `step_cost_s` 0.002 is a placeholder until `timing.csv` exists; 7-job cap is judged on `timing.csv` `projected_peak_rss_mb` x 7 against ~7 GB (machine has 4 physical cores / 8 threads). Overhead rule stays > 0.5 as pre-registered; the pilot report states each task's margin (review: the linear summary fit may under-predict by 20-30%). IQM over 3 pilot seeds is the plain mean; report beside `n_improved`. Run `analyze` alone (3M-step tracker replay is slow and memory-heavy).

### 2026-12-04 - STAGE2-003: Spec 2 infrastructure and smoke timings (for spec 3's budget pilot)
- **Status**: Completed on branch `stage2/spec2-infrastructure` (PR #3 https://github.com/jaydee829/DARB/pull/3)
- **Description**: Passive gradient tracker, learning-curve eval, MLflow tracking, analysis, schedule-aware runner, Hopper smoke study (2 arms x 2 seeds x 16,384 steps, 4 envs).
- **URL**: ADR-018, `docs/superpowers/specs/2026-12-04-stage2-infrastructure-design.md`, `docs/superpowers/plans/2026-12-04-stage2-infrastructure.md`, `studies/stage2_smoke/results/`
- **Notes**: Callback overhead fraction 0.35 alone after the final-review fixes (14.63 s with vs 10.83 s without; before them 0.40, 0.36 and 0.41), measured at 16,384 steps only; likely grows with run length (per-rollout `summarize` over all rows). Per-run wall time 20.1–20.3 s with 2 jobs at once (before: 19.6–20.7 s; about 30% slower per step than alone). Step cost 0.00085 s/step alone. Whole smoke `all` took 1 min 46 s (both times).
- **Final-review fixes (2026-12-04)**: eval points now score the post-update policy (rollout start) and the final point always scores the saved model with `final_eval_episodes`; callback MLflow writes and the run end are lock-retried and non-fatal; runner projects running ends with the 1.25 margin and counts overruns throughout; tracker buffers preallocated; steps-to-threshold guard (`default_not_improved`) plus its paired interval and signed-rank. Smoke results regenerated: default final IQM 142.6 now exceeds its step-0 IQM, so steps to threshold is defined (threshold 140.9). The repo MLflow store keeps the 4 pre-fix `stage2_smoke` runs beside the 4 new ones (8 FINISHED). Report `.superpowers/sdd/2026-12-04-stage2-infrastructure/final-fix-report.md`. Spec 3's pilot must measure overhead at full length before committing compute. Smoke statistics (2 seeds) are plumbing checks only.

### 2026-12-02 - FUTURE: Ablation, K independent of k_gym
- **Status**: Idea (not scheduled)
- **Description**: Rerun the analytic and online DARB arms with a K that doesn't use the hand-tuned weights, e.g. the dissertation's max reward per type with each normalized term budgeted at 1. This changes the dense-vs-sparse balance, so it belongs with the sparse/dense direction (roadmap direction 5).
- **URL**: ADR-014 in `docs/project_notes/decisions.md`

### 2026-12-02 - STAGE2: Stage-2 structure agreed
- **Status**: In progress (spec 1 done, PR #2 https://github.com/jaydee829/DARB/pull/2; spec 2 implemented on `stage2/spec2-infrastructure` 2026-12-04, smoke run committed, PR #3 https://github.com/jaydee829/DARB/pull/3; spec 3 next)
- **Description**: Four specs in order: (1) analytic derivations, (2) MLflow + analysis + runner breaks + passive tracker, (3) baseline runs, (4) online DARB. See ADR-008 to ADR-012.
- **URL**: `docs/project_notes/decisions.md`

### 2026-12-02 - STAGE2-002: Adopt MLflow for training tracking
- **Status**: Implemented (2026-12-04, spec 2; smoke study logs 4 runs to `mlflow/mlflow.db`)
- **Description**: Log training runs, configs, metrics and provenance to MLflow; current `.meta.json`/`run.json` sidecars were designed to map onto a tracker.
- **URL**: ADR-018 in `docs/project_notes/decisions.md`, `src/darb/tracking.py`, `src/darb/experiment.py`, `studies/stage2_smoke/`
- **Notes**: Part of stage-2 spec 2 (ADR-008). Create the store and experiment in the parent before launching jobs (`bugs.md`, 2026-12-04).

### 2026-12-02 - STAGE2-001: Human-verifiable analytic gradients for MuJoCo tasks
- **Status**: Completed (2026-12-02; follow-ons 2026-12-03/04), merged to main via PR #2 (2026-12-04): https://github.com/jaydee829/DARB/pull/2
- **Description**: Derive max |ḟ_i| bounds for every MuJoCo component with sources tied to code lines (Gymnasium v5 env source, MuJoCo model XML), so reviewers can verify the dynamics; compare to empirical probes (`convergence.png`, `gradient_stats.csv`).
- **URL**: `docs/analytic_gradients.md` (citations checked against `docs/analytic_gradients_sources.yaml`), `studies/analytic_gradients/results/analytic_bounds.csv`, `studies/analytic_gradients/results/tightness.csv`, `docs/superpowers/specs/2026-12-02-analytic-gradients-design.md`
- **Notes**: Stage-2 spec 1 (ADR-008); analytic bounds from dynamics, not probes (ADR-010). Code in `src/darb/analytic/`. k_c ordering of the bound matches numerical in all tasks; Ant probe swaps ctrl and contact.
- **Final-review fix (2026-12-02)**: forward max|Δf| now covers the other legs' joints (3-point grid, top-3 refinement) and flight (A = M⁻¹); tightness.csv carries per-source K, k, raw weight. Walker2d forward max|Δf| 1.534 → 1.82, HalfCheetah 4.952 → 5.169, Ant 3.657 → 3.739. Still a finite-domain max: a 9000-point sample exceeds it by ≤0.17%.
- **Follow-on (2026-12-03): travel-limited joint ceilings (ADR-016)**: ceiling min(terminal, √(2αθ)); forward ranges Hopper ±400 → ±58.03, Walker2d ±2000 → ±232, Ant ±127.3 → ±13.31, HalfCheetah unchanged. Tightness drops K, k; new `dense_swing.csv` (diagnostic). ADR-014 K rule under revisit. Design `docs/superpowers/specs/2026-12-03-joint-travel-ceiling-design.md`, plan `docs/superpowers/plans/2026-12-03-joint-travel-ceiling.md`.
- **Follow-on 2 (2026-12-04): spring/gravity ceilings and pitch window (ADR-017)**: terminal = (actuator + spring + gravity)/damping; rigid-stop reach kept with stated Ant violations (reset transient excluded, steady state ≤ 15.18 vs 14.58); pitch window on Hopper/Walker2d. Forward ranges Hopper ±58.03 → ±40.46, Walker2d ±232 → ±174.1, HalfCheetah ±44.71 → ±120.6 (old terminal was not a bound), Ant unchanged. Slow rollout validation added (Ant joint check xfail strict). Design `docs/superpowers/specs/2026-12-03-soft-stop-and-pitch-window-design.md`, plan `docs/superpowers/plans/2026-12-03-soft-stop-and-pitch-window.md`.

### 2026-12-04 - Confirm the steps-to-threshold guard before spec 3
- **Status**: Resolved 2026-12-07 (author): guard kept; steps to convergence (own best 3-point trailing mean, 0.9 of own gain) added on every task, so step 0 can no longer count as a hit there.
- **Description**: Steps to threshold is now NaN for a task where the default arm's final IQM ≤ its step-0 IQM (`default_not_improved` in the comparison CSV); AUC unaffected. Confirm the guard, and whether step 0 should be excluded from hits (every arm shares the step-0 policy per seed), before spec 3 freezes the analysis.
- **URL**: ADR-018, spec Analysis section, `src/darb/analysis.py` (`default_improved`, `arm_comparison_rows`), final review Important 4

### 2026-12-04 - OPEN: Analytic-bounds items parked for the next regeneration
- **Status**: Open
- **Description**: `_PITCH_WINDOW_ASSUMPTION` (notes) should name the damping of the moving dofs, as the doc now does; the windowed forward range could take `min(v_max, v_window + max|Δf|)` (inert on Hopper/Walker2d today). Both change CSV notes or a formula, so they wait for the next regeneration.
- **URL**: `src/darb/analytic/bounds.py`, `docs/analytic_gradients.md` (pitch window section), PR #2 final review (2026-12-04)

### 2026-12-02 - OPEN: Theory items for the author
- **Status**: Open
- **Description**: Check Chapter IV training logs for Position-subtask gains (wrapper gives k = (1.979, 0.021), not printed (1,1)); choose a k_c-spread threshold (report §7); possible vs reachable range for Eq. 15.
- **Added 2026-12-04**: spec-1's `_OneStep` numerical check calls `set_state` (`mj_forward`), so on Ant its body `xpos` is consistent with `qpos`. In training, Gymnasium Ant's forward reward uses `xpos` lagged one substep (about 7e-3 gap in one sample; Hopper, Walker2d and HalfCheetah unaffected). Spec-1 code unchanged; the spec-2 shadow env copies full MjData and so matches training. **Decided 2026-12-07:** keep Gymnasium Ant-v5 as published (lagged `xpos` in the forward reward is the benchmark's behavior); no env or probe change, the small spec-1 probe gap stays documented.
- **URL**: `docs/theory_check.md`, `studies/env_selection/report.md`

### 2026-12-02 - OPEN: Stage-1 deferred provenance gaps
- **Status**: Open
- **Description**: Probe sidecars lack git sha/versions; stale checks compare config only (code changes reuse old probes); absolute `config_path` in sidecars; convergence figure line occlusion, seed 0 only.

### 2026-12-02 - STAGE1: Environment-selection study
- **Status**: Completed, merged to main via PR #1 (2026-12-02)
- **Description**: DARB package, probes, P1–P4 study, theory and cartpole checks, report recommending MuJoCo v5.
- **URL**: https://github.com/jaydee829/DARB/pull/1, `docs/superpowers/specs/2026-12-01-env-selection-design.md`, `studies/env_selection/report.md`


## Usage Tips

- Log completed work with a ticket/PR id, date, and link so history stays traceable.
- Keep descriptions to 1-2 lines; put longer context in the **Notes** field.
- Archive entries older than ~3 months by manual cleanup; this log is not automated.
