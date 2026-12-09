# Stage 2, spec 3: budget pilot and baseline runs (design)

Date: 2026-12-07. Status: approved by the author 2026-12-07. ADRs: 008 (spec split), 011 (seeds, budget, pairing),
012 (author's schedule), 014 (K), 018 (infrastructure).

## Intent

Spec 3 produces the baseline that spec 4's online DARB is judged against: the default-weights arm and the spec-1
analytic-DARB arm on Hopper-v5, Walker2d-v5, HalfCheetah-v5 and Ant-v5, 15 paired seeds each, with the passive
tracker logging in shadow mode and every arm evaluated on the same fixed episodes. Spec 4 reuses these seeds, so
everything shared (PPO settings, evaluation, wrappers, tracker) freezes when the baseline starts; changing it later
means rerunning the baseline.

Before the baseline, a pilot sets each task's step budget (ADR-011: "to convergence; final budget set from a
pilot") and measures the callbacks' overhead at full length (spec 2 measured it only at 16,384 steps, where it was
35%, and the tracker's per-rollout summary grows faster than linearly).

## Goals

- A general, tested study module that runs any arm-comparison study from a config: tasks x arms x seeds in one
  runner queue, per-task budgets, analysis and timing. The pilot, the baseline, the smoke study and spec 4 are
  configs of it.
- A pilot that fixes each task's budget by a rule written down here, before it runs.
- Full-length callback overhead per task, and a rule for what to do if it is too high.
- Baseline runs (2 arms x 4 tasks x 15 seeds) within the author's schedule, with per-task comparison tables and
  figures, a cross-task aggregate, and a short results report.

## Non-goals

- Online DARB (spec 4). The tracker stays passive.
- Hyperparameter tuning. PPO uses SB3 defaults on every task and arm (author, 2026-12-07). **Amended 2026-12-09
  (author, ADR-019):** PPO uses RL Zoo's published settings, one source for every task and arm; still no tuning of
  our own.
- A new K rule. ADR-014's k_gym-matched K stays (author, 2026-12-07); a survive-protecting K (a softer min = -1) is
  a possible later ablation.
- Mid-run resume (spec 2 decision).

## Anti-goals

- Pilot curves used as results. They only pick budgets.
- A budget, seed count or analysis definition chosen after seeing baseline results.
- Compute on code that has not passed review (ADR-007).

## Decisions

### Arms and tasks (fixed)

- Tasks: Hopper-v5, Walker2d-v5, HalfCheetah-v5, Ant-v5.
- Arms: `default` (env reward weights) and `analytic` (spec-1 `raw_weight` rows of
  `studies/analytic_gradients/results/analytic_bounds.csv`, K per ADR-014).
- Both arms run the tracker; the tracked dynamics depend on the policy, so arms are never pooled in tracker figures.

### PPO and evaluation (fixed; frozen for spec 4)

- ~~SB3 PPO defaults (the PPO paper's MuJoCo settings), `n_envs = 4` (8,192-step rollouts)~~, `VecNormalize` on
  observations and reward, CPU, 1 torch thread per job (author, 2026-12-07).
- **Amended 2026-12-09 (author, ADR-019):** RL Zoo `ppo.yml` at `eec15dc22e` per task (tuned Walker2d and
  HalfCheetah entries, untuned `mujoco-defaults` entry for Hopper and Ant), `n_envs = 1` (512- or 2,048-step
  rollouts), VecNormalize with the task's gamma, Ant-v5 without `cfrc_ext` in the observation. The SB3-default pilot
  missed the published scores on Ant and HalfCheetah; these settings reproduce them on all four tasks. Per-value
  provenance: `docs/hyperparameters.md`.
- Evaluation: 5 episodes every 40,960 steps (5 rollouts; **amended 2026-12-09, ADR-019:** 20 or 80 rollouts), plus a final point at the budget with 30 episodes; fixed
  episode seeds shared by every arm and seed (spec-2 `LearningCurveEval`). Evaluation steps are not training steps
  and do not count toward the budget (author, 2026-12-07). (Claude's call on 5 and 30.)
- Budgets are whole multiples of the rollout (8,192; **amended 2026-12-09, ADR-019:** 512 or 2,048) and of the eval cadence (40,960), so the last periodic eval
  point and the final point coincide. (Claude's call; `run_job` already rejects non-rollout budgets.)

### Pilot (fixed)

- Both arms, all four tasks, seeds 100, 101, 102 (disjoint from the baseline's 0-14, so the pilot spends no baseline
  seed), 3,000,000 steps rounded down to a multiple of 40,960 (2,990,080), full tracker and evaluation.
- **Budget rule** (per task, author 2026-12-07: per-task budgets): for each arm, take the IQM over pilot seeds of
  steps to convergence (spec-2 definition: first eval step where a seed's 3-point trailing mean reaches step-0 +
  0.9 x (its best trailing mean - step-0); seeds that never improve count at the pilot length). The task's budget is
  the smallest multiple of 40,960 at or above max over arms of that IQM / 0.8, so each arm has at least 20% of the
  run after converging. Capped at the pilot length; a capped task is flagged as "not converged within 3M" in the
  pilot report. (Claude's call on 0.8.)
- The `budget` command writes `budgets.csv` (task, per-arm IQM steps to convergence, budget, capped flag). The
  baseline config copies the numbers in by hand, so the frozen budgets sit in a reviewed file.
- **Compute check:** after the pilot, Claude estimates the baseline's wall time from the pilot's per-step costs at
  the planned concurrency and reports it with the budgets. If it does not fit the schedule within a few days
  (author, 2026-12-07), Claude stops and asks before the baseline (the author decides: fewer seeds per block, lower caps, or
  accept).

### Overhead (fixed)

- `timing` runs **before the pilot**, per task: one default-arm run at 983,040 steps (the 40,960 multiple nearest
  1M) with the full callbacks and one without, run alone, as spec 2's timing did. The with-callbacks run also records
  the wall time of each rollout's summary, so the summary's growth with run length is measured, not assumed.
  Written to `timing.csv`. (Claude's call on the order.)
- The rule is judged at the pilot length, not at 1M: overhead at 2,990,080 steps is projected from the measured
  per-step callback cost plus the summary cost fitted against rows so far (it recomputes over all rows, so the fit
  is linear in rows per summary, quadratic in total). (Claude's call: a long run alone per task would cost more
  hours than the fit saves.)
- **Rule:** if any task's projected overhead fraction at the pilot length exceeds 0.5, the tracker's per-rollout summaries are made incremental
  (each rollout updates running statistics instead of recomputing over all rows so far) before the baseline. The
  incremental version must reproduce the current summaries exactly on the spec-2 test logs and on one pilot log
  (max, decayed max and ranges bit-for-bit; percentiles to float tolerance if a streaming method is needed, stated
  in the code), and passes review before the pilot runs. The tracker stays passive, so this change does not alter
  training.

### Seeds (fixed; ADR-011 rule written down)

- Baseline seeds run in blocks 0-4, 5-9, 10-14; all three blocks run.
- A fourth block (15-19) is added for a task only if, after 15 seeds, the 95% paired bootstrap interval on that
  task's AUC IQM difference (analytic - default), on the normalized scale (default step-0 IQM -> 0, default final
  IQM -> 1), is wider than 0.25. The decision uses interval width only, never the sign or size of the difference.
  (Claude's call on 0.25; author agreed to the rule's shape 2026-12-07.)
- **Normalization guard** (Claude's call; fixed before any result): where the default arm does not improve on a task
  (final IQM at or below step-0 IQM, spec-2 `default_not_improved`), that task's normalization uses the larger of
  the two arms' final IQMs as the 1 point. If neither arm improves, the task is left out of the cross-task aggregate
  (reported per task only) and gets the fourth seed block, since no width on the normalized scale exists.

### Study module (approach chosen by the author, 2026-12-07)

- New package module `darb.arm_study`, general to any arm-comparison study and named for no study; run as
  `uv run python -m darb.arm_study {train,analyze,timing,budget,all} --config studies/<name>/config.yaml`, with the
  spec-2 flags (`--seeds`, `--jobs`, `--schedule`).
- It absorbs the smoke study's `run.py` logic (`Study`, `load_study`, `check_run`, `cmd_train`, `cmd_analyze`,
  `cmd_timing`) and generalizes it to a list of tasks, each with its own budget (and optional per-task env kwargs
  and step-cost estimate). One runner queue holds every (task, arm, seed) job, so the schedule's job cap covers the
  whole study.
- `analyze` writes per-task outputs (comparison table rows with a `task` column, learning curves, tracker figures)
  and, with more than one task, the cross-task aggregate from spec 2 (stratified bootstrap, normalized per task).
- `studies/stage2_smoke/` becomes a config of the module (its `run.py` removed); its tests keep exercising the same
  code. If the run-settings schema changes, the smoke runs are retrained (4 runs, under a minute each) rather than
  kept backward compatible; training is bitwise deterministic per seed (`test_train_ppo_is_deterministic`), so the
  regenerated comparison numbers must equal the committed ones. (Claude's call.)
- New study folders: `studies/stage2_pilot/` and `studies/stage2_baseline/` (config, schedule, results;
  `data/` gitignored). MLflow experiments `stage2_pilot` and `stage2_baseline` in the repo store.
- Name note: `darb.study` already holds stage-1 probe aggregation and is left alone.

### Schedule (author, 2026-12-07; ADR-012)

- Overnight (17:00-06:00) and weekends: full use of the machine. Weekdays 06:00-17:00: background only, as low-priority
  jobs (the author uses the machine then).
- Wall time: the baseline may take a few days; the pilot fits in a night or two.
- Job caps (Claude's call): 7 jobs at full use (8 logical CPUs, one left for the OS and the runner), 2 low-priority
  jobs in background windows. The timing runs record peak memory per job; if 7 jobs would not fit in the ~7 GB of
  RAM at pilot or baseline length, the full-use cap drops to what fits, stated in the schedule file. Treating
  weekends as full use reads "overnight" plus "work hours" as weekday work hours; the schedule file is the one place
  to change that.
- `studies/stage2_pilot/schedule.yaml` and `studies/stage2_baseline/schedule.yaml` encode this; runs never outstay a
  window (spec-2 runner).

### Tracker settings (frozen)

- `half_life` = 100,000 pooled transitions (about 12 rollouts of 8,192; **amended 2026-12-09, ADR-019:** env steps of one env, about 49 rollouts of 2,048 or
  195 of 512), the decayed max's memory for spec 3's
  summaries. The raw logs keep every row, so spec 4 replays any half-life offline; this value only sets the
  MLflow/figure diagnostic. It stays in the stale-run check: changing it after the baseline starts means
  re-summarizing, which is offline, but the check would also force retraining, so it is fixed now. (Claude's call;
  the smoke study's 10,000 was sized for 16k-step runs.)

### Reporting

- `docs/stage2_baseline_report.md`: per-task AUC (headline), final return, steps to threshold and steps to
  convergence with paired intervals and signed-rank tests; the cross-task aggregate; learning curves and tracker
  figures; the ADR-014 costs (analytic arm's more negative per-step dense minimum, Ant's halved forward incentive)
  next to the results; pilot budgets and overhead; seed-block decisions. Results are reported as they come out,
  with no reinterpretation of pre-registered definitions.

## Order and gates

1. Build `darb.arm_study`, port the smoke study, add the pilot and baseline configs (baseline budgets left as
   placeholders that `load_study` refuses to run). Smoke study end to end through the module.
2. Whole-branch review, resolved (ADR-007), before the pilot.
3. Pilot (`train`, `budget`) and `timing`, within the author's schedule. Report budgets, overhead and the compute
   estimate to the author.
4. If overhead > 0.5: incremental summaries, tested and reviewed.
5. Copy budgets into the baseline config; review of the config diff.
6. Baseline in seed blocks, within the schedule; fourth-block check after block 3.
7. `analyze`, report.

## Left to the builder

- Internal structure of `darb.arm_study` beyond the command names and config semantics above.
- Exact config schema (keep the smoke config's keys where they still apply; per-task keys under a `tasks` mapping).
- How `budget` handles an arm with fewer finished pilot seeds than configured (refuse, naming the missing runs, is
  the expected behavior).
