# Stage 2, spec 3: arm-study module, pilot and baseline configs (implementation plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A general `darb.arm_study` module that runs any arm-comparison study from a config (multi-task, per-task
budgets, train / analyze / timing / budget), with the smoke study ported to it and the pilot and baseline configs and
schedules ready for review.

**Architecture:** `studies/stage2_smoke/run.py` is split into a package `src/darb/arm_study/` (config, training and
analysis commands, timing, budget, CLI) and generalized from one `env_id` to a `tasks` mapping. Pure statistics
(normalization guard, normalized AUC difference, cross-task aggregate, budget rule, overhead projection) go in
tested pure functions; the commands only wire files to them. The tracker gains a per-rollout summary timer.

**Tech Stack:** Python 3.12, uv, stable-baselines3 PPO, gymnasium MuJoCo v5, numpy/scipy/pandas, matplotlib,
MLflow (sqlite), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-07-stage2-baseline-design.md` (approved 2026-12-07). Also read the spec-2
design `docs/superpowers/specs/2026-12-04-stage2-infrastructure-design.md` (analysis definitions, runner) and
`studies/stage2_smoke/run.py` (the code being generalized).

**Scope:** spec gates 1 and 2 (build, port, configs; whole-branch review). No pilot, timing or baseline compute: only
smoke-sized runs (the smoke study, test runs of a few thousand steps).

## Global Constraints

- Run as `uv run python -m darb.arm_study {train,analyze,timing,budget,all} --config studies/<name>/config.yaml`,
  flags `--seeds`, `--jobs`, `--schedule`, plus `--tasks` (comma list; default every configured task). `all` runs
  train, analyze, timing in that order (budget is run explicitly; Claude's call).
- The module is named for no study. `darb.study` (stage-1 probe aggregation) is left alone.
- PPO: SB3 defaults, `n_envs: 4`, `ppo_kwargs: {}`, CPU, `torch_threads: 1`.
- Pilot: seeds `[100, 101, 102]`, every task `total_timesteps: 2990080`, `timing_timesteps: 983040`.
- Evaluation: `eval_every: 40960`, `eval_episodes: 5`, `final_eval_episodes: 30`. Budgets are multiples of 40,960.
- Budget rule: smallest multiple of `eval_every` at or above (max over arms of IQM steps to convergence) / 0.8,
  capped at the pilot length, `capped` flag when the cap binds.
- Overhead rule: projected overhead fraction at the task budget > 0.5 means incremental summaries before the pilot.
- Seed-block rule: fourth block if the 95% paired bootstrap CI width of the normalized AUC IQM difference > 0.25, or
  if neither arm improves. Normalization guard as the spec states it.
- `half_life: 100000` in the pilot and baseline configs; the smoke config keeps 10000.
- MLflow experiments `stage2_pilot`, `stage2_baseline`; study folders `studies/stage2_pilot/`,
  `studies/stage2_baseline/` (`data/` already gitignored by `studies/*/data/`).
- Schedule: weekdays 06:00-17:00 at most 2 jobs, low priority; all other times 7 jobs.
- Figures follow the house style already in `darb.plots` (do not restyle).
- No CoRL dependency; never use `dubins-rl`. Google docstrings, type hints, ruff, ty clean. Commit per task with the
  trailer lines `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01N521vmTKYNHjxuvnKYwTfK`. Do not push.

## Review Focus

1. A study where one arm of one task is missing a seed (a failed or stopped job): `analyze` and `budget` must stop
   and name the task, arm and seeds, never mispair or silently shrink. Tests in Tasks 4 and 6.
2. Running the baseline config before budgets are copied in: `load_study` refuses, naming the tasks whose budget is
   a placeholder, before any job or MLflow store is created. Test in Task 2.
3. `--tasks` with a name not in the config: error listing the configured tasks. Test in Task 7.
4. Analyze replay cost at 3M steps (the tracker figures replay `summarize`, quadratic in run length):
   `tracker_plot_every` must be a positive multiple of the rollout, rejected at load otherwise. Test in Task 2.
5. Re-running `timing --tasks X` keeps the other tasks' rows in `timing.csv`. Test in Task 5.

---

### Task 1: Tracker records per-rollout summary wall time

**Files:**
- Modify: `src/darb/callbacks.py` (`GradientTracker._on_rollout_end`, `_on_training_end`)
- Test: `tests/test_experiment.py`

**Interfaces:**
- Produces: every run dir made by `run_job` holds `summary_timing.csv`, columns `rows,summary_s` (rows = per-env rows
  summarized, one line per rollout whose summary ran). `GradientTracker.summary_times: list[tuple[int, float]]`.
  Constant `SUMMARY_TIMING = "summary_timing.csv"` in `darb.callbacks`.

- [ ] **Step 1: Write the failing test** `test_run_job_writes_summary_timing` using the existing `_job`/`store`
  fixtures (a budget of 2 rollouts): `summary_timing.csv` exists in the run dir, has 2 rows, `rows` equals
  `[n_steps, 2 * n_steps]`, and every `summary_s > 0`.
- [ ] **Step 2: Run** `uv run pytest tests/test_experiment.py::test_run_job_writes_summary_timing -q`. Expected: FAIL
  (file missing).
- [ ] **Step 3: Implement**: time the `summarize` call with `time.perf_counter()` around it only (not the MLflow
  write), append `(rows, seconds)`, and write the CSV beside `out_path` in `_on_training_end` (empty file with header
  if no summary ran). The tracker stays passive: nothing about training changes.
- [ ] **Step 4: Run** the new test and `uv run pytest tests/test_callbacks.py tests/test_training.py -q`. Expected:
  PASS (the determinism test still passes).
- [ ] **Step 5: Commit** `feat(tracker): record each rollout's summary wall time`.

### Task 2: Study config for many tasks

**Files:**
- Create: `src/darb/arm_study/__init__.py`, `src/darb/arm_study/config.py`
- Test: `tests/test_arm_study_config.py`

**Interfaces:**
- Consumes: `darb.provenance.REPO_ROOT, write_meta, write_table`; `darb.tracker_log.VARIANTS`;
  `darb.experiment.rollout_size(n_envs, ppo_kwargs)`; `darb.training.RUN_INFO`.
- Produces (re-exported from `darb.arm_study`):
  - `DEFAULT_ARM = "default"`, `ANALYTIC_WEIGHTS = "analytic_raw_weight"`, `SETTINGS_KEYS` (unchanged from run.py),
    `StaleRunError`, `check_run(run_dir: Path, kwargs: dict) -> None` (moved unchanged).
  - `@dataclass Study` with fields `cfg, config_path, data, results, analytic_csv, mlflow_root` and:
    `tasks -> list[str]` (config order), `budget(task: str) -> int`, `rollout -> int`,
    `step_cost_s(task: str) -> float` (task key, else top-level), `timing_timesteps(task: str) -> int` (task key,
    else top-level, else the budget), `run_dir(task, arm, seed) -> Path` (`data/runs/{task}/{arm}/seed{seed}`),
    `arm_weights(task, arm) -> dict[str, float] | None`, `job_kwargs(task, arm, seed) -> dict[str, Any]` (same keys
    and values as run.py's, with `env_id=task`, `total_timesteps=budget(task)`, `env_kwargs` = the task's
    `env_kwargs` or `{}`), `table(df, name)`, `figure(fig, name)` (name may contain `/`; parents created).
  - `load_study(config_path: Path) -> Study`.
- Config schema (top level): `experiment, data_dir, results_dir, mlflow_root, analytic_csv, arms, seeds, n_envs,
  ppo_kwargs, eval_every, eval_episodes, final_eval_episodes?, eval_seed_base?, half_life, jobs, torch_threads,
  poll_s, step_cost_s, timing_timesteps?, tracker_plot_arm, tracker_plot_variant, tracker_plot_every?,
  budget_headroom (0.8), overhead_limit (0.5), extra_block_width (0.25), tasks`. `tasks` maps env id to
  `{total_timesteps: int | null, env_kwargs?: {}, step_cost_s?: float, timing_timesteps?: int}`. The old top-level
  `env_id`, `total_timesteps`, `env_kwargs` keys are gone; `load_study` rejects them by name so an old config fails
  loudly.

- [ ] **Step 1: Write failing tests** (build small configs in `tmp_path` with a helper `write_cfg(tmp_path, **over)`
  pointing `analytic_csv` at the repo's `studies/analytic_gradients/results/analytic_bounds.csv`):
  - `test_job_kwargs_per_task`: two tasks (Hopper-v5 16384, Walker2d-v5 32768); `job_kwargs("Walker2d-v5",
    "analytic", 3)` has `env_id == "Walker2d-v5"`, `total_timesteps == 32768`, `seed == 3`, weights equal to the
    Walker2d `raw_weight` rows (forward 0.9948170679, ctrl 0.3018145622), `out_dir` ending
    `runs/Walker2d-v5/analytic/seed3`; `default` arm weights are None.
  - `test_placeholder_budget_refused`: `total_timesteps: null` on Ant-v5 and Walker2d-v5 → `load_study` raises
    `ValueError` whose message contains `"placeholder"`, `"Ant-v5"` and `"Walker2d-v5"`; `tmp_path / "data"` does not
    exist afterwards.
  - `test_budget_must_be_eval_multiple`: budget 16384 with `eval_every: 8192, ppo_kwargs: {n_steps: 1024}` loads;
    budget 12288 raises naming the task; `eval_every: 6144` (not a multiple of the 4096 rollout) raises.
  - `test_tracker_plot_every_must_be_whole_rollouts`: 8192 loads; 0, -8192 and 10000 raise; absent defaults to the
    rollout.
  - `test_old_single_task_keys_rejected`: a config with top-level `env_id` raises naming `env_id` and `tasks`.
  - `test_unknown_task_in_analytic_csv`: an analytic arm on a task with no rows raises (existing behavior, now per
    task) when `arm_weights` is called.
  - Move `test_smoke_settings_store_analytic_csv_relative_to_repo_root` here from `tests/test_experiment.py` as
    `test_settings_store_analytic_csv_relative_to_repo_root`, against a tmp config whose `analytic_csv` resolves to
    the repo's file: the stored path is `studies/analytic_gradients/results/analytic_bounds.csv`, and an absolute
    path from another checkout makes `check_run` raise `StaleRunError` matching `tracker`. Delete the old test and
    `_smoke_module` from `tests/test_experiment.py`.
  - `test_stale_run_detected_per_task`: write a run.json for Hopper from `job_kwargs`; changing only Walker2d's
    budget leaves Hopper's `check_run` passing; changing Hopper's raises `StaleRunError` matching `total_timesteps`.
- [ ] **Step 2: Run** `uv run pytest tests/test_arm_study_config.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `config.py` by moving `Study`, `load_study`, `check_run`, `_repo_relative`, `_norm` out
  of run.py and generalizing as above. Validation in `load_study`: existing checks, plus: `tasks` non-empty;
  placeholder budgets (all named in one error); each budget a positive multiple of `eval_every`; `eval_every` a
  positive multiple of `rollout`; `tracker_plot_every` a positive multiple of `rollout`. Leave run.py in place
  (Task 7 removes it).
- [ ] **Step 4: Run** the tests. Expected: PASS. `uv run ruff check src tests && uv run ty check`.
- [ ] **Step 5: Commit** `feat(arm_study): multi-task study config`.

### Task 3: Normalization guard, normalized AUC difference, cross-task aggregate

**Files:**
- Modify: `src/darb/analysis.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Consumes: existing `iqm, auc, normalize, paired_bootstrap_iqm_diff, stratified_bootstrap_iqm,
  paired_stratified_bootstrap_iqm_diff`.
- Produces:
  - `normalization_points(curves_by_arm: Mapping[str, np.ndarray], default_arm: str) -> tuple[float, float] | None`:
    `(start, top)` with `start` = default step-0 IQM; `top` = default final IQM if it is above `start`, else the
    largest final IQM over all arms if that is above `start`, else None (neither improves).
  - `per_seed_scores(curves: np.ndarray, steps: np.ndarray, budget: int) -> dict[str, np.ndarray]`: keys `"auc"`
    (per-seed `auc`) and `"final"` (`curves[:, -1]`).
  - `seed_block_row(curves_by_arm, steps, budget, default_arm, arm, max_width, n_resamples=N_RESAMPLES,
    rng_seed=RNG_SEED, ci=CI) -> dict`: keys `arm, norm_start, norm_top, norm_auc_diff, norm_auc_diff_low,
    norm_auc_diff_high, norm_auc_ci_width, neither_improved, add_block`. When neither improves the numeric keys are
    NaN and `add_block` is True; otherwise `add_block = width > max_width`.
  - `aggregate_rows(tasks: Mapping[str, tuple[np.ndarray, Mapping[str, np.ndarray], int]], default_arm: str,
    n_resamples=..., rng_seed=..., ci=...) -> list[dict]`: `tasks` maps task to `(steps, curves_by_arm, budget)`.
    One row per (metric in `auc`, `final`) x arm with keys `metric, arm, iqm, low, high, diff, diff_low, diff_high,
    n_tasks, excluded_tasks` (`diff*` NaN for the default arm; `excluded_tasks` a `;`-joined sorted string, empty
    when none). Scores are normalized per task with that task's `normalization_points`; tasks returning None are
    excluded.

- [ ] **Step 1: Write failing tests**:
  - `test_normalization_points_default_improves`: default curves start IQM 10, final IQM 50 → `(10, 50)`.
  - `test_normalization_points_guard_uses_better_arm`: default final ≤ start (start 10, final 8), analytic final 30 →
    `(10, 30)`.
  - `test_normalization_points_neither_improves`: both finals ≤ 10 → None.
  - `test_seed_block_row_width_rule`: hand-built curves where the normalized paired diff is constant across seeds
    (zero-width CI) → `add_block` False, width 0; widely spread diffs with `max_width=0.25` → width > 0.25 and
    `add_block` True; assert `norm_auc_diff` equals `iqm(normalize(a_auc)) - iqm(normalize(d_auc))` computed in the
    test.
  - `test_seed_block_row_neither_improved_adds_block`: flat curves → `neither_improved` True, `add_block` True, width
    NaN.
  - `test_aggregate_excludes_tasks_without_scale`: two tasks, one with neither arm improving → every row has
    `n_tasks == 1`, `excluded_tasks == "B"`; the default arm's `auc` and `final` IQM on a task whose default runs
    exactly 0 → 1 in normalized units match `stratified_bootstrap_iqm` called directly on the normalized scores.
- [ ] **Step 2: Run** `uv run pytest tests/test_analysis.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the four functions; `seed_block_row` uses `paired_bootstrap_iqm_diff` on normalized
  per-seed AUC; `aggregate_rows` uses `stratified_bootstrap_iqm` and `paired_stratified_bootstrap_iqm_diff`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(analysis): normalization guard, seed-block width rule, cross-task aggregate`.

### Task 4: train and analyze commands

**Files:**
- Create: `src/darb/arm_study/commands.py`
- Test: `tests/test_arm_study_commands.py`

**Interfaces:**
- Consumes: Task 2's `Study`; Task 3's `seed_block_row`, `aggregate_rows`; existing `arm_comparison_rows`,
  `load_eval_curves`, `plot_learning_curves`, `plot_df_vs_bound`, `plot_kc_error`, `tracker_curves`,
  `analytic_reference`, runner `Job, Schedule, estimate_duration, run_queue`, `run_job`,
  `get_or_create_experiment`.
- Produces:
  - `cmd_train(study: Study, tasks: Sequence[str], seeds: Sequence[int], jobs: int | None,
    schedule_path: Path | None) -> None`: one queue over every (task, arm, seed) without a complete run; stale check
    per existing run; `estimate_duration(task, study.budget(task), finished, study.step_cost_s(task))`; rest as
    run.py (store created before jobs, `SystemExit` naming incomplete runs as `task/arm/seedN`).
  - `arm_run_dirs(study: Study, task: str) -> dict[str, list[Path]]`: run.py's `_arm_run_dirs` per task; the seed
    mismatch error names the task, the arm and the seeds missing relative to the union over arms.
  - `cmd_analyze(study: Study, tasks: Sequence[str]) -> None`. Outputs: `results/comparison.csv` (rows of every task,
    `task` first column); `results/seed_blocks.csv` (one `seed_block_row` per task x non-default arm, `task` first);
    `results/aggregate.csv` only when more than one task was analyzed; per task `results/{task}/learning_curves.png`,
    `df_vs_bound.png`, `kc_error.png`. Tracker replay uses `every = tracker_plot_every // n_envs` rows. With
    `--tasks`, the CSVs hold only the analyzed tasks (analysis is cheap to rerun on all; Claude's call).

- [ ] **Step 1: Write failing tests.** No training: a helper `fake_run(study, task, arm, seed, returns)` writes a
  run dir with `run.json` (the `SETTINGS_KEYS` of `study.job_kwargs`, plus `wall_time_s`) and an `eval.csv`
  (`step, episode, seed, return`, steps `0, eval_every, ..., budget`). Task 6 reuses it, so put it in
  `tests/arm_study_fakes.py`. Tracker figures are covered by the slow smoke test in Task 7.
  - `test_arm_run_dirs_names_missing_seed`: default seeds 0-2, analytic 0 and 2 on Walker2d → `ValueError` matching
    `Walker2d-v5`, `analytic` and `[1]`.
  - `test_cmd_train_queues_every_task_arm_seed`: monkeypatch `darb.arm_study.commands.run_queue` to capture the
    queue; 2 tasks x 2 arms x 2 seeds with one run already complete → 7 jobs, each `est_duration_s ==
    budget * step_cost_s(task)` (per-task `step_cost_s` override on one task honored).
  - `test_comparison_and_seed_blocks_have_task_rows`: fabricated curves for 2 tasks, monkeypatch the tracker-figure
    step out (`commands._tracker_figures` to a no-op) → `comparison.csv` and `seed_blocks.csv` each have one row per
    task with `task` values in config order; `aggregate.csv` exists with metrics `{auc, final}`; with one task
    analyzed, `aggregate.csv` is not written.
- [ ] **Step 2: Run** `uv run pytest tests/test_arm_study_commands.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** by moving `cmd_train`, `_arm_run_dirs`, `cmd_analyze` from run.py and generalizing;
  factor the tracker figures into `_tracker_figures(study, task, dirs) -> None`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(arm_study): train and analyze over many tasks`.

### Task 5: timing with summary-cost projection and peak memory

**Files:**
- Create: `src/darb/arm_study/timing.py`
- Test: `tests/test_arm_study_timing.py`

**Interfaces:**
- Consumes: Task 1's `SUMMARY_TIMING`; Task 2's `Study`; `run_job`, `train_ppo`, `RUN_INFO`.
- Produces:
  - `project_overhead(with_s: float, without_s: float, measured_steps: int, summary_rows: np.ndarray,
    summary_s: np.ndarray, rollout_rows: int, n_envs: int, target_steps: int) -> dict[str, float]` with keys
    `summary_s_total, fit_intercept_s, fit_slope_s_per_row, projected_overhead_frac`. Algorithm (fixed by the spec):
    ```
    a, b = intercept, slope of least-squares line summary_s ~ rows          (np.polyfit deg 1)
    c = (with_s - without_s - sum(summary_s)) / measured_steps              # non-summary callback cost per step
    R = target_steps // (rollout_rows * n_envs)
    projected_summary = sum(a + b * k * rollout_rows for k in 1..R)
    projected_without = without_s * target_steps / measured_steps
    projected_overhead_frac = (c * target_steps + projected_summary) / projected_without
    ```
  - `cmd_timing(study: Study, tasks: Sequence[str]) -> None`: per task, the default arm, seed 0, at
    `study.timing_timesteps(task)`, into `data/timing/{task}/` (removed first), MLflow store under it. Each of the two
    runs (full `run_job`; bare `train_ppo`) executes in its own `multiprocessing.get_context("spawn")` child that
    writes `resource.getrusage(RUSAGE_SELF).ru_maxrss / 1024` (MB, Linux KiB) to a JSON file; a nonzero exit code
    raises naming the task. Row keys: `task, arm, seed, total_timesteps, n_envs, with_callbacks_s, without_s,
    overhead_frac, summary_s_total, fit_intercept_s, fit_slope_s_per_row, projected_timesteps,
    projected_overhead_frac, over_limit, peak_rss_mb, peak_rss_mb_without` with `projected_timesteps =
    study.budget(task)` and `over_limit = projected_overhead_frac > overhead_limit`. `timing.csv` keeps existing rows
    of tasks not in `tasks`, replaces the rest, in config task order.

- [ ] **Step 1: Write failing tests**:
  - `test_project_overhead_exact`: `summary_rows = 2048 * [1, 2, 3, 4]`, `summary_s = 1e-6 * summary_rows`,
    `with_s = 15.02048`, `without_s = 10.0`, `measured_steps = 32768`, `rollout_rows = 2048`, `n_envs = 4`,
    `target_steps = 65536` → `fit_slope_s_per_row ≈ 1e-6`, `fit_intercept_s ≈ 0`, `summary_s_total ≈ 0.02048`,
    `projected_overhead_frac ≈ 0.5036864` (rel 1e-9).
  - `test_project_overhead_at_measured_length_matches_measured`: `target_steps == measured_steps` gives
    `with_s / without_s - 1` (any noisy summary samples that lie exactly on a line).
  - `test_timing_keeps_other_tasks_rows`: monkeypatch the child-run helper (`timing._run_child`) to return fixed wall
    times, peaks and a fabricated `summary_timing.csv`; pre-write `timing.csv` with a Walker2d row; run
    `cmd_timing(study, ["Hopper-v5"])` → both rows present, Walker2d's unchanged, Hopper first (config order).
- [ ] **Step 2: Run** `uv run pytest tests/test_arm_study_timing.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**; `_run_child(fn_name: str, kwargs: dict, out_json: Path) -> dict` is the spawn wrapper
  (a module-level target, so spawn can import it).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(arm_study): timing projects summary overhead to the budget and records peak memory`.

### Task 6: budget command

**Files:**
- Create: `src/darb/arm_study/budget.py`
- Test: `tests/test_arm_study_budget.py`

**Interfaces:**
- Consumes: Task 2's `Study`; Task 4's `arm_run_dirs`; `load_eval_curves`, `steps_to_convergence`, `iqm`.
- Produces:
  - `task_budget(convergence_iqm: Mapping[str, float], multiple: int, headroom: float, cap: int) -> tuple[int,
    bool]`: `need = max(values) / headroom`; budget = smallest positive multiple of `multiple` ≥ `need` (a relative
    tolerance of 1e-9 so exact multiples are not bumped by float error), at least one `multiple`; if it exceeds
    `cap`, return `(cap, True)`.
  - `cmd_budget(study: Study, tasks: Sequence[str]) -> None`: for each task, every configured seed of every arm must
    have a complete run; otherwise `SystemExit` naming every missing `task/arm/seedN`. Writes `results/budgets.csv`
    with `task`, per arm `{arm}_convergence_iqm` and `{arm}_n_improved`, `budget`, `capped`, `pilot_timesteps`, and
    `step_cost_s` (mean over the task's pilot runs of `wall_time_s / total_timesteps`, measured under the pilot's
    concurrency, for the baseline config's runner estimates).

- [ ] **Step 1: Write failing tests**:
  - `test_task_budget_rounds_up_to_multiple`: `{"default": 1_000_000, "analytic": 600_000}`, 40960, 0.8, 2_990_080
    → `(1_269_760, False)`.
  - `test_task_budget_exact_multiple_not_bumped`: `{"default": 98_304}` → `(122_880, False)`.
  - `test_task_budget_capped`: `{"default": 2_800_000}` → `(2_990_080, True)`.
  - `test_task_budget_at_least_one_multiple`: `{"default": 0.0}` → `(40_960, False)`.
  - `test_cmd_budget_refuses_missing_seed`: fabricated runs (as in Task 4) with analytic seed 101 missing on Hopper
    → `SystemExit` whose message contains `Hopper-v5/analytic/seed101`; no `budgets.csv` written.
  - `test_cmd_budget_writes_row`: fabricated curves where every seed converges at 81,920 (both arms), pilot length
    163,840, `eval_every` 40,960 → budget 122,880, `capped` False, `default_n_improved == 3`.
- [ ] **Step 2: Run** `uv run pytest tests/test_arm_study_budget.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(arm_study): budget rule from pilot steps to convergence`.

### Task 7: CLI, smoke study port, docs

**Files:**
- Create: `src/darb/arm_study/__main__.py`
- Modify: `studies/stage2_smoke/config.yaml`, `tests/test_experiment.py`, `CLAUDE.md`, `AGENTS.md`,
  `docs/project_notes/key_facts.md`
- Delete: `studies/stage2_smoke/run.py`
- Regenerate: `studies/stage2_smoke/results/` (figures move to `results/Hopper-v5/`)
- Test: `tests/test_arm_study_cli.py`

**Interfaces:**
- Consumes: Tasks 2, 4, 5, 6.
- Produces: `main(argv: Sequence[str] | None = None) -> None` in `darb.arm_study.__main__` (argparse as run.py's,
  `--config` required, `--tasks` parsed into a list and checked against `study.tasks`).

- [ ] **Step 1: Write failing tests**:
  - `test_unknown_task_rejected`: `main(["analyze", "--config", cfg, "--tasks", "Hoper-v5"])` → `SystemExit` whose
    message names `Hoper-v5` and lists `Hopper-v5`.
  - `test_all_runs_train_analyze_timing_in_order`: monkeypatch the three command functions to record calls → order
    `["train", "analyze", "timing"]`; `budget` is not called.
  - Update `test_smoke_study_end_to_end` (slow) to call `[sys.executable, "-m", "darb.arm_study", "all",
    "--config", config]`, write the tiny budget under `tasks: {Hopper-v5: {total_timesteps: 4096}}`, set
    `tracker_plot_every: 1024`, and expect `comparison.csv`, `seed_blocks.csv`, `timing.csv` at the results root and
    `Hopper-v5/{learning_curves,df_vs_bound,kc_error}.png` (it still lists the figures removed in spec 2's
    consolidation, so it currently fails); assert `aggregate.csv` is absent and `timing.csv` has
    `projected_overhead_frac` and `peak_rss_mb`.
- [ ] **Step 2: Run** `uv run pytest tests/test_arm_study_cli.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `__main__.py`; rewrite the smoke config to the new schema (same values; `tasks:
  {Hopper-v5: {total_timesteps: 16384}}`, `tracker_plot_every: 8192`, `budget_headroom: 0.8`,
  `overhead_limit: 0.5`, `extra_block_width: 0.25`); delete run.py; update the commands in `CLAUDE.md` and
  `AGENTS.md` (keep them in sync) and `key_facts.md`.
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run pytest -m slow -q`. Expected: all PASS.
- [ ] **Step 5: Reproduce the smoke numbers.** The run settings keys are unchanged, so the existing
  `studies/stage2_smoke/data/` runs are reused (if `check_run` reports them stale, retrain them with `train`, 4 runs
  under a minute each; training is deterministic per seed). Commit the code first, then run
  `uv run python -m darb.arm_study analyze --config studies/stage2_smoke/config.yaml` and compare the new
  `comparison.csv` with the committed one (`git show HEAD:studies/stage2_smoke/results/comparison.csv`) column by
  column with `pandas.testing.assert_frame_equal(check_exact=True)`. Expected: equal. A difference is a bug in the
  port: stop and find it. Then run `timing` for the new columns, remove the old root-level PNGs and their
  `.meta.json`, and commit the regenerated results separately (clean tree, so provenance is not dirty).
- [ ] **Step 6: Commit** `refactor(arm_study): smoke study runs through darb.arm_study` (code), then
  `results(smoke): regenerate through darb.arm_study`.

### Task 8: pilot and baseline configs and schedules

**Files:**
- Create: `studies/stage2_pilot/config.yaml`, `studies/stage2_pilot/schedule.yaml`,
  `studies/stage2_baseline/config.yaml`, `studies/stage2_baseline/schedule.yaml`
- Modify: `docs/project_notes/issues.md`
- Test: `tests/test_stage2_configs.py`

**Interfaces:**
- Consumes: Task 2's `load_study`; `darb.runner.Schedule`.

- [ ] **Step 1: Write failing tests**:
  - `test_pilot_config_values`: `load_study(pilot)` → tasks `["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5",
    "Ant-v5"]`; seeds `[100, 101, 102]`; every budget 2,990,080 and `timing_timesteps` 983,040; `rollout == 8192`;
    `cfg` has `eval_every 40960, eval_episodes 5, final_eval_episodes 30, half_life 100000, n_envs 4,
    ppo_kwargs {}`, `budget_headroom 0.8, overhead_limit 0.5, extra_block_width 0.25`, `tracker_plot_every 40960`,
    experiment `stage2_pilot`; Ant analytic weights `{forward 0.5200178472, ctrl 0.5929500635, contact
    0.1547656428}`.
  - `test_baseline_refuses_until_budgets_copied`: `load_study(baseline)` raises `ValueError` matching
    `placeholder` and naming all four tasks.
  - `test_baseline_shares_pilot_settings`: load the baseline YAML, fill each task's `total_timesteps` with 2,990,080,
    write to `tmp_path` with `analytic_csv` made absolute, load both; for every task and arm, `job_kwargs` of the
    pilot (seed 100) and baseline (seed 100) are equal except `out_dir`, `experiment`, `config_path`. Seeds are
    `list(range(15))`; experiment `stage2_baseline`. This pins the spec's "everything shared freezes".
  - `test_schedules`: both schedule files load to the same `Schedule`; `cap` at Tue 10:00 → `(2, True)`, Fri 16:59 →
    `(2, True)`, Tue 17:00 → `(7, False)`, Mon 05:59 → `(7, False)`, Sat 10:00 → `(7, False)`.
- [ ] **Step 2: Run** `uv run pytest tests/test_stage2_configs.py -q`. Expected: FAIL.
- [ ] **Step 3: Write the configs.** Pilot: the values above; `arms: {default: null, analytic: analytic_raw_weight}`;
  `tracker_plot_arm: default`, `tracker_plot_variant: exclude_sparse_events`; `jobs: 7`, `torch_threads: 1`,
  `poll_s: 30`; `step_cost_s: 0.002` with a comment that it is a placeholder fallback for the runner's start-time
  bound, replaced from `timing.csv` (with-callbacks seconds per step, scaled for concurrency) before the pilot
  starts. Baseline: identical except `experiment`, `seeds: [0..14]` (seed blocks run with `--seeds 0-4` etc.), every
  `total_timesteps: null` with a comment that values come from `studies/stage2_pilot/results/budgets.csv` by hand,
  and per-task `step_cost_s` to come from the same file. Schedules: one window `days [mon..fri], start "06:00", end
  "17:00", max_jobs 2, low_priority true`; `default_jobs: 7`; a comment citing the author's 2026-12-07 schedule and
  that 7 drops if the timing runs' peak memory says 7 jobs do not fit in ~7 GB.
- [ ] **Step 4: Run** the tests and the full suite. Expected: PASS.
- [ ] **Step 5: Log** in `docs/project_notes/issues.md` (dated 2026-12-07): spec-3 module built, pilot and baseline
  configs ready, PR #4. **Commit** `feat(studies): stage-2 pilot and baseline configs and schedules`.

### Task 9: whole-branch review (gate 2)

- [ ] **Step 1:** Run `uv run pytest -q`, `uv run pytest -m slow -q`, `uv run ruff check . && uv run ruff format
  --check src tests studies`, `uv run ty check`. Expected: all clean.
- [ ] **Step 2:** Dispatch a fresh reviewer (superpowers:requesting-code-review) on `main..HEAD` minus spec 2's
  commits (`git diff origin/stage2/spec2-infrastructure...HEAD`), with the spec, this plan and the Review Focus list;
  ask specifically about the pilot and baseline configs, the run-settings equality with spec 2's smoke runs, the
  budget rule's rounding, the overhead projection, and anything that would make 3M-step jobs fail late (memory,
  disk per run, MLflow metric volume at ~365 summaries per run).
- [ ] **Step 3:** Resolve findings (superpowers:receiving-code-review), commit, rerun Step 1.
- [ ] **Step 4:** Report to the author: review resolved, and the gate-3 commands and their wall-time estimate
  (timing ~3 h alone, then the pilot). Compute starts only after that report.
