# Stage 2 Spec 2 Infrastructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** MLflow tracking, a passive gradient tracker (consecutive and action-driven Δf), learning-curve evaluation,
paired analysis and a schedule-aware runner, proven end to end by a Hopper smoke study.

**Architecture:** Two SB3 callbacks (`GradientTracker`, `LearningCurveEval`) plug into `train_ppo`; a pure-numpy
tracker-log module holds every statistic so live summaries and offline replay share one code path; `darb.analysis`
holds the pre-registered statistics; `darb.runner` launches one process per (task, arm, seed) job within a time
schedule; `darb.experiment` wires one job to MLflow.

**Tech Stack:** Python 3.12, uv, Gymnasium MuJoCo v5 (mujoco 4.1), SB3 2.9.2 PPO, numpy, scipy, mlflow, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-stage2-infrastructure-design.md`

## Global Constraints

- No CoRL dependency; nothing from `dubins-rl`. Use `uv add`, `uv run pytest`, `uv run ruff`, `uv run ty check`.
- Type hints on all signatures; Google-style docstrings on public functions; comments say why, not what.
- New dependencies: `mlflow`, `scipy` only. Not `rliable` (breaks under pandas 3), not TensorBoard.
- Training stays passive: with and without the callbacks, the same seed gives identical policy parameters and
  `VecNormalize` stats. Callbacks never consume the training RNG, step training envs, or write to their wrappers.
- Only smoke-size training (≤ 20,000 steps per run) in this plan (ADR-007; author: full review resolved before
  anything bigger).
- MLflow: one store for the repo, `mlflow/mlflow.db` (SQLite) + `mlflow/artifacts/`, repo root, gitignored; one
  experiment per study; one run per (task, arm, seed), run name `task/arm/seed`.
- Committed results keep `.meta.json` sidecars (`darb.provenance.write_table` / `write_meta`). `run.json` stays each
  run's source of truth; MLflow is written in addition.
- Fixed analysis settings: IQM = `scipy.stats.trim_mean(x, 0.25)`; percentile bootstrap, 10,000 resamples, fixed
  RNG seed, numpy index resampling, `np.percentile` default (linear) method; no BCa.
- Defaults: `eval_every = 40_960`, `eval_episodes = 10`, `eval_seed_base = 1_000_000`, tracker `half_life = 10_000`
  pooled transitions, duration margin 1.25, threshold fraction 0.9.

## Review Focus

- Auto-reset in a vectorized env: the transition after a `done` is the first of a new episode, so its consecutive Δf
  is NaN and its shadow pre-state is the reset state, not the terminal one (Task 3 test
  `test_shadow_pre_state_after_reset`).
- Early training when an observed range is 0 (a component that has not moved yet): k_c logs NaN, no crash or
  division warning spam (Task 2 test `test_summary_zero_range_gives_nan_kc`).
- A job running longer than its estimate: it still counts against every cap until it ends (Task 7 test
  `test_overrunning_job_still_counts`).
- An interrupted job (process killed): leaves only a `.tmp` directory, which the next invocation deletes and reruns
  (Task 7 test `test_tmp_dir_is_rerun`).
- Two job processes logging to one SQLite store at once both succeed (Task 1 test
  `test_mlflow_concurrent_processes`).

---

### Task 1: Dependencies, MLflow store and SB3 logger bridge

**Files:**
- Modify: `pyproject.toml` (via `uv add mlflow scipy`), `.gitignore` (add `mlflow/`)
- Create: `src/darb/tracking.py`
- Modify: `src/darb/training.py` (`train_ppo` gains `callbacks` and `sb3_logger`, records `wall_time_s`)
- Test: `tests/test_tracking.py`, `tests/test_training.py`

**Interfaces:**
- Produces:
  - `MLFLOW_DIR: Path` (repo root `mlflow/`), `tracking_uri(root: Path = MLFLOW_DIR) -> str` returning
    `sqlite:///<root>/mlflow.db`, `artifact_location(root, experiment) -> str` (`<root>/artifacts/<experiment>`).
  - `get_or_create_experiment(name: str, root: Path = MLFLOW_DIR) -> str` (experiment id; creates the dir; sets
    the artifact location on creation).
  - `class MLflowOutputFormat(KVWriter)`: `write(key_values, key_excluded, step)` logs every numeric value
    (not excluded for `"mlflow"`) with `mlflow.log_metrics(..., step=step)` to the active run; strings skipped.
  - `sb3_mlflow_logger() -> stable_baselines3.common.logger.Logger` (MLflow output only).
  - `provenance_tags(config_path: Path | None) -> dict[str, str]`: `git_sha`, `git_dirty`, `config_sha256`
    (when given), `python`, `versions` (JSON string) — same fields as `run.json`.
  - `train_ppo(..., callbacks: Sequence[BaseCallback] | None = None, sb3_logger: Logger | None = None) -> Path`;
    `run.json` gains `wall_time_s` (float, `model.learn` wall time).

- [ ] **Step 1: Add dependencies and gitignore.** `uv add mlflow scipy`; append `mlflow/` to `.gitignore`.
  Verify `uv run python -c "import mlflow, scipy"` exits 0.
- [ ] **Step 2: Write failing tests** in `tests/test_tracking.py`, each using `tmp_path` as the store root:
  - `test_tracking_uri_is_sqlite_under_root`: `tracking_uri(tmp_path) == f"sqlite:///{tmp_path}/mlflow.db"`.
  - `test_get_or_create_experiment_is_idempotent`: two calls return the same id; artifact location ends with
    `artifacts/<name>`.
  - `test_output_format_logs_numeric_metrics`: inside an active run, `MLflowOutputFormat().write({"train/loss": 0.5,
    "note": "x"}, {"train/loss": None, "note": None}, step=7)`; the run's metric history for `train/loss` is one
    point, value 0.5, step 7; no `note` metric.
  - `test_mlflow_concurrent_processes`: two spawn processes each create a run in the same experiment and log 200
    metric points; both runs exist with 200 points each.
- [ ] **Step 3: Run** `uv run pytest tests/test_tracking.py -q`; expect failures (module missing).
- [ ] **Step 4: Implement** `src/darb/tracking.py`. If SQLite reports "database is locked" in the concurrency test,
  retry the logging call with a short backoff inside `MLflowOutputFormat`, not in callers.
- [ ] **Step 5: Extend `train_ppo`** (pass `callbacks` as a `CallbackList` to `learn`, `model.set_logger(sb3_logger)`
  when given, time `learn`). Add `test_train_ppo_records_wall_time` to `tests/test_training.py`
  (`run.json["wall_time_s"] > 0`, using the existing `hopper_run` fixture). Existing
  `test_train_ppo_is_deterministic` must still pass.
- [ ] **Step 6: Run** `uv run pytest -q` and `uv run ruff check . && uv run ty check`; all pass.
- [ ] **Step 7: Commit** `feat(tracking): MLflow store, SB3 logger bridge, train_ppo callbacks`.

### Task 2: Tracker log and statistics (pure numpy)

**Files:**
- Create: `src/darb/tracker_log.py`
- Test: `tests/test_tracker_log.py`

**Interfaces:**
- Consumes: `darb.balancing.calculate_c_gain`, `darb.probes.gradient.gradient_stats` (tests only, as the oracle).
- Produces:
  - `@dataclass TrackerLog`: `names: list[str]`, `kinds: list[str]` (`"dense"`/`"sparse"`), `f: np.ndarray`
    (float32, `(T, E, n)`), `f0: np.ndarray` (same), `terminated: np.ndarray` (bool, `(T, E)`),
    `truncated: np.ndarray` (bool, `(T, E)`), `dt: float`, `timestep0: int`.
  - `save_log(log: TrackerLog, path: Path) -> None` (`np.savez_compressed`), `load_log(path: Path) -> TrackerLog`.
  - `consecutive_abs_df(log) -> np.ndarray` float64 `(T, E, n)`: `|f[t] − f[t−1]|` per env, NaN at row 0 and at
    the row after any `terminated | truncated`.
  - `action_abs_df(log) -> np.ndarray` float64 `(T, E, n)`: `|f − f0|`.
  - `sparse_event_mask(log) -> np.ndarray` bool `(T, E)`: a sparse component's consecutive |Δf| > 0 (same rule as
    `drop_sparse_event_steps`); used for both change kinds.
  - `pooled(x: np.ndarray) -> np.ndarray`: `(T, E, ...) → (T·E, ...)`, step-major then env order.
  - `decayed_max(x: np.ndarray, half_life: int) -> float`: vectorized `max_t x_t · 0.5**((N−1−t)/half_life)` over
    a 1-D pooled series, NaN ignored but still aging; equals `gradient_stats(x, half_life)["decayed_max"]` within
    rtol 1e-9.
  - `STATS = ("max", "p99", "p95", "decayed_max")`, `KINDS = ("consecutive", "action")`,
    `VARIANTS = ("all", "exclude_sparse_events")`.
  - `summarize(log: TrackerLog, upto: int, half_life: int, analytic_ranges: Mapping[str, float] | None,
    rollout_start: int = 0) -> dict[str, float]`: statistics over rows `[0, upto)`, metric keys exactly:
    `tracker/{kind}/{variant}/{stat}/{component}` (all components), `tracker/{kind}/{variant}/rollout_max/{component}`
    (rows `[rollout_start, upto)`), `tracker/range/{component}` (observed max f − min f over all rows, every f
    kept), `tracker/{kind}/{variant}/{stat}/kc_observed/{component}` and `.../kc_analytic/{component}` (dense only;
    `w = stat / range`, `k_c = calculate_c_gain(w)`; NaN for every dense component when any range is 0 or any w is
    non-finite; `kc_analytic` omitted when `analytic_ranges` is None).
  - `analytic_reference(csv_path: Path, task: str) -> dict[str, dict[str, float]]`: per dense component
    `{"range": range_max − range_min, "max_abs_df": ..., "k_c": ...}` from `analytic_bounds.csv`.

- [ ] **Step 1: Write failing tests** in `tests/test_tracker_log.py` on hand-built logs (E = 2, n = 2 dense + 1
  sparse `survive`):
  - `test_consecutive_nan_at_starts_and_after_done`: env 0 terminates at row 2, env 1 truncates at row 3 → NaN at
    rows 0 (both), 3 (env 0), 4 (env 1); other values equal hand-computed differences.
  - `test_action_df_is_abs_f_minus_f0`.
  - `test_sparse_event_mask_matches_drop_sparse_event_steps`: same mask as `drop_sparse_event_steps` applied to a
    `ProbeData` built from env 0's column.
  - `test_pooled_is_step_major`.
  - `test_decayed_max_matches_gradient_stats`: random series with NaNs, length 5,000, half-life 300.
  - `test_summary_matches_gradient_stats_oracle`: for each kind/variant/component, max/p99/p95/decayed_max equal
    `gradient_stats` on the pooled, masked series.
  - `test_summary_zero_range_gives_nan_kc`: a dense component constant so far → all `kc_observed` NaN, no warning
    raised (`pytest.warns` not triggered; run under `warnings.simplefilter("error")`).
  - `test_save_load_roundtrip` (dtypes kept: float32 f/f0, bool flags).
  - `test_analytic_reference_hopper`: from the committed CSV, Hopper `forward` range = 2 × 40.46162765 (rtol 1e-9)
    and `k_c` = 0.9929372327.
- [ ] **Step 2: Run** `uv run pytest tests/test_tracker_log.py -q`; expect failures.
- [ ] **Step 3: Implement** `src/darb/tracker_log.py`.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`, ruff, ty; all pass.
- [ ] **Step 5: Commit** `feat(tracker): tracker log format and statistics`.

### Task 3: `GradientTracker` callback with shadow env

**Files:**
- Create: `src/darb/callbacks.py` (`GradientTracker` here; Task 4 adds `LearningCurveEval`)
- Test: `tests/test_callbacks.py`

**Interfaces:**
- Consumes: Task 2's `TrackerLog`, `save_log`, `summarize`, `analytic_reference`; `darb.training.make_env`,
  `component_env`.
- Produces: `GradientTracker(env_id: str, out_path: Path, half_life: int = 10_000, analytic_csv: Path | None = None,
  env_kwargs: Mapping[str, Any] | None = None, log_to_mlflow: bool = True)` (`BaseCallback`). Attributes after
  training: `self.log: TrackerLog`. When `analytic_csv` is given it records `analytic_csv_sha256` as an MLflow tag
  (active run only).

Behaviour:
- Requires the training env's base to be a `DummyVecEnv` (raise `TypeError` otherwise); reaches env `e` as
  `self.training_env.unwrapped.envs[e]`.
- One shadow env per training env, built with `make_env(env_id, **env_kwargs)` (unreweighted; `f` does not depend
  on weights), reset once at construction with seed 0.
- Pre-state capture: `mujoco.mj_getState(model, data, state, mjtState.mjSTATE_INTEGRATION)` for every training env
  in `_on_training_start` and again at the end of every `_on_step` (after auto-reset, so the next step's pre-state
  is the reset state).
- In `_on_step`: for each env, `mj_setState` the shadow to the stored pre-state, step it with a zero action of the
  action space's dtype, take `info["darb_components"]` as f0; f from `self.locals["infos"][e]["darb_components"]`;
  flags from `infos[e]` (`terminated = done and not truncated`, `truncated = infos[e].get("TimeLimit.truncated")`).
  Append to growing per-row buffers.
- `_on_rollout_end`: when `log_to_mlflow` and a run is active, `mlflow.log_metrics(summarize(...), step=num_timesteps)`
  with `rollout_start` = rows at the previous rollout end.
- `_on_training_end`: `save_log` to `out_path`.

- [ ] **Step 1: Write failing tests** (Hopper, `n_envs=2`, PPO `n_steps=64, batch_size=64`, 256 steps):
  - `test_tracker_is_passive`: `train_ppo` twice with the same seed, once with `GradientTracker` and once without;
    every policy parameter `torch.equal`, and `obs_rms.mean`/`var` equal.
  - `test_shadow_matches_zero_action_step`: a training env whose policy is replaced by zero actions (use a tiny
    custom loop: `DummyVecEnv` + manual steps feeding `_on_step` via a stub model, or `PPO` with an action wrapper
    that zeros actions) gives `f0 == f` exactly on every row.
  - `test_shadow_close_to_spec1_one_step`: for 20 logged rows, `f0` matches `darb.analytic.tightness._OneStep.f`
    from the same `(qpos, qvel)` at zero action within atol 1e-6. (`_OneStep` zeroes warm start and time; if this
    tolerance fails, report the observed gap instead of loosening it.)
  - `test_shadow_pre_state_after_reset`: Hopper with a tiny `max_episode_steps` (e.g. 10) so truncation happens;
    rows right after a truncation have NaN consecutive Δf and `f0` computed from the reset state (equals a fresh
    zero-action step from that env's post-reset state).
  - `test_tracker_log_saved_and_replay_equals_live`: logged MLflow metrics (to a `tmp_path` store) at the last
    rollout equal `summarize(load_log(out_path), upto=T, ...)` exactly.
  - `test_tracker_rejects_non_dummy_vec_env` (`TypeError`).
- [ ] **Step 2: Run** `uv run pytest tests/test_callbacks.py -q`; expect failures.
- [ ] **Step 3: Implement** `GradientTracker`.
- [ ] **Step 4: Run** tests, full suite, ruff, ty; all pass.
- [ ] **Step 5: Commit** `feat(tracker): passive GradientTracker callback with shadow env`.

### Task 4: `LearningCurveEval` callback

**Files:**
- Modify: `src/darb/callbacks.py`
- Test: `tests/test_callbacks.py`

**Interfaces:**
- Produces: `LearningCurveEval(env_id: str, out_csv: Path, eval_every: int = 40_960, eval_episodes: int = 10,
  final_eval_episodes: int | None = None, eval_seed_base: int = 1_000_000, env_kwargs: Mapping[str, Any] | None = None,
  log_to_mlflow: bool = True)`. Writes `out_csv` with columns `step, episode, seed, return` (one row per episode);
  logs `eval/mean_return` at each point when a run is active.

Behaviour:
- Points: step 0 (in `_on_training_start`, before any update), then whenever `num_timesteps` crosses a multiple of
  `eval_every` (checked in `_on_rollout_end`, evaluated at the actual `num_timesteps`), and at `_on_training_end`
  (skipped if a point already exists at that step). Final point uses `final_eval_episodes` when set.
- Env: one `make_env(env_id, **env_kwargs)` (no `ReweightWrapper`), episode `i` reset with `eval_seed_base + i`,
  raw env reward summed. Deterministic `model.predict`. Observations normalized with a deep copy of
  `model.get_vec_normalize_env().obs_rms` taken at that point (with `clip_obs`/`epsilon` from the training
  `VecNormalize`), never through the training `VecNormalize`.

- [ ] **Step 1: Write failing tests:**
  - `test_eval_is_passive` (as Task 3's passivity test, with both callbacks on).
  - `test_eval_points_include_zero_and_end`: 256 steps, `eval_every=128`, rollout 128 (`n_envs=2`, `n_steps=64`):
    steps in CSV = {0, 128, 256}, 2 episodes each.
  - `test_eval_seeds_shared_across_arms`: two runs with different weights, same `eval_seed_base`; their step-0
    rows have identical `seed` columns and, since step-0 policies are identical for one seed, identical returns.
  - `test_eval_scores_raw_reward`: the step-0 return equals a manual rollout of the same deterministic policy on
    `make_env(env_id)` with the same seeds.
- [ ] **Step 2: Run**; expect failures. **Step 3: Implement.** **Step 4: Run** tests, full suite, ruff, ty.
- [ ] **Step 5: Commit** `feat(eval): LearningCurveEval callback`.

### Task 5: Analysis statistics

**Files:**
- Create: `src/darb/analysis.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Produces (all seeds-on-axis-0 numpy inputs; `n_resamples=10_000`, `rng_seed=0`, `ci=0.95` defaults):
  - `iqm(x: ArrayLike) -> float`.
  - `auc(steps: np.ndarray, returns: np.ndarray, budget: int) -> float`: `np.trapezoid(returns, steps) / budget`;
    raises `ValueError` unless `steps[0] == 0` and `steps[-1] == budget`.
  - `threshold(default_curves: np.ndarray, fraction: float = 0.9) -> float`:
    `iqm(curves[:, 0]) + fraction * (iqm(curves[:, -1]) − iqm(curves[:, 0]))`.
  - `steps_to_threshold(steps, curve, thr, budget) -> tuple[float, bool]`: first step with return ≥ thr, else
    `(budget, False)`.
  - `bootstrap_iqm(x, n_resamples, rng_seed, ci) -> tuple[float, float, float]` (point, low, high).
  - `paired_bootstrap_iqm_diff(default, arm, n_resamples, rng_seed, ci) -> tuple[float, float, float]`: one seed
    index draw per resample applied to both arrays; statistic `iqm(arm) − iqm(default)`.
  - `normalize(x, start_iqm: float, final_iqm: float) -> np.ndarray`: `(x − start) / (final − start)`.
  - `stratified_bootstrap_iqm(scores: Mapping[str, np.ndarray], n_resamples, rng_seed, ci) -> tuple[float, float,
    float]`: resample seeds within each task, IQM of all tasks' resampled values pooled; and
    `paired_stratified_bootstrap_iqm_diff(default: Mapping, arm: Mapping, ...)` likewise.
  - `signed_rank(default, arm) -> tuple[float, float]`: `scipy.stats.wilcoxon(arm − default)` statistic, p-value.
  - `spearman(default, arm) -> float`.
  - `curve_band(curves: np.ndarray, n_resamples, rng_seed, ci) -> tuple[np.ndarray, np.ndarray, np.ndarray]`:
    per-point IQM and bootstrap band (seeds resampled jointly across points).
  - `load_eval_curves(run_dirs: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]`: `(steps, curves)` from each run's
    `eval.csv` (mean return per step); raises `ValueError` if runs' steps differ.
  - `arm_comparison_rows(curves_by_arm: Mapping[str, np.ndarray], steps, budget, default_arm: str) -> list[dict]`:
    per non-default arm: AUC IQM and CI, AUC paired diff and CI, Wilcoxon on AUC, Spearman on AUC, final IQM and
    paired diff, steps-to-threshold IQM per arm, `n_reached`/`n_seeds` per arm, threshold value.

- [ ] **Step 1: Write failing tests:**
  - `test_iqm_matches_trim_mean`: `iqm([1..8]) == trim_mean([1..8], .25) == 4.5`.
  - `test_auc_constant_curve`: constant 3 over `[0, 50, 100]`, budget 100 → 3.0; missing step 0 raises.
  - `test_threshold_handles_negative_returns`: start IQM −10, final −2 → −2.8.
  - `test_steps_to_threshold_unreached_counts_budget`.
  - `test_paired_bootstrap_keeps_pairing`: arm = default + 1 with large between-seed spread → CI = (1, 1)
    within 1e-12; an unpaired version would be wide.
  - `test_bootstrap_reproducible`: same seed → same interval.
  - `test_normalize_default_runs_zero_to_one`.
  - `test_stratified_resamples_within_task`: tasks with disjoint value ranges; every resample keeps each task's
    count (check via a statistic that would change otherwise, e.g. task sizes 3 and 15 with values 0 and 1: IQM CI
    stays at 1).
  - `test_signed_rank_and_spearman_match_scipy`.
  - `test_arm_comparison_rows_columns` (keys listed above present; synthetic 5-seed curves).
- [ ] **Step 2: Run**; expect failures. **Step 3: Implement.** **Step 4: Run** tests, full suite, ruff, ty.
- [ ] **Step 5: Commit** `feat(analysis): IQM, paired and stratified bootstrap, AUC and threshold`.

### Task 6: Analysis plots

**Files:**
- Create: `src/darb/plots.py`
- Test: `tests/test_plots.py`

**Interfaces:**
- Consumes: Task 5 `curve_band`; Task 2 `load_log`, `summarize`, `analytic_reference`.
- Produces (each returns a matplotlib `Figure`; the caller saves with a sidecar):
  - `plot_learning_curves(steps, curves_by_arm: Mapping[str, np.ndarray], title: str) -> Figure`: IQM line + band
    per arm.
  - `tracker_curves(log_paths: Sequence[Path], half_life: int, analytic_ranges: Mapping[str, float] | None,
    every: int) -> dict[str, np.ndarray]`: replays `summarize` at every `every` pooled rows per run; returns
    `{"steps": (P,), <metric key>: (n_runs, P)}`.
  - `plot_shadow_kc(curves: dict, analytic_kc: Mapping[str, float], kind: str, variant: str) -> Figure`: one panel
    per statistic, IQM across runs per dense component, analytic `k_c` as dashed horizontal lines.
  - `plot_gradient_match(curves, analytic_max_df: Mapping[str, float], variant: str) -> Figure`: action-driven
    tracked max |Δf| ÷ analytic max |Δf| per dense component, line at 1.
  - `plot_consecutive_vs_action(curves, variant: str) -> Figure`: ratio consecutive ÷ action-driven of each
    statistic per dense component, and of `kc_observed`.
- [ ] **Step 1: Write failing tests** on synthetic logs (Task 2 helpers) and synthetic curves: each function returns
  a `Figure` with the expected number of axes and line labels; `tracker_curves` values at the last point equal
  `summarize` on the full log.
- [ ] **Step 2–4:** run (fail), implement, run tests + full suite + ruff + ty.
- [ ] **Step 5: Commit** `feat(analysis): learning-curve and tracker plots`.

### Task 7: Schedule-aware runner

**Files:**
- Create: `src/darb/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Window`: `days: frozenset[int]` (0 = Monday), `start: datetime.time`,
    `end: datetime.time` (end ≤ start means it crosses midnight; the window belongs to the day it starts),
    `max_jobs: int`, `low_priority: bool = False`.
  - `@dataclass Schedule`: `windows: list[Window]`, `default_jobs: int`. `cap(t: datetime) -> tuple[int, bool]`
    (first matching window in list order, else `(default_jobs, False)`); `boundaries(start, end) -> list[datetime]`
    (every window start/end inside `(start, end]`); `from_yaml(path) -> Schedule` (keys `default_jobs`, `windows:
    [{days: [mon, ...], start: "HH:MM", end: "HH:MM", max_jobs, low_priority}]`). Local time throughout.
  - `can_start(now: datetime, duration_s: float, running_ends: Sequence[datetime], schedule: Schedule,
    jobs_override: int | None = None, margin: float = 1.25) -> bool`: with `E = now + margin·duration`, for every
    `t` in `[now] + boundaries(now, E)`: `effective_cap(t) ≥ #{r in running_ends: r > t} + 1`, where
    `effective_cap = 0 if cap == 0 else (jobs_override or cap)`. Callers pass `max(est_end, now)` for running jobs
    (an overrunning job still counts).
  - `@dataclass(frozen=True) Job`: `task: str`, `arm: str`, `seed: int`, `out_dir: Path`, `kwargs: dict` (passed to
    the job function), `est_duration_s: float`.
  - `estimate_duration(task: str, steps: int, finished_run_jsons: Sequence[dict], step_cost_s: float) -> float`:
    max `wall_time_s` over finished runs with the same `env_id` and `total_timesteps`, else `steps · step_cost_s`.
  - `parse_seeds(spec: str) -> list[int]` (`"0-4"`, `"0,3,5"`, `"5-9,12"`).
  - `run_queue(jobs: Sequence[Job], fn: Callable[..., Any], schedule: Schedule, stop_file: Path,
    jobs_override: int | None = None, torch_threads: int = 1, poll_s: float = 30.0,
    clock: Callable[[], datetime] = datetime.now, launch: Callable | None = None) -> list[Job]` (returns jobs
    finished this call): skips jobs whose `out_dir` holds `run.json` (complete), deletes stale `<out_dir>.tmp`
    dirs, orders remaining longest first, launches each via `launch` (default: spawn `multiprocessing.Process`
    whose target sets `os.nice(10)` when the window is low priority and `torch.set_num_threads(torch_threads)`,
    then calls `fn(**job.kwargs)`), never launches while `stop_file` exists or `can_start` is False, waits on
    running jobs, returns when nothing is left or (stop file present and nothing running). A failed job (non-zero
    exit) is logged and not retried in that call.
- The job function contract (Task 8 satisfies it): writes into `<out_dir>.tmp`, renames to `out_dir` on success.

- [ ] **Step 1: Write failing tests** (fake clock and fake `launch` recording calls; no real training):
  - `test_cap_first_matching_window_and_default`.
  - `test_window_crossing_midnight` (Fri 22:00–06:00 window matches Sat 03:00, not Fri 03:00).
  - `test_can_start_blocks_job_that_would_cross_into_zero_window`: window 0 jobs from 08:00; now 07:00, duration
    1 h → False (1.25 h > 1 h); duration 0.5 h → True.
  - `test_can_start_allows_running_on_into_admitting_window`: night cap 6, day cap 2, 1 running job, new job crossing
    into day → True; with 2 running ending after day start → False.
  - `test_overrunning_job_still_counts`.
  - `test_jobs_override_never_overrides_zero`.
  - `test_estimate_duration_prefers_finished_runs`.
  - `test_parse_seeds`.
  - `test_run_queue_skips_complete_and_reruns_tmp`.
  - `test_stop_file_blocks_new_starts_lets_running_finish`.
  - `test_run_queue_longest_first`.
- [ ] **Step 2–4:** run (fail), implement, run tests + full suite + ruff + ty.
- [ ] **Step 5: Commit** `feat(runner): schedule-aware job runner with stop file`.

### Task 8: Experiment wiring and smoke study

**Files:**
- Create: `src/darb/experiment.py`, `studies/stage2_smoke/config.yaml`, `studies/stage2_smoke/run.py`,
  `studies/stage2_smoke/schedule.yaml`
- Test: `tests/test_experiment.py` (+ one `slow` end-to-end test)

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces:
  - `run_job(env_id: str, arm: str, weights: dict[str, float] | None, seed: int, total_timesteps: int,
    out_dir: str, experiment: str, n_envs: int, ppo_kwargs: dict, env_kwargs: dict, tracker: dict, evaluation:
    dict, config_path: str | None, mlflow_root: str | None = None) -> str`: in an MLflow run named
    `f"{env_id}/{arm}/{seed}"` (params: env id, arm, seed, weights, n_envs, total steps, ppo kwargs, tracker and
    eval settings; tags: `provenance_tags` + `run_dir` + `tracker_log` path), trains via `train_ppo` into
    `<out_dir>.tmp` with `GradientTracker(out_path=tmp/"tracker.npz")` and `LearningCurveEval(out_csv=tmp/"eval.csv")`
    and `sb3_mlflow_logger()`; logs `run.json` and `eval.csv` as artifacts; renames tmp → `out_dir`; ends the run
    with status FINISHED (FAILED on exception, re-raised).
  - Smoke config: Hopper-v5; arms `default` (weights None) and `analytic` (dense `raw_weight` from
    `studies/analytic_gradients/results/analytic_bounds.csv`); seeds `[0, 1]`; `total_timesteps: 16384`;
    `n_envs: 4`; PPO defaults; `eval_every: 8192`, `eval_episodes: 3`; tracker `half_life: 10000`; `jobs: 2`;
    `step_cost_s` from a measured value; experiment `stage2_smoke`; data in `studies/stage2_smoke/data/`.
  - `run.py` subcommands: `train [--seeds 0-1] [--jobs N] [--schedule PATH]` (builds `Job`s, calls `run_queue`
    with stop file `data/STOP`), `analyze` (writes `results/comparison.csv`, `results/learning_curves.png`,
    `results/shadow_kc_{kind}.png`, `results/gradient_match.png`, `results/consecutive_vs_action.png`, all with
    sidecars), `timing` (trains seed 0 default arm once with callbacks and once without, 16,384 steps each, writes
    `results/timing.csv`: `with_callbacks_s`, `without_s`, `overhead_frac`), `all`.
- [ ] **Step 1: Write failing tests:** `test_run_job_creates_mlflow_run_and_artifacts` (tmp store, 256 steps,
  `n_envs=2`, `n_steps=64`): run FINISHED, name `Hopper-v5/default/0`, metrics include `eval/mean_return`,
  `tracker/consecutive/all/max/forward` and an SB3 `train/` key, tags include `git_sha`, out_dir has `run.json`,
  `tracker.npz`, `eval.csv`, no `.tmp` left; `test_run_job_failure_marks_failed_and_leaves_no_out_dir` (bad env id).
- [ ] **Step 2–4:** run (fail), implement `experiment.py`, run tests.
- [ ] **Step 5: Write the smoke study** (`config.yaml`, `run.py`, `schedule.yaml` with one always-open window), and
  a `slow` test `test_smoke_study_end_to_end` running `all` with a 4,096-step override into `tmp_path`.
- [ ] **Step 6: Run the smoke study for real** (smoke-size, allowed): `uv run python studies/stage2_smoke/run.py all
  --config studies/stage2_smoke/config.yaml`. Expect 4 runs in MLflow under experiment `stage2_smoke`, results files
  written, `timing.csv` present. Record the overhead fraction and per-run wall time in the report.
- [ ] **Step 7: Run** full suite + `-m slow` for the new test + ruff + ty; commit code, config and `results/`
  (`feat(study): stage-2 smoke study wiring` and `results(smoke): stage-2 smoke run`).

### Task 9: Documentation and project notes

**Files:**
- Modify: `docs/project_notes/decisions.md` (ADR-018), `docs/project_notes/issues.md`,
  `docs/project_notes/key_facts.md`, `CLAUDE.md` and `AGENTS.md` (Commands: smoke study, `mlflow ui`; keep in sync)

- [ ] **Step 1: ADR-018** "Stage-2 infrastructure (2026-12-04)": callbacks approach; both Δf kinds and why
  (author); MLflow single store/experiment per study; scipy instead of rliable (pandas 3 break); percentile
  bootstrap, no BCa; AUC headline + threshold rule; step-0 eval; analytic reference read at run start; runner rule
  (no mid-run resume, 1.25 margin, override never beats a 0 window). Link spec and plan.
- [ ] **Step 2: issues.md**: STAGE2 entry "spec 2 in progress/done" and STAGE2-002 (MLflow) status; smoke timing
  numbers (overhead fraction, per-run wall time) for spec 3's budget pilot.
- [ ] **Step 3: key_facts.md**: MLflow store path and `uv run mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db`;
  smoke study command; raw tracker log size per run.
- [ ] **Step 4:** `CLAUDE.md`/`AGENTS.md` commands updated identically. Commit `docs(notes): stage-2 spec 2 infrastructure`.
