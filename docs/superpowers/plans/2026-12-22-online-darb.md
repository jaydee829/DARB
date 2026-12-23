# Online DARB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train PPO with dense reward weights set online from observed changes and ranges, and compare two online arms with the stored baseline.

**Architecture:** Pure rule math and running statistics live in `darb.online_rule`; an SB3 callback in `darb.online` runs the warm-up, updates each env's `ReweightWrapper` after every rollout and saves the weight schedule. `darb.arm_study` gains online arms, reuse of another study's runs, configured pairwise comparisons and a `replay` command. Baseline training behavior stays bit-for-bit the same.

**Tech Stack:** Python 3.12 (uv), Gymnasium 1.4 MuJoCo v5, stable-baselines3 2.9.2, numpy, pandas, scipy, matplotlib, MLflow, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-22-online-darb-design.md`

## Global Constraints

- The online rule never reads an analytic quantity (declared bounds, `analytic_bounds.csv`). Logging and figures may.
- Signal: `|f[t] - f[t-1]|` within an episode; exclude the first step after a reset and steps where any sparse term changes. Statistic: running max. Range: observed max - min over all steps, sparse-event steps included.
- `w_i = max|df_i| / range_i`; `K = sum k_gym,i * range_i` over dense terms; `k_p = 1`; applied weight = `k_i / range_i`. Use `darb.balancing` functions.
- Component values are converted to float32 (as the tracker stores them), then float64, before any statistic.
- Averaged arm: `applied += a * (target - applied)`, `a = 1 - 0.5 ** (rollout_steps / 20_000)`, starting from the even weights. It averages applied weights, not `k_c`.
- Even weights: `K / (n * range_i)`. Warm-up: 2,048 steps, stochastic untrained policy, separate env reset once with seed `2_000_000 + seed`, own observation statistics. Its statistics seed the running ones.
- Weights change only between rollouts; rewards in the buffer are never relabeled. Sparse terms keep their default weight.
- After the warm-up, global RNGs (python, numpy, torch), the policy, the training env and VecNormalize are exactly as without it.
- Zero range after the warm-up, or a non-finite weight at any update: raise an error naming the term. No fallback.
- `darb.online*` must not depend on `GradientTracker` or MuJoCo; read `info["darb_components"]`.
- Existing outputs (tracker log, summaries, `comparison.csv`, `aggregate.csv` values for existing arms) stay bit-for-bit unchanged. Never write to `studies/stage2_baseline/data/`.
- `analyze` never reads MLflow. MLflow writes go through `write_or_warn`.
- Equivalence: 90% interval of the pooled normalized-AUC difference inside ±0.15. Bootstrap: 10,000 resamples, seed 0, paired, stratified by task.
- Seeds 0-14 on every task, 15-19 also on Walker2d-v5 and Ant-v5.
- Type hints on all signatures; Google-style docstrings on public functions; comments say why, not what. Line length 120.
- No code identifiers in figure text. Labels: "Online DARB", "Online DARB (Averaged)". Say what bands are. Faint dashed grey grid; step axes start at 0; one shared legend below multi-panel figures.
- Before each commit: `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format src tests studies`, `uv run ty check`.
- Commit messages end with the two attribution lines given in the dispatch.
- No training beyond unit-test size inside Tasks 1-8.

## Review Focus

- Several training envs: statistics are pooled over envs and every env receives the same weights (Task 2).
- An episode that ends on its first step: contributes to ranges, never to changes (Task 1).
- NaN explained variance (SB3 returns NaN when returns are constant): the per-run mean ignores it, and an all-NaN run raises (Task 5).
- A reused study whose runs are missing or were made with other settings: an error naming the study, task, arm and seeds, never a silent retrain (Task 4).
- Thousands of updates per run in the trajectory figure: bootstrap bands must not allocate gigabytes (Task 6).

---

### Task 1: Online rule and running statistics

**Files:**
- Create: `src/darb/online_rule.py`
- Test: `tests/test_online_rule.py`

**Interfaces:**
- Consumes: `darb.balancing.calculate_weights/calculate_c_gain/calculate_gain`; in tests `darb.tracker_log.TrackerLog, consecutive_abs_df, sparse_event_mask, pooled`.
- Produces:
```python
class RunningStats:
    def __init__(self, names: Sequence[str], kinds: Sequence[str]) -> None: ...
    names: list[str]        # every component
    dense: list[str]        # dense names, in order
    f_min: np.ndarray       # (n_dense,), +inf before data
    f_max: np.ndarray       # (n_dense,), -inf before data
    max_abs_df: np.ndarray  # (n_dense,), 0.0 before data
    def push(self, f: np.ndarray, done: np.ndarray) -> None: ...   # f (E, n_all), done (E,): one vectorized step
    def continue_from(self, other: "RunningStats") -> None: ...    # merges extremes; the next push starts new episodes
def even_weights(stats: RunningStats, k_gym: Mapping[str, float]) -> dict[str, float]: ...
def target_weights(stats: RunningStats, k_gym: Mapping[str, float]) -> dict[str, float]: ...
def smoothing_factor(rollout_steps: int, half_life: int | None) -> float: ...   # None -> 1.0
def step_towards(applied: Mapping[str, float], target: Mapping[str, float], factor: float) -> dict[str, float]: ...
class DegenerateComponentError(ValueError): ...
```

- [ ] **Step 1: Write failing tests** in `tests/test_online_rule.py`:
  - `test_stats_match_tracker_log`: random `(T=200, E=3, n=3)` float32 trace with one sparse component and random done flags, pushed row by row; `max_abs_df` equals `nanmax` of `consecutive_abs_df` with `sparse_event_mask` steps set to NaN, and `f_max - f_min` equals the pooled range, both exactly (`==`).
  - `test_one_step_episode_counts_for_range_only`: rows f=0, then f=5 with `done` on both; `f_max == 5`, `max_abs_df == 0`.
  - `test_sparse_event_step_excluded_from_changes_but_not_range`.
  - `test_continue_from_does_not_bridge_the_boundary`: warm-up ends at f=0, first training row f=100; `max_abs_df` unchanged by that row, `f_max == 100`.
  - `test_even_weights_worked_example`: ranges forward 5.735, ctrl 7.064, contact 20.509, `k_gym` 1, 0.5, 0.0005; every `weight * range` equals `K / 3` with `K = 5.735 + 3.532 + 0.0102545` (`approx`).
  - `test_target_weights_match_analytic_rows`: stats set from the Ant-v5 rows of `analytic_bounds.csv` (`range_min`, `range_max`, `max_abs_df`) reproduce its `raw_weight` (`approx(rel=1e-9)`).
  - `test_two_term_ratio_is_change_ratio`: for n=2, `ctrl/forward == approx(max_df_forward/max_df_ctrl)` under two different forward ranges.
  - `test_zero_range_names_the_term`: `pytest.raises(DegenerateComponentError, match="ctrl")` from both weight functions.
  - `test_no_change_observed_raises`: all `max_abs_df` 0 raises from `target_weights`.
  - `test_needs_two_dense_components`: `RunningStats(["a"], ["dense"])` raises `ValueError`.
  - `test_smoothing_factor`: `None -> 1.0`; `(20_000, 20_000) -> 0.5`; `(2048, 20_000) -> approx(1 - 0.5 ** 0.1024)`.
  - `test_step_towards_full_factor_is_exact`: factor 1.0 returns `target` exactly (no rounding from `a + 1*(t-a)`).
- [ ] **Step 2:** Run `uv run pytest tests/test_online_rule.py -q`; expect import failure.
- [ ] **Step 3:** Implement `src/darb/online_rule.py` to the signatures above. `push` casts to float32 then float64.
- [ ] **Step 4:** Run the same command; expect all pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(online): weight rule and running statistics`.

---

### Task 2: Warm-up, online callback and weight schedule

**Files:**
- Create: `src/darb/online.py`
- Modify: `src/darb/components.py` (`ReweightWrapper.set_weights`), `src/darb/training.py` (extract `build_model`)
- Test: `tests/test_online.py`, `tests/test_components.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
```python
# components.py
ReweightWrapper.set_weights(self, weights: Mapping[str, float]) -> None   # same validation and defaults as __init__
# training.py: the venv/VecNormalize/PPO construction now inside train_ppo, moved unchanged
def build_model(env_id: str, weights: Mapping[str, float] | None, seed: int, n_envs: int,
                env_kwargs: Mapping[str, Any], ppo_kwargs: Mapping[str, Any]) -> PPO: ...
# online.py
SCHEDULE_FILE = "weight_schedule.npz"
RULE = "consecutive_running_max_observed_range"
@dataclass(frozen=True)
class OnlineConfig:
    smoothing_half_life: int | None = None
    warmup_steps: int = 2048
    warmup_seed_base: int = 2_000_000
    rule: str = RULE                       # recorded; any other value raises ValueError
@dataclass
class WeightSchedule:                      # U = updates + 1; row 0 is the start (step 0, warm-up statistics)
    names: list[str]                       # dense names
    k_gym: np.ndarray                      # (n,)
    step: np.ndarray                       # (U,) training steps at which the row's weights took effect
    f_min: np.ndarray; f_max: np.ndarray; max_abs_df: np.ndarray   # (U, n) running statistics
    target: np.ndarray; applied: np.ndarray                        # (U, n); row 0 holds the even weights in both
def save_schedule(schedule: WeightSchedule, path: Path) -> None: ...
def load_schedule(path: Path) -> WeightSchedule: ...
def run_warmup(model: PPO, env_id: str, env_kwargs: Mapping[str, Any], config: OnlineConfig, seed: int) -> RunningStats: ...
class OnlineWeights(BaseCallback):
    def __init__(self, env_id: str, seed: int, out_path: Path, config: OnlineConfig,
                 env_kwargs: Mapping[str, Any] | None = None, log_to_mlflow: bool = True) -> None: ...
    schedule: WeightSchedule               # set at training end
    def _apply_weights(self, weights: Mapping[str, float]) -> None: ...   # sets every env's ReweightWrapper
def recompute_schedule(log: TrackerLog, start: WeightSchedule, config: OnlineConfig, rollout_rows: int) -> WeightSchedule: ...
```
- Behavior: warm-up and even weights in `_on_training_start`; statistics pushed in `_on_step` from `locals["infos"]` and `locals["dones"]`; update in `_on_rollout_end`. `k_gym` is each dense `ComponentSpec.weight`. Training envs must already carry a `ReweightWrapper` (built with `weights={}`), else `TypeError`. MLflow metric keys: `online/target/{component}`, `online/applied/{component}`.
- `run_warmup` steps `DummyVecEnv` + `VecNormalize(norm_reward=False)` around `make_env(env_id, **env_kwargs)`. It saves and restores the python, numpy and torch RNG states and the policy's training mode, and seeds torch inside with `warmup_seed_base + seed`.
- `recompute_schedule` uses only row 0 of `start` and vectorized `darb.tracker_log` functions, not `RunningStats`, so it checks the live path independently.

- [ ] **Step 1: Write failing tests.** In `tests/test_components.py`: `test_set_weights_changes_reward_and_rejects_sparse`. In `tests/test_online.py`, with Hopper-v5 and `n_steps=256, batch_size=64`, warm-up 256 unless stated:
  - `test_warmup_leaves_everything_untouched`: python, numpy and torch RNG states, policy parameters, `obs_rms`, training-env `qpos`, and the next `env.step` result are identical before and after.
  - `test_warmup_is_deterministic_and_depends_on_seed`.
  - `test_forced_default_weights_reproduce_default_arm`: a subclass whose `_apply_weights` ignores its input; after 1,024 steps every policy parameter and `obs_rms`/`ret_rms` equals (`torch.equal`, `==`) a run with `weights=None` and no online callback. Parametrize over Hopper-v5 and Ant-v5.
  - `test_even_weights_used_for_first_rollout_only`: record rewards from an unnormalized copy (`venv.get_original_reward()`) per step; rollout 1 equals `sum(even * f) + survive`, rollout 2 equals the schedule's row-1 applied weights (`approx(abs=1e-5)`, float32 rewards).
  - `test_schedule_matches_offline_recompute`: run with a `GradientTracker`; every array of `recompute_schedule(load_log(...), ...)` equals the saved schedule exactly. Parametrize `smoothing_half_life` over `None` and `20_000`, and `n_envs` over 1 and 2.
  - `test_all_envs_get_the_same_weights`: `n_envs=2`.
  - `test_schedule_round_trip`, `test_missing_reweight_wrapper_raises`, `test_unknown_rule_rejected`.
- [ ] **Step 2:** Run `uv run pytest tests/test_online.py tests/test_components.py -q`; expect failures.
- [ ] **Step 3:** Implement. `build_model` must keep the exact construction order of the current `train_ppo`.
- [ ] **Step 4:** Rerun; expect pass, along with `tests/test_training.py`. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(online): warm-up, per-rollout weight updates, weight schedule`.

---

### Task 3: Online jobs and value-function diagnostics

**Files:**
- Modify: `src/darb/experiment.py`, `src/darb/callbacks.py`
- Test: `tests/test_experiment.py`, `tests/test_callbacks.py`

**Interfaces:**
- Consumes: Task 2 (`OnlineConfig`, `OnlineWeights`, `SCHEDULE_FILE`).
- Produces:
```python
# callbacks.py
VALUE_DIAGNOSTICS = "value_diagnostics.csv"     # columns: update (1-based), step, explained_variance
class ValueDiagnostics(BaseCallback):
    def __init__(self, out_csv: Path) -> None: ...
# experiment.py: new last parameter
def run_job(..., mlflow_root: str | None = None, online: dict | None = None) -> str: ...
```
- `ValueDiagnostics` reads `model.logger.name_to_value["train/explained_variance"]` at each rollout start after the first and at training end. SB3 clears that dict when it dumps, after the rollout, so both points still hold the last update's value. It runs in every job.
- `online` holds `OnlineConfig` fields. When given, `weights` must be `{}` (else `ValueError`), `OnlineWeights` is added after the existing callbacks and writes `SCHEDULE_FILE`. `run.json` gets `"online"`: the full resolved `dataclasses.asdict(OnlineConfig(...))`, or `null`. MLflow params get `online.*` keys only for online jobs.

- [ ] **Step 1: Write failing tests:**
  - `test_value_diagnostics_has_every_update`: 3 rollouts give 3 rows with updates 1-3 and steps equal to 1x, 2x and 3x the rollout; values equal those captured by wrapping `model.train`.
  - `test_value_diagnostics_is_passive`: same final parameters with and without it.
  - `test_run_job_online_writes_schedule_and_settings`: the run dir holds the schedule, value diagnostics, tracker and eval files; `run.json["online"]` lists all four `OnlineConfig` fields.
  - `test_run_job_online_rejects_fixed_weights`.
  - `test_run_job_offline_records_null_online`.
- [ ] **Step 2:** Run `uv run pytest tests/test_experiment.py tests/test_callbacks.py -q`; expect the new tests to fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; expect pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(online): online jobs and per-update explained variance`.

---

### Task 4: Online arms and reused runs in study configs

**Files:**
- Modify: `src/darb/arm_study/config.py`, `src/darb/arm_study/commands.py`
- Test: `tests/test_arm_study_config.py`, `tests/test_arm_study_commands.py`

**Interfaces:**
- Consumes: Task 3 (`run_job(online=...)`), `OnlineConfig`.
- Produces config schema:
```yaml
arms:
  online: {online: {smoothing_half_life: null}}
  online_averaged: {online: {smoothing_half_life: 20000}}
reuse_runs: {config: ../stage2_baseline/config.yaml, arms: [default, analytic]}   # optional
```
```python
Study.is_online(self, arm: str) -> bool
Study.online_settings(self, arm: str) -> dict[str, Any] | None   # full resolved OnlineConfig dict, or None
Study.reused_arms -> list[str]                                    # property
Study.runs_root(self, arm: str) -> Path                           # <data>/runs, or the reused study's
```
- An online arm's `arm_weights` is `{}`. `job_kwargs` gains `"online"`; `SETTINGS_KEYS` gains `"online"` (missing in old `run.json` files compares as null). `run_dir` and `arm_run_dirs` go through `runs_root`.
- `cmd_train` never queues a reused arm. `arm_run_dirs` errors on a reused arm name the reused config path.
- Validation: an unknown key inside `online`, an unknown reused arm, or a reused online arm raises `ValueError`.

- [ ] **Step 1: Write failing tests:** `test_online_arm_job_kwargs`, `test_online_arm_unknown_key_rejected`, `test_reused_arm_reads_other_study`, `test_train_skips_reused_arms`, `test_reused_run_with_other_settings_is_stale`, `test_missing_reused_seed_names_study_and_seed`, `test_old_run_json_without_online_key_is_not_stale`.
- [ ] **Step 2:** Run `uv run pytest tests/test_arm_study_config.py tests/test_arm_study_commands.py -q`; expect the new tests to fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; expect pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(arm_study): online arms and runs reused from another study`.

---

### Task 5: Pairwise comparisons, equivalence and stability

**Files:**
- Create: `src/darb/pairwise.py`
- Test: `tests/test_pairwise.py`

**Interfaces:**
- Consumes: `darb.analysis` (`per_seed_scores`, `normalization_points`, `normalize`, `rolling_mean`, `threshold`, `default_improved`, `steps_to_threshold`, `steps_to_convergence`, `iqm`, `paired_bootstrap_iqm_diff`, `paired_stratified_bootstrap_iqm_diff`, `signed_rank`), `VALUE_DIAGNOSTICS`.
- Produces:
```python
EQUIVALENCE_CI = 0.90
MEASURES = ("auc", "final", "steps_to_threshold", "steps_to_convergence", "norm_auc")
STABILITY_MEASURES = ("largest_fall", "explained_variance")
@dataclass(frozen=True)
class Comparison:
    arm: str
    reference: str
    equivalence_margin: float | None = None
    stability: bool = False
@dataclass(frozen=True)
class TaskCurves:
    steps: np.ndarray
    curves: Mapping[str, np.ndarray]               # arm -> (n_seeds, P)
    budget: int
    explained_variance: Mapping[str, np.ndarray]   # arm -> (n_seeds,); only arms that have it
def largest_fall(curve: np.ndarray) -> float: ...   # max over t of (best rolling mean so far - rolling mean at t)
def load_explained_variance(run_dirs: Sequence[Path]) -> np.ndarray: ...   # per-run mean ignoring NaN; all-NaN raises ValueError
def pairwise_rows(task: str, data: TaskCurves, comparison: Comparison, default_arm: str) -> list[dict]: ...
def pooled_rows(tasks: Mapping[str, TaskCurves], comparison: Comparison, default_arm: str) -> list[dict]: ...
```
- `pairwise_rows` columns: `task, arm, reference, measure, arm_iqm, reference_iqm, diff, diff_low, diff_high, wilcoxon_p, n_seeds`; one row per measure, 95% intervals, `diff = arm - reference`. The threshold always comes from the default arm. `largest_fall` is on the normalized scale; `explained_variance` is as logged.
- `pooled_rows` measures: `norm_auc`, `norm_final`, plus the stability measures when `stability`. Columns: `arm, reference, measure, diff, diff_low, diff_high, diff_low_90, diff_high_90, equivalence_margin, equivalent, n_tasks, excluded_tasks`. `equivalent` is a bool on the `norm_auc` row when a margin is set, otherwise None; true only if `-margin < low_90` and `high_90 < margin`.

- [ ] **Step 1: Write failing tests:**
  - `test_largest_fall_uses_rolling_mean`: curve `[0, 3, 6, 9, 0, 0, 0]` has rolling means `[0, 1.5, 3, 6, 5, 3, 0]`, so 6.0; a rising curve gives 0.0.
  - `test_pooled_norm_auc_matches_aggregate_rows`: with reference = default, diff and 95% bounds equal `aggregate_rows`' exactly.
  - `test_equivalence_verdict_uses_90_interval`: monkeypatch or construct data where the 95% interval crosses the margin and the 90% does not; `equivalent is True`. Identical arms are equivalent; a shift of 0.3 is not.
  - `test_threshold_comes_from_default_arm`.
  - `test_explained_variance_ignores_nan_and_rejects_all_nan`.
  - `test_stability_rows_only_when_requested`.
- [ ] **Step 2:** Run `uv run pytest tests/test_pairwise.py -q`; expect import failure.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; expect pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(analysis): pairwise comparisons with equivalence and stability`.

---

### Task 6: Weight table, trajectory figure and analyze integration

**Files:**
- Modify: `src/darb/plots.py`, `src/darb/arm_study/commands.py`, `src/darb/arm_study/config.py` (validate `comparisons`)
- Create: `src/darb/weight_analysis.py`
- Test: `tests/test_plots.py`, `tests/test_weight_analysis.py`, `tests/test_arm_study_commands.py`

**Interfaces:**
- Consumes: Tasks 2, 4, 5.
- Produces:
```python
# weight_analysis.py
def load_applied_weights(run_dirs: Sequence[Path], max_points: int = 200) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(steps (P,), dense names, applied (n_seeds, P, n)); evenly thinned, first and last rows always kept."""
def weight_ratio_rows(task: str, arm: str, applied_final: np.ndarray, names: Sequence[str],
                      analytic: Mapping[str, float]) -> list[dict]: ...
# plots.py
def plot_weight_trajectories(steps: np.ndarray, applied_by_arm: Mapping[str, np.ndarray], names: Sequence[str],
                             references: Mapping[str, Mapping[str, float]], title: str) -> Figure: ...
```
- `weight_ratio_rows` columns: `task, arm, component, ratio_iqm, ratio_low, ratio_high, n_seeds`; the ratio is `(weight/first dense weight)` online over the same analytic ratio, one row per dense component after the first.
- Figure: one panel per dense component, shared axes, y label "Reward Weight (IQM, 95% Bootstrap CI)"; arm by color, dashed line for analytic and dotted for default, one legend below. `ARM_LABELS` gains the two online labels.
- Config: `comparisons:` list of `Comparison` fields; unknown arms or keys raise `ValueError`; stability needs both arms online.
- `cmd_analyze` additionally writes `pairwise.csv`, `pairwise_aggregate.csv` (more than one task), `weights.csv` and `<task>/weight_trajectories.png` when the config has comparisons or online arms. Existing files are unchanged for existing configs.

- [ ] **Step 1: Write failing tests:** `test_load_applied_weights_thins_and_keeps_ends` (5,000 rows give at most 200 points), `test_load_applied_weights_rejects_mismatched_steps`, `test_weight_ratio_is_one_for_analytic_weights`, `test_weight_trajectories_figure` (panel count, shared limits, x starts at 0, legend labels exactly "Online DARB", "Online DARB (Averaged)", "Analytic DARB", "Default Weights"), `test_analyze_writes_pairwise_and_weight_outputs`, `test_analyze_without_online_arms_writes_same_files_as_before`, `test_comparison_with_unknown_arm_rejected`.
- [ ] **Step 2:** Run the three test files; expect the new tests to fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; expect pass. Then check the baseline still reproduces: write a temporary config outside the repo with only the baseline's two arms, both reused, run `analyze` into a temporary results dir, and compare `comparison.csv` and `aggregate.csv` with `studies/stage2_baseline/results/` (`cmp`; expect identical). Put the command and output in the report. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(arm_study): pairwise tables, weight ratios and trajectory figure`.

---

### Task 7: Replay command

**Files:**
- Create: `src/darb/arm_study/replay.py`
- Modify: `src/darb/arm_study/__main__.py` (add `replay`; not part of `all`)
- Test: `tests/test_arm_study_replay.py`

**Interfaces:**
- Consumes: Task 4 (`arm_run_dirs`, `runs_root`), `IncrementalSummary`, `smoothing_factor`, `step_towards`.
- Produces:
```python
SCHEDULES = ("naive", "average_20k", "running_mean", "freeze_100k", "freeze_400k")
REPLAY_STATS = ("max", "p99", "decayed_max")
def replay_run(log: TrackerLog, k_gym: Mapping[str, float], rollout_rows: int, half_life: int) -> pd.DataFrame: ...
def cmd_replay(study: Study, tasks: Sequence[str]) -> None: ...   # writes results/weight_replay.csv
```
- Uses the `exclude_sparse_events` variant and observed ranges, updated every rollout. Even weights from the first rollout's ranges stand in for the warm-up start of `average_20k` and `running_mean`. `freeze_N` keeps the first weights set at or after step N.
- `replay_run` rows, per change kind x statistic x schedule x dense component after the first: `final_ratio` (weight over the first dense weight), `largest_jump_after_40960` (`exp(max|diff log ratio|) - 1` over updates after step 40,960), `settle_step` (first update after the last one more than 10% in log ratio from the naive rule's final ratio for the same kind and statistic; 0 if always inside, NaN if outside at the end). `cmd_replay` writes the median over seeds and `n_seeds`, and also `final_weight` medians for every dense component.
- Definitions go in the CSV's `.meta.json` as a `notes` field; add an optional `notes: str | None = None` to `write_table`/`write_meta` that is written only when given.
- Runs one worker process per run with at most `study.cfg["jobs"]` at once (percentile state is large).

- [ ] **Step 1: Write failing tests** on a small synthetic log: `test_naive_max_matches_target_weights` (against Task 1's `RunningStats` + `target_weights` on the same rows), `test_freeze_keeps_first_weights_after_step`, `test_running_mean_includes_even_start`, `test_settle_step_definition` (hand-built ratio series), `test_cmd_replay_writes_medians_and_notes`, `test_write_meta_unchanged_without_notes`.
- [ ] **Step 2:** Run `uv run pytest tests/test_arm_study_replay.py -q`; expect import failure.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; expect pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(arm_study): replay of alternative weight rules`.

---

### Task 8: Study configs and gate checks

**Files:**
- Create: `studies/stage2_online/config.yaml`, `studies/stage2_online/check_prefix.py`, `studies/stage2_online_smoke/config.yaml`
- Modify: `tests/test_stage2_configs.py`, `CLAUDE.md`, `AGENTS.md` (same Commands and Layout lines in both)
- Test: `tests/test_stage2_configs.py`, `tests/test_online_warmup_gate.py` (slow)

**Interfaces:**
- `stage2_online`: experiment `stage2_online`; arms default, analytic, online, online_averaged; `reuse_runs` from the baseline; the baseline's tasks, budgets, PPO, env, evaluation, tracker and timing values; seeds 0-14 (15-19 for Walker2d and Ant via `--tasks`/`--seeds`, stated in the header as for the baseline); schedule `studies/stage2_baseline/schedule.yaml`; comparisons: online vs analytic with `equivalence_margin: 0.15`, online_averaged vs online with `stability: true`, online_averaged vs analytic.
- `stage2_online_smoke`: the same, but trains all four arms itself, seeds 100 and 101 (two, so paired statistics are defined), `total_timesteps: 81920` per task, no `reuse_runs`.
- `check_prefix.py`: trains default and analytic, seed 0, 81,920 steps, every task, with `darb.runner` under `--schedule`, into `studies/stage2_online/data/prefix/` and a store there; then compares `eval.csv` rows (step, episode, seed, return, as text) at steps 0 and 40,960, and the first 5 episodes at 81,920, with the baseline's seed-0 files. Prints one line per run and exits non-zero on any difference.

- [ ] **Step 1: Write failing tests:** `test_online_shares_baseline_settings` (every `job_kwargs` field except `out_dir, experiment, config_path, arm, weights, online` equal for every task; reused arms' kwargs pass `check_run` against baseline-shaped `run.json`), `test_online_comparisons_pinned` (margin 0.15, half-life 20,000, warm-up 2,048, seed base 2,000,000), `test_online_smoke_budget`, and slow `test_warmup_even_weights_finite_for_every_study_run` (`build_model` + `run_warmup` + `even_weights` for all 70 task-seed pairs).
- [ ] **Step 2:** Run `uv run pytest tests/test_stage2_configs.py -q`; expect failures.
- [ ] **Step 3:** Write the configs and script; update both instruction files.
- [ ] **Step 4:** Rerun; expect pass. Run `uv run pytest tests/test_online_warmup_gate.py -m slow -q`; expect pass. Run the pre-commit commands.
- [ ] **Step 5:** Commit `feat(stage2_online): study and smoke configs, prefix and warm-up gates`.

---

### Task 9: Replay results, report correction, prefix check and smoke

**Files:**
- Create: `studies/stage2_online/results/weight_replay.csv` (+ sidecar), `studies/stage2_online_smoke/results/`
- Modify: `docs/stage2_baseline_report.md`, `docs/project_notes/{decisions,issues,key_facts}.md`

- [ ] **Step 1:** Checksum all 140 baseline tracker logs (`zipfile.ZipFile(p).testzip()`); expect 0 failures. Stop and report if any fail.
- [ ] **Step 2:** Run `uv run python -m darb.arm_study replay --config studies/stage2_online/config.yaml`; commit the CSV.
- [ ] **Step 3:** Correct the report's gap section and summary bullet with a dated note: keep the `k_c` finding, add the weight-ratio view and the two-term cancellation, using the CSV's all-seed numbers. No pre-registered result changes.
- [ ] **Step 4:** Run `check_prefix.py --schedule studies/stage2_baseline/schedule.yaml`; expect every run identical. Stop and report on any difference.
- [ ] **Step 5:** Run the smoke study `train` (same schedule) and `analyze`; verify each online schedule with `recompute_schedule`, look at every figure, and compare wall time per step between online and default arms.
- [ ] **Step 6:** Add ADR-021 (online rule, warm-up, arms, margin, reuse) and work-log entries, including the Ant `k_p` follow-up. Commit.

## After the plan

Whole-branch review (ADR-007), figures to the author, then the 140 full runs only on the author's go-ahead.
