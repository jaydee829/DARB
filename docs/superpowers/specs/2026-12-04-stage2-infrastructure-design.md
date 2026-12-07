# Stage 2, spec 2: training infrastructure (tracking, passive tracker, analysis, runner)

Date: 2026-12-04. Status: draft for author review. ADRs: 008 (stage-2 split), 011 (seeds, pairing, statistics),
012 (compute schedule), 005 (sparse-event steps), 003 and 010 (ranges, analytic arm).

## Intent

Spec 3 trains the baseline arms (default and analytic DARB, 15 paired seeds each, about 1M steps per run, four
MuJoCo v5 tasks) once, and spec 4 reuses those seeds (ADR-008). This spec builds what those runs need first, so
nothing has to be rerun:

- **Tracking**: every run's config, provenance and curves in MLflow.
- **Passive gradient tracker**: during every training run, record how much each reward component changes per step
  and log the `k_c` that DARB would set from it, without changing the reward.
- **Evaluation during training**: a learning curve per run on fixed episode seeds, scored by the raw default reward.
- **Analysis**: IQM, paired comparisons and convergence plots that spec 3 reports.
- **Runner**: runs (task, arm, seed) jobs within the author's machine schedule.

Why the tracker matters (author): the logs give spec 4 a starting point for its update cadence, and they show how
well the analytic calculations (spec 1) match what training actually sees as the dynamics get harder, from Hopper to
HalfCheetah and Ant. HalfCheetah is the one to watch (ADR-017).

## Goals

- The tracker saves enough raw data that spec 4 can replay any update rule (statistic, cadence, reset handling,
  pooling across vectorized envs) offline on spec 3's runs (author).
- Live shadow curves in MLflow: tracked max |Δf| and implied `k_c` per component over training, next to the
  analytic values.
- SB3's standard training stats (episode reward and length, losses, entropy, approx-KL, clip fraction, explained
  variance, fps) logged to MLflow (author).
- Training efficiency reported two ways, area under the evaluation curve (AUC) as the headline and steps to a
  threshold as the second measure (author).
- Paired statistics per ADR-011: paired percentile bootstrap, Wilcoxon signed-rank, IQM, between-arm correlation.
- A runner that never starts a job it cannot finish before the machine is needed.

## Non-goals

- Online DARB (spec 4): nothing here changes weights during training.
- The baseline runs, the 1M-step budget pilot and the arm definitions (spec 3).
- Mid-run resume (author: finishing a run is fine; notice is a few hours to a day).
- Observation or action logging (≈75 GB and ≈6 GB across spec 3). State-local rules (roadmap direction 6) would
  need a rerun; accepted.
- Retrofitting the stage-1 `studies/env_selection` runner.
- TensorBoard (MLflow's UI covers the same curves) and `rliable` (see Constraints).

## Anti-goals (would make this a failure even if it works)

- **The tracker or evaluation changes training.** A run with the callbacks must produce the same model parameters
  as the same run without them. Anything that consumes the training RNG, steps the training envs or updates the
  training `VecNormalize` stats breaks this.
- **MLflow becomes the only copy of a result.** Committed CSVs with `.meta.json` sidecars stay the record of
  results; MLflow is the index and the live view.
- **Analysis definitions chosen after seeing results.** AUC, threshold, IQM and bootstrap settings are fixed here,
  before spec 3 runs (ADR-011's "rule written down before seeing results").

## Constraints

- Gymnasium + SB3 + PyTorch, uv, Python 3.12 (ADR-001). No CoRL; nothing from `dubins-rl`.
- Code review before compute (ADR-007): only smoke-size runs in this spec.
- New dependencies, approved by the author 2026-12-04: `mlflow` and `scipy`. `rliable` was approved but does not
  work here: its newest release (1.2.0, Aug 2024) caps `arch < 8`, and `arch` 7.2 fails to import under pandas 3
  (checked 2026-12-04); the project requires pandas ≥ 3.1. The rliable definitions are reimplemented on numpy and
  scipy and cited (Agarwal et al., 2021, "Deep RL at the Edge of the Statistical Precipice").
- Machine: WSL2, 8 CPUs, ~7 GB RAM, ~61 GB free on the Windows drive (not the 945 GB `df` reports). Raw tracker
  logs for all of spec 3 are ≈6 GB (both tracked changes).

## Approaches (author chose 1, 2026-12-04)

1. **SB3 callbacks that read `info["darb_components"]`** (chosen). One tracker callback writes the raw log and the
   per-rollout summaries; an evaluation callback runs the learning-curve evaluation. Both are passed to `train_ppo`.
   Spec 4's online update fits the same callback (it would set the weights in each env), and it sees all vectorized
   envs in one place, so cross-env pooling rules are easy. Cost: tied to SB3's callback interface
   (`self.locals["infos"]`, `self.locals["dones"]`).
2. A recording wrapper inside each env plus a flushing callback. Recording is SB3-free, but each env sees only its
   own history, so pooling needs a central piece anyway: two components where one does.
3. Raw log only during training, every summary computed afterwards. Simplest training code, but no live curves,
   and spec 4 needs the live computation anyway, so it would be written twice.

## Design

### Passive tracker (`GradientTracker` SB3 callback)

Two per-step changes are tracked (author, 2026-12-04):

- **Consecutive** Δf = f[t] − f[t−1] within an episode: what a black-box online DARB can observe, and what spec 4
  will almost certainly use, since f(s, 0) is not computable in many environments.
- **Action-driven** Δf = f(s, a) − f(s, 0): the quantity spec 1's analytic bound measures (ADR-013). Computed on a
  separate shadow env per training env: before each training step the tracker copies the training env's full
  MuJoCo data (`mj_copyData`: integration state, warm start and derived quantities; Ant's forward reward reads
  body `xpos`, which lags `qpos` by one `mj_step` and is in no `mj_getState` spec) into the shadow, steps the shadow with a = 0,
  and reads its components; f(s, a) is the training step's own components. Same definition as spec 1's numerical
  tightness check (direct one-step simulation), so reuse that code where it exists. The shadow is only read from
  the training env, never written to it, so training stays passive.
- Purpose: compare the two over training on every task. If they differ little, that is evidence that, in MuJoCo
  at least, consecutive-step changes are a fair stand-in for control-driven change; if they differ, it sizes the
  gap spec 4 inherits.

- **Input**: on each `_on_step`, `infos[e]["darb_components"]` (unweighted `f_i`, all components including
  sparse ones) and `dones[e]` / `infos[e]["TimeLimit.truncated"]` for every env `e`. The env already reports
  `darb_components` (`ComponentRewardWrapper`).
- **Raw log** (for offline replay, author): per run, one compressed `.npz` saved with the model:
  - `f`: float32, shape `(steps_per_env, n_envs, n_components)`, the components of each transition.
  - `f0`: float32, same shape, the shadow env's components for the same pre-step state with a = 0.
  - `terminated`, `truncated`: bool, shape `(steps_per_env, n_envs)`.
  - `names`, `kinds` (dense/sparse), `dt`, `n_envs`, `timestep` of row 0.
  - Episode ids and Δf are derived, not stored. Δf is never taken across an episode boundary: the first transition
    of each episode has no predecessor (same rule as `darb.probes.gradient`). Under SB3 auto-reset the terminal
    transition's components are in that step's `info`; the reset observation has no components.
  - A reader function in the package rebuilds a per-env `ProbeData`-like view so existing statistics code
    (`gradient_stats`, `drop_sparse_event_steps`, `running_max`) applies unchanged.
- **Summaries** (to MLflow at the end of each PPO rollout, step = `num_timesteps`), for both the consecutive and
  the action-driven change:
  - Per component: max, p99, p95 and decayed max of |Δf| over all transitions so far, pooled across envs, plus the
    rollout's own max; observed range (max f − min f) so far.
  - Decayed max uses the same recursion as `gradient_stats`; the half-life counts pooled transitions (all envs,
    in step order then env order), default 10,000 as stage 1 (Claude's call; the raw log lets spec 4 replay
    per-env clocks).
  - Implied `w` and `k_c` over dense components for each statistic, on two range bases: observed range (fully
    empirical, what black-box online DARB would see) and the analytic range from spec 1's `analytic_bounds.csv`
    (isolates the gradient estimate from the range estimate). Both feed the comparison with the analytic `k_c`.
  - Each of the above twice: with all steps, and with sparse-event steps excluded (ADR-005 reports both). As in
    `drop_sparse_event_steps`, exclusion blanks |Δf| on event steps only; the observed range still uses every f
    (Claude's call, matching stage 1).
  - The analytic reference (ranges, max |Δf|, `k_c`) is read from `analytic_bounds.csv` at run start and its
    sha256 recorded as a tag. The live analytic-basis curves are a convenience; the raw log does not depend on
    them, so analysis always recomputes against the current spec-1 results and a spec-1 regeneration never forces
    a rerun (Claude's call).
- **Passive**: no randomness, no env stepping, no writes to wrappers. History is kept in memory (≈16 MB per 1M
  steps per array) and written at the end of training; a crashed run is lost anyway. Both arrays together are
  ≈6 GB across spec 3. The shadow step's cost is measured in the smoke study.

### Evaluation during training (`LearningCurveEval` SB3 callback)

- At step 0 (before any update; for a given seed the same policy in every arm, since arms share network init),
  every `eval_every` env steps (default 40,960 = 5 rollouts of 2048 × 4 envs, ≈25 points over 1M), and once at
  the end of training.
- Separate, un-reweighted env (`make_env(env_id)`, no `ReweightWrapper`), scored by the raw env reward, as
  `evaluate_yardstick` does today. Deterministic policy. Observations normalized with a frozen copy of the
  training `VecNormalize` obs stats at that moment (never updating them).
- Fixed episode seeds shared by every arm and seed (ADR-011): episode `i` resets with `eval_seed_base + i`;
  defaults `eval_episodes = 10`, `eval_seed_base = 1_000_000` (disjoint from training seeds).
- Per point: per-episode returns saved (CSV per run, written with the model) and mean return logged to MLflow.
- The final point is the run's final score. Spec 3 may raise `eval_episodes` for the final point; the callback
  takes a separate `final_eval_episodes`.

### MLflow tracking

- One local store for the whole repo: a single SQLite database `mlflow/mlflow.db` plus artifact directory
  `mlflow/artifacts/` at the repo root (gitignored), so every study's runs show in one `mlflow ui
  --backend-store-uri sqlite:///mlflow/mlflow.db`.
- Inside it, one experiment per study (e.g. `stage2_smoke`, spec 3's baseline study); one MLflow run per
  (task, arm, seed); run name `task/arm/seed`.
- Params: env id, arm, seed, weights, PPO kwargs, n_envs, total steps, eval and tracker settings.
- Tags: git sha and dirty flag, config sha256, package versions, Python version (same fields as `run.json`), and
  the paths of the run directory and raw tracker log.
- Metrics: SB3 logger output (via an SB3 `KVWriter` that forwards to MLflow), tracker summaries, eval means.
- Artifacts: `run.json` and the per-run eval CSV (small). Models and raw tracker logs stay in `data/` and are
  referenced by tag, not copied.
- `run.json` stays the run's source of truth; MLflow is written in addition, so analysis never needs MLflow.

### Analysis (`darb.analysis`)

All definitions fixed here, before spec 3:

- **Per-seed AUC**: trapezoid integral of the run's eval mean return over env steps from step 0 to the budget,
  divided by the budget (units: return). Points are at the same steps for every run.
- **Steps to threshold**: one rule for every task, so negative returns need no special case: threshold = default
  arm's step-0 IQM + 0.9 × (default arm's final IQM − its step-0 IQM). A seed's value is the first eval step at
  or above it. Seeds that never reach it are counted at the budget (conservative: understates the gap) and their
  count is reported per arm. (Claude's call on the 90% and the step-0 anchor.) Guard: when the default arm's
  final IQM is at or below its step-0 IQM for a task, the threshold sits at or below the start and every seed would
  "reach" it at step 0, so the measure is undefined for that task: its values are NaN and the comparison row sets
  `default_not_improved`. AUC is unaffected. When defined, it gets the same paired bootstrap interval on the IQM
  difference and the same Wilcoxon signed-rank as AUC. (Controller ruling 2026-12-04; author confirmed 2026-12-07.)
- **Steps to convergence** (author, 2026-12-07): reported on every task beside steps to threshold. Each seed's eval
  curve is smoothed by a trailing mean over 3 eval points (the first points average what exists so far). The seed
  converges at the first eval step where the smoothed curve reaches its step-0 value + 0.9 × (its best smoothed
  value − its step-0 value). The reference is the run's own best smoothed value, not its final value, so a curve
  that peaks and sags converges at the peak. A seed whose smoothed curve never rises above step 0 counts at the
  budget and is reported as not improved (`n_improved` per arm; Claude's call, matching unreached seeds). It is
  self-referenced, so an arm that plateaus early and low converges fastest: read it beside final return. Same
  paired bootstrap interval and Wilcoxon signed-rank as AUC.
- **IQM**: `scipy.stats.trim_mean(x, 0.25)`.
- **Bootstrap**: percentile intervals, 10,000 resamples, fixed RNG seed, numpy index resampling. Paired: one
  resample draws seed indices once and applies them to both arms, so the interval is on the IQM difference with
  pairing kept. Cross-task aggregates resample stratified by task. BCa not used (author and Claude, 2026-12-04:
  with 15 seeds the IQM bootstrap distribution is lumpy and BCa's correction terms are noisy).
- **Signed-rank**: `scipy.stats.wilcoxon` on per-seed paired differences.
- **Between-arm correlation**: Spearman correlation of paired per-seed scores (ADR-011 asks for it).
- **Per task first**: per-task results are primary. Cross-task aggregates are secondary and normalize each task
  as (score − default step-0 IQM) / (default final IQM − default step-0 IQM), so the default arm runs 0 → 1 and
  negative or near-zero returns cause no division problem (Claude's call).
- **Plots** (matplotlib, saved with `.meta.json` sidecars):
  - Learning curves: IQM of eval return vs steps per arm, with bootstrap bands.
  - Reward change vs bound (`df_vs_bound`): tracked |Δf| statistic over the analytic max |Δf|, one panel per dense
    component, color = statistic, line style = action-driven or consecutive (how close training gets to the spec-1
    bound, and how much the two kinds of change differ). Replaces the separate gradient-match and
    consecutive-vs-action figures (author feedback 2026-12-07: fewer, denser panels).
  - Controllability gain error (`kc_error`): tracker-implied `k_c` minus analytic `k_c`; columns = kind of change,
    rows = range basis (analytic, observed), color = component, line style = statistic. Replaces the per-statistic
    shadow-convergence panels, whose 0–1 scale hid the differences.
  - House style (author, 2026-12-07): plain-language labels with mathtext symbols, step axes from 0 (tracker figures from the tick at or below their first summary), shared bounds
    for panels of one metric, one legend centered below multi-panel figures, faint dashed grey grids, solid edges.

### Runner (`darb.runner`)

- **Jobs**: one per (task, arm, seed), output directory keyed on those three; a job whose directory holds a
  complete run with matching settings is skipped (the stage-1 settings-check pattern). Written to a temp dir and
  renamed on success.
- **Seed blocks**: CLI `--seeds 0-4` (ADR-011 blocks 0–4, 5–9, 10–14).
- **Stop file**: if `<data_dir>/STOP` exists, no new job starts; running jobs finish (ADR-012).
- **`--jobs N`**: overrides the concurrency cap for this invocation.
- **Schedule** (ADR-012): a YAML list of windows (days of week, start, end, max jobs, low priority yes/no). A
  window with max jobs 0 means the machine is needed. Times are the machine's local time; a window may cross
  midnight. The cap is a function of time c(t); running jobs always count against it. A job may start at t0 only
  if, over its estimated duration × 1.25 (margin), c(t) ≥ (jobs still running at t) + 1 throughout. So a job may
  run on into a following window whose cap still admits it, and the runner never leaves more jobs running than a
  coming window allows (Claude's call). Estimated duration: the max over finished runs of the same task and budget
  when available, else the config's per-step cost.
- **Low priority**: jobs in a low-priority window start their process with a raised nice value. Each job runs in
  its own process (no worker reuse), so the nice value and torch thread count are set per job.
- **Ordering**: longest first within the allowed set, as stage 1.
- The runner is generic: a job carries its weights (or None for the default arm), so spec 3 defines arms in its
  study config.

### Smoke study

- `studies/stage2_smoke/`: config and runner script that train Hopper with two arms (default and spec-1 analytic
  weights) × 2 seeds × a few rollouts, with the tracker, evaluation and MLflow on; then run the analysis and write
  tables and plots. This is the end-to-end check and the timing check for tracker and evaluation overhead
  (reported in the spec-2 notes; the 1M budget pilot is spec 3's).

## Review focus (what tests must pin)

- Passivity: same seed, same budget, with and without both callbacks → identical policy parameters and
  `VecNormalize` stats.
- Shadow env: f0 equals a fresh one-step simulation from the same state with a = 0 (spec 1's numerical check), and
  with a = 0 actually taken, f0 equals f; the shadow never alters the training trajectory.
- Episode boundaries: consecutive Δf never spans an episode end, for terminated and truncated episodes, in every env of the
  vector; replay from the raw log reproduces the live summaries exactly.
- Eval seeds: two arms evaluate on identical start states; eval never updates training normalization stats.
- Concurrent MLflow writes from several job processes to one SQLite store succeed (smoke with ≥ 2 jobs).
- Runner: a job is never started past its window; STOP prevents new starts but lets running jobs finish; a
  finished job is never rerun; a failed job leaves no directory that looks complete.

## Left to the builder

- Module boundaries and names within `src/darb/` beyond those named above.
- The SB3→MLflow `KVWriter` details and metric naming scheme (keep it consistent and documented).
- How the runner manages processes (pool with one task per child, or explicit processes), within the rules above.
- Plot styling.
