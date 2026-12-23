# Bug Log

This file tracks project bugs, their root causes, solutions, and prevention strategies.

## Templates

### YYYY-MM-DD - Brief Bug Description
- **Issue**: What went wrong (the observable symptom)
- **Root Cause**: Why it happened (the underlying cause, not the symptom)
- **Solution**: How it was fixed (specific change, file, or approach)
- **Prevention**: How to avoid it in the future

## Log

<!-- Newest first. -->

### 2026-12-01 - highway-env random probes not reproducible
- **Issue**: Same seed gave different highway random-policy probes.
- **Root Cause**: highway-env replaces `action_space` on `reset()`, discarding the seeded RNG.
- **Solution**: `collect` reseeds the action space after every reset from `default_rng(seed)` (`src/darb/probes/gradient.py`).
- **Prevention**: `test_random_probes_reproducible_for_same_seed`; always reseed spaces after reset for third-party envs.

### 2026-12-01 - Crash steps set highway's dense max |Δf|
- **Issue**: highway `high_speed` max |Δf| (and k_c spread 2.0) came from collision steps, not controllability.
- **Root Cause**: The crash discontinuity leaks into the dense term on the step a sparse term fires.
- **Solution**: Report both variants; DARB arm uses `exclude_sparse_event_steps` (author ruling, `config.yaml` `arm_variant`). Spread becomes 1.018.
- **Prevention**: Always report dense gradient stats with and without sparse-event steps.

### 2026-12-01 - DARB ctrl weight ~10,000x default
- **Issue**: Early DARB arm gave MuJoCo ctrl a weight four orders of magnitude above default.
- **Root Cause**: Observed (tiny) ctrl range used as Eq. 15's range; deterministic trained probes barely moved ctrl.
- **Solution**: Analytic bounds for bounded components (ctrl from action space, Ant contact from contact_force_range, excluding world body) + stochastic trained probes.
- **Prevention**: `results/range_sensitivity.csv` shows bound-vs-observed for every bounded component.

### 2026-12-01 - torch CPU index shadowed numpy
- **Issue**: `uv sync` pulled numpy from the PyTorch CPU index.
- **Root Cause**: Extra index applied to all packages.
- **Solution**: `[[tool.uv.index]]` with explicit `[tool.uv.sources]` for torch only (`pyproject.toml`).
- **Prevention**: Pin alternative indexes to named packages.

### 2026-12-04 - Parallel jobs race on a fresh MLflow SQLite store
- **Issue**: First smoke `train` with 2 jobs: one job died with `duplicate column name` (`ALTER TABLE metrics ADD COLUMN step`).
- **Root Cause**: Each spawned job found no `mlflow.db` and ran MLflow's schema migration at the same time.
- **Solution**: The study's `train` command calls `get_or_create_experiment` in the parent before `run_queue` (`studies/stage2_smoke/run.py`).
- **Prevention**: Always create the store and experiment before launching job processes; spec 3's runner must do the same.

### 2026-12-22 - Offline schedule recompute off by 1-3 ulp with three dense components

- **Symptom**: `recompute_schedule` differed from the saved schedule in the last bits when a task had three dense components (Ant); two-component tasks matched exactly.
- **Root Cause**: It passed `np.float64` values to `calculate_weights`, while the live rule passes Python floats. Python 3.12's `sum()` uses compensated summation only for plain floats, so `calculate_c_gain`'s sum rounded differently.
- **Solution**: `recompute_schedule` converts the ranges and changes with `.tolist()` before the call (`src/darb/online.py`); `tests/test_online.py` checks exact equality with three dense components.
- **Prevention**: When an offline check must equal a live path bit for bit, give both the same scalar types, not only the same values. The check never runs in training, so the live schedules were unaffected.


## Usage Tips

- Log bugs that are **recurring or instructive**, not every trivial typo.
- Keep each field to 1-3 lines. Link to the PR or commit that fixed it when useful.
- Search this file before debugging a familiar-feeling error
  (`Grep(pattern="connection refused", path="docs/project_notes/bugs.md", -i=true)`).
- Always lead with a date so entries stay temporally ordered.
