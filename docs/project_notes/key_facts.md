# Key Project Facts

This file tracks important project configuration, constants, and environment details.

## Project Overview
- **Project Name**: DARB (Dynamics-Aware Reward Balancing)
- **Description**: Research repo porting DARB from the author's dissertation off CoRL onto Gymnasium + SB3; stage 2 estimates max gradients from experience.

## Repository
- **Remote**: https://github.com/jaydee829/DARB (`origin`); default branch `main`; work lands via PRs from feature branches.

## Local Development
- **OS / Runtime**: WSL2 Linux, 8 CPUs, ~7 GB RAM, CPU-only training; Python 3.12 via uv.
- **Compute schedule (author, 2026-12-07)**: full use overnight (17:00-06:00) and weekends; weekdays 06:00-17:00 background only (low priority). Multi-day runs are fine.
- **Setup**: `uv sync`; tests `uv run pytest -q` (slow: `-m slow`); lint `uv run ruff check . && uv run ruff format src tests studies`; types `uv run ty check`.
- **Study runner**: `uv run python studies/env_selection/run.py all --config studies/env_selection/config.yaml`.
- **Analytic-gradient study (stage 2, spec 1)**: `uv run python studies/analytic_gradients/run.py all --config studies/analytic_gradients/config.yaml` (~10 min, CPU); results in `studies/analytic_gradients/results/` (`analytic_bounds.csv`, `tightness.csv`); derivations in `docs/analytic_gradients.md`.
- **MLflow (stage 2, spec 2)**: single store `mlflow/mlflow.db` (+ `mlflow/artifacts/`) at the repo root, gitignored; one experiment per study. UI: `uv run mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db`. Create the store and experiment before launching parallel jobs (`bugs.md`).
- **Smoke study (stage 2, spec 2)**: `uv run python -m darb.arm_study all --config studies/stage2_smoke/config.yaml` (about 2 min; subcommands `train`, `analyze`, `timing`, `budget`; `--tasks`/`--seeds` narrow a run; STOP file `studies/stage2_smoke/data/STOP`); results in `studies/stage2_smoke/results/`.
- **Raw tracker log**: `tracker.npz` per run, about 0.2 MB for a 16,384-step Hopper run (compressed); spec estimate about 6 GB across spec 3.

## Technology Stack
- **Key Libraries**: gymnasium[mujoco] (v5 envs), highway-env 1.12.2, stable-baselines3, torch (CPU index), numpy, pandas, matplotlib.
- **Testing**: pytest (`slow` marker excluded by default), ruff (line length 120), ty.

## Stage-2 PPO settings (ADR-019, 2026-12-09)
- **Hyperparameters**: RL Zoo `ppo.yml` at `eec15dc22e` (tuned Walker2d/HalfCheetah, untuned `mujoco-defaults` for Hopper/Ant), SB3 2.9.2 defaults otherwise; n_envs 1; Ant-v5 `include_cfrc_ext_in_observation: false`. Per-value provenance and reproduction evidence: `docs/hyperparameters.md`.
- **Job cap**: 4 concurrent jobs at full use (author, 2026-12-07; one per physical core).

## Stage-2 pilot and baseline (spec 3, done 2026-12-17)
- **Commands**: `uv run python -m darb.arm_study {train,budget,analyze} --config studies/stage2_{pilot,baseline}/config.yaml --schedule studies/stage2_baseline/schedule.yaml` (`--tasks`, `--seeds` narrow a run). Run `analyze` only when no training is running (memory). A rerun skips finished runs and restarts partial ones (no mid-run resume, ADR-018).
- **Budgets** (pilot, bce2dbb): Hopper 1,310,720; Walker2d 1,433,600; HalfCheetah 1,597,440; Ant 2,908,160 steps.
- **Measured step cost** (pilot, s/step at up to 4 jobs, slowest run): Hopper 0.0045, Walker2d 0.0108, HalfCheetah 0.0079, Ant 0.0053. Callback overhead 0.29-0.40; peak memory 1.0-1.5 GB per job.
- **Baseline**: seeds 0-14 for every task, plus 15-19 for Walker2d and Ant (fourth-block rule); 140 runs, 367 job-hours. Pilot seeds 100-102 are never reported. Report: `docs/stage2_baseline_report.md`; results `studies/stage2_baseline/results/` (8388b8e).
- **Machine**: overnight laptop shutdowns (~23:30 on 2026-12-09 and 12-10) and one WSL termination cost only the runs in progress at the time; the author is handling their cause separately.

## Study Configuration (env_selection)
- **Budgets**: MuJoCo 409,600 train steps, 50k probe steps; highway 20k train, 5k probe, 50 eval episodes.
- **Seeds**: 6 probe seeds, 3 train seeds, 6 parallel jobs.
- **Artifacts**: `studies/<name>/results/` committed (CSVs + `.meta.json` sidecars); `studies/<name>/data/` gitignored and regenerable.

## Reference Material (read-only, outside repo)
- **Reference implementation**: `/mnt/c/dev/DARB/dubins-waypoint` (Distribution A; source of DARB behaviour; dissertation PDF in `docs/`).
- **VariableSpeedDubins**: https://github.com/jaydee829/VariableSpeedDubins (MIT).
- **CoRL**: https://github.com/act3-ace/CoRL (reference only, never a dependency).
- **dubins-rl**: do not use or copy (not publicly released).

## Usage Tips
- Organize facts by category; prefer bullet lists over tables for easy editing.
- Prefer documented facts here over assumptions when looking up config.

## SECURITY — What NOT to Store

This file is committed to version control. **Never** put secrets here (passwords, API keys, tokens, `.env` contents). Store only names/locations of secrets.
