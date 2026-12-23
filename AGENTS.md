# AGENTS.md

Guidance for AI coding agents (Cursor, Codex, Antigravity, Claude Code, etc.) working in this repository.
Keep it in sync with `CLAUDE.md`; both carry the same project rules and memory protocols.

## Purpose

Research repo for **DARB (Dynamics-Aware Reward Balancing)**, moving it off the CoRL/Ray-RLlib stack and onto
standard, widely used RL tooling (Gymnasium environments and wrappers, plus standard algorithm libraries) so the
results reach a wider research audience. **Do not add a CoRL dependency.** CoRL code in the reference repo is a
spec to port, not something to import. The dissertation and `dubins-waypoint` code are Distribution Statement A
(public release) and CoRL is public (https://github.com/act3-ace/CoRL); the AFRL/CUI headers in the old code are
stale. Reusing that code is fine, but check DARB code against the dissertation theory and report discrepancies to
the user rather than silently fixing them.

Planned stages:
1. **Simulator selection + faithful port.** Pick an open-source simulator / Gymnasium environment that can host
   the DARB version in the reference implementation (2-D variable-speed Dubins waypoint navigation, plus the
   cartpole sanity case), and reproduce the dissertation's analytic-gradient DARB there.
2. **Gradient-free extensions.** Extend DARB to environments where the maximum state/reward gradient cannot be
   derived analytically (black-box dynamics), e.g. online estimation of max gradients from rollouts.

## Commands

- Tests: `uv run pytest -q` (excludes `slow`). Slow tests: `uv run pytest -m slow -q`. Single test:
  `uv run pytest tests/test_study.py::test_kc_spread -q`.
- Lint/format: `uv run ruff check . && uv run ruff format src tests studies`. Type check: `uv run ty check`.
- Env-selection study: `uv run python studies/env_selection/run.py all --config studies/env_selection/config.yaml`
  (or one subcommand: `probe-random`, `train-default`, `probe-trained`, `weights`, `train-arms`, `evaluate`,
  `figures`). Training beyond smoke size needs the code-review gate first.
- Stage-2 smoke study (Hopper, 2 arms x 2 seeds, MLflow + tracker + eval):
  `uv run python -m darb.arm_study all --config studies/stage2_smoke/config.yaml` (or `train`, `analyze`,
  `timing`, `budget`; `--tasks` and `--seeds` narrow a run).
  MLflow UI: `uv run mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db`.
- Online DARB study (`studies/stage2_online/config.yaml`; default and analytic runs reused from stage2_baseline).
  Run in this order, from the repo root, with `--config studies/stage2_online/config.yaml` on each
  `uv run python -m darb.arm_study <command>`: `replay`; `uv run python studies/stage2_online/check_prefix.py
  --schedule studies/stage2_baseline/schedule.yaml` (prefix check; retrains 8 short runs each time, so rerun it after
  training-code changes); the smoke study (`--config studies/stage2_online_smoke/config.yaml`, `train --schedule studies/stage2_baseline/schedule.yaml`, then
  `analyze`); whole-branch review; then `train --seeds 0-4`, `5-9`, `10-14` and `15-19 --tasks Walker2d-v5,Ant-v5`, each with `--schedule studies/stage2_baseline/schedule.yaml`;
  then `analyze` alone. The full runs need the author's go-ahead.

## Working rules

- Python tooling: uv only (`uv add`, `uv run`, `uv sync`); pytest; ruff; `ty` for types; type hints on all
  signatures; Google-style docstrings; comments explain why, not what. Follow TDD.
- **Code review before compute:** before any experiment or training run beyond a smoke test, review the code it
  depends on (reward and env code, configs, metric logging) and confirm it is correct.
- Commit at sensible checkpoints; don't push unless asked.

## Layout

- `src/darb/`: the reusable, tested package (DARB math, component wrappers and adapters, gradient probe, training,
  study aggregation, provenance).
- `studies/<name>/`: one config per study, plus a runner unless it is an arm-comparison study (a config of
  `darb.arm_study`, no runner); `results/` (CSVs, figures, `.meta.json` sidecars) is
  committed, `data/` (probes, checkpoints) is gitignored and regenerable.
  `studies/stage2_online/` holds the online-DARB config and its prefix check; `studies/stage2_online_smoke/` is its
  four-arm smoke config.

## Reference material (outside this repo, read-only)

Under WSL the Windows checkout `C:\dev\DARB\` is at `/mnt/c/dev/DARB/`:

- `dubins-waypoint/` — the CoRL-based reference implementation and the source of truth for DARB behavior. Has
  its own `CLAUDE.md`.
  - `experiments/darb/utils/reward_balancing.py` — the pure DARB math (numpy only, no CoRL): `calculate_weights`,
    `calculate_c_gain`, `calculate_gain`, `sigmoid_derivative`, `poly_derivative`. Port this directly.
  - `experiments/darb/rewards/reward_balancer.py` — `GradBalancedReward`, the CoRL reward wrapper. Its
    `calc_df_ds` dispatch hard-codes analytic df/ds per reward shape (sigmoid / polynomial decay / cosine) and
    **silently falls back to 1.0 for unrecognized rewards**. Don't carry that fallback over.
  - `experiments/darb/config/common/rewards/sparse/balanced_{d,dh,dhs}_rewards.yml` — the concrete
    `max_reward` (K), `max_s_grads`, `s_limit`, `time_step` constants for the Pos/PH/PHS subtasks.
  - `test/test_reward_balancing.py` — pins the DARB math, including the dissertation §3.4.2 oracle
    (k_ψ = 291.57, k_d = 68.43). Port these tests first; they are the acceptance check for stage 1.
  - `docs/dissertation.pdf` — owner-locked; pypdf opens it with an empty password. §3.4.2 (PDF pages 82–86) is
    the DARB formulation and worked example. Chapter IV holds the empirical baseline; §5.2 lists future work.
  - `docs/research_roadmap.md` — research directions. Direction 1 (online DARB from tracked max gradients) is
    stage 2 of this repo. Directions 5–8 cover dense+sparse, state-local, generalization, and learned baselines.
  - `docs/sparse_dense_darb.md` — candidate approaches (A–G) for unifying dense and sparse reward balancing.
- `VariableSpeedDubins/` — min-time variable-speed Dubins solver, used as the optimality baseline
  (`OptimalityRatio` metrics).
- `safe-autonomy-dynamics/` — public Dubins dynamics implementation. Candidate to wrap or port as a Gymnasium env.
- `dubins-rl/` — **do not use or copy from it.** It wasn't publicly released with the rest of the code.
- `CoRL/` — the framework being replaced. Only consult it to understand reference behavior.

## DARB in one paragraph

For reward components i with normalized reward f_i: compute w_i = max|ḟ_i|·Δt / (max f_i − min f_i), where
max|ḟ_i| = (df_i/ds)·max(ds/dt). Then the controllability gain is k_c,i = (1 − w_i/Σw) / (n − 1), and the final
gain is k_i = K · k_p,i · k_c,i / Σ(k_p·k_c), where k_p is the designer's priority and K is the max total reward.
A component that a single action can change *less* gets *more* weight. The reference computes the gains
analytically from config constants. Stage 2 replaces `max(ds/dt)` (and possibly df/ds) with quantities estimated
from experience. That makes the reward non-stationary, so the update cadence, the statistic used (max vs.
quantile vs. decayed max), and where the tracked maxima live across episode resets (and across vectorized envs)
are all research design questions, not implementation details.

## Project Memory System

This project maintains institutional knowledge in `docs/project_notes/` for consistency across sessions.

### Memory Files

- **bugs.md** - Bug log with dates, solutions, and prevention notes
- **decisions.md** - Architectural Decision Records (ADRs) with context and trade-offs
- **key_facts.md** - Project configuration, budgets, reference locations, important URLs
- **issues.md** - Work log and open items (stage-2 backlog, author theory items)

### Memory-Aware Protocols

- **Before proposing architectural or methodological changes:** check `decisions.md`; if a proposal conflicts with an
  ADR, acknowledge it and explain why revisiting is warranted.
- **When encountering errors or bugs:** search `bugs.md` for similar issues; document new bugs and solutions when resolved.
- **When looking up configuration:** check `key_facts.md`; prefer documented facts over assumptions.
- **When completing work:** log it in `issues.md` with date, brief description and links (spec, report, PR).
- **When the user requests memory updates:** update the appropriate file in its established format.

### Style Guidelines for Memory Files

- Prefer bullet lists over tables; keep entries concise (1-3 lines); always include dates; include links.
- Manual cleanup of old entries is expected (not automated). Never store secrets.
