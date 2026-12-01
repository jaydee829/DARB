# Stage 1: Environment-family selection for DARB — design

## Intent

DARB (Dynamics-Aware Reward Balancing; dissertation §3.4) needs a home on standard RL tooling
(Gymnasium + standard algorithm libraries) instead of CoRL, so the work can reach the widest
research audience. This study picks the environment family (or families) that DARB research
will run on, starting with **general RL benchmarks** because the hope is that DARB is widely
applicable. Aerospace environments (PyFlyt, JSBSim-based) are deferred, not excluded. A custom
Dubins environment is explicitly out of scope for now.

The selection must rest on evidence about DARB itself (does each candidate give DARB
something to balance, and can the stage-2 gradient estimate be computed there?) rather than on
reputation alone.

## Goals

1. A ranked recommendation of environment family/families, with a written report.
2. Measured, per-environment evidence for each finalist: empirical per-component reward
   gradient statistics, resulting `k_c`, and whether reweighting changes learning.
3. **Implied-priority analysis** (user's request): for environments that ship with hand-tuned
   default reward weights (e.g. Gymnasium MuJoCo v5), compare those defaults with DARB's
   `k_c`. Because DARB gives `k ∝ k_p · k_c`, the defaults imply a priority
   `k_p,implied ∝ k_default / k_c` (normalized to sum to 1). Report it per environment. This
   indicates (a) how much hand-tuning DARB could have saved, and (b) what designers effectively
   prioritized, which may generalize across environments.
4. Code that is **kept, tested, and reusable**: the component-reward wrapper, the empirical
   gradient probe, and the DARB math become the start of the research package; the study is a
   re-runnable consumer of it.

## Non-goals

- A Dubins environment (the MIT-licensed Python VSD implementation at
  https://github.com/jaydee829/VariableSpeedDubins is available for later).
- Running the actual DARB research experiments (multi-seed comparisons, statistics for
  publication). The learning check here is a short sensitivity probe only.
- Anything from CoRL as a dependency.

## Anti-goals (failure even if it "works")

- Throwaway analysis code, or results that cannot be regenerated from the repo.
- Picking a family where DARB has nothing to balance (components with near-identical
  controllability → `k_c` ≈ uniform) or where reward components can't be separated.
- Copying code from `dubins-rl` (Distribution C) or CUI-marked CoRL configs into this repo.

## Constraints

- uv-managed project; pytest; ruff; `ty`; Google-style docstrings; type hints (user defaults).
- Gymnasium API; candidate packages must be maintained, permissively licensed, installable via uv.
- RL library: **Stable-Baselines3** (user decision; active — 2.9.0, Jun 2026; adds PyTorch).
  Revisit if stage 2 needs training-loop changes SB3 can't express via callbacks/wrappers.
- DARB math is **reimplemented from the dissertation equations** (Eqs. 13, 15/21d), not
  copied from `dubins-waypoint` (whose files carry AFRL distribution headers). The reference
  repo's tests are used as a behavioral spec, notably the §3.4.2 oracle
  `k_ψ = 291.57, k_d = 68.43`.

## Approaches considered

1. **Desk study only** — score ~6 families against criteria. Cheap, but cannot tell whether
   DARB has anything to balance in each.
2. **Desk screen, then hands-on probes of the top 2–3** — measure per-component reward
   gradients, `k_c`, implied `k_p`, and a short reweighting-sensitivity training check.
   **Chosen**: decides on evidence about DARB itself without starting the research early,
   and the probe code is stage 2's first building block.
3. **Full baseline training on every candidate** — strongest evidence, but days of compute
   and it duplicates the real research.

## Design

### Phase A — desk screen

Longlist: Gymnasium MuJoCo v5, MO-Gymnasium, DeepMind Control (via Shimmy),
Gymnasium-Robotics, highway-env, Meta-World.

Criteria, recorded as a table in the report:
- License; maintenance (last release, Gymnasium-version compatibility); install footprint.
- Can reward components be obtained separately (info dict, vector reward, or reconstructable)?
- Number and character of components (dense / sparse / terminal; bounded vs unbounded).
- Are the default weights hand-tuned (needed for the implied-priority analysis)?
- Is max gradient analytically intractable (desired: that's what stage 2 targets)?
- Recognition in reward-design / multi-objective RL literature.
- Compute cost per probe run on this machine.

Output: shortlist of 2–3 finalists with the reasoning. Gymnasium MuJoCo v5 is the expected
anchor (components exposed in `info` as `reward_forward`, `reward_ctrl`, `reward_survive`,
`reward_contact`; weights are constructor kwargs); the screen decides the others.

### Phase B — probes on finalists

For each finalist environment (a few tasks per family, e.g. Hopper/Walker2d/Ant/HalfCheetah):

- **P1 Component extraction.** A wrapper exposes the per-step component vector. It must
  recover *unweighted* component values `f_i` (info entries are typically already multiplied
  by their weight) and verify `Σ w_default,i · f_i` equals the env's scalar reward.
- **P2 Empirical gradient statistics.** Per component: `|f_i(t+1) − f_i(t)| / Δt` and the
  observed range of `f_i`. Statistics: max, p99, p95, exponentially-decayed max; convergence
  vs sample count; spread across seeds. Collected under (a) a random policy and (b) a briefly
  trained SB3 policy, since state visitation differs and DARB cares about achievable change.
- **P3 Weights.** From P2, compute `w_i`, `k_c`, and DARB gains (`k_p = 1`), and the implied
  `k_p` from the default weights. Report how sensitive these are to the statistic chosen.
- **P4 Reweighting sensitivity.** Short SB3 training (few seeds, small budget) under default,
  equal, and DARB (`k_p = 1`) weights, scored on a common yardstick: the environment's
  default-weighted return (and any task success metric). Purpose: does reweighting move
  learning at all — not a DARB-wins claim.

### Code layout and recomputability

- Package (tested, reusable): DARB math (weights → `k_c` → `k`), the component-reward
  wrapper with per-family adapters, and the empirical gradient probe. These are the seeds of
  stage 2.
- `studies/env_selection/`: a config file (candidates, tasks, seeds, step budgets, statistics),
  one entry-point script that runs probes from the config, the report, and committed results.
- Committed: summary tables (CSV) and figures used by the report. Each result file records
  the git commit, package versions, and config hash that produced it.
- Not committed (gitignored): raw rollouts and SB3 checkpoints; regenerable from config +
  seeds + `uv.lock`.

### Component-handling rules

- **Sparse / constant-while-alive terms are excluded from `k_c`** (user decision). Combining
  sparse and dense rewards is an open DARB research question (`docs/sparse_dense_darb.md` in the
  reference repo). In MuJoCo v5 locomotion the only such term is `reward_survive`
  (healthy_reward); other families may have more (e.g. highway-env collision). Apply the same
  rule everywhere, and list the excluded terms per environment in the report. So Hopper,
  Walker2d and HalfCheetah are balanced over two components (forward, ctrl); Ant and Humanoid
  over three (forward, ctrl, contact).
- **Action-dependent terms (control cost) are measured as-is** (user decision). They are fully
  controllable, so DARB giving them the least weight is the intended result. This matches
  classical control, where feedback gains are kept below 1 to avoid destabilizing the system.
- **Implied priority uses range-normalized units** (my call): DARB gains multiply
  range-normalized `f_i` while default weights multiply raw `f_i`, so
  `k_p,implied ∝ k_default,i · range(f_i) / k_c,i`, normalized to sum to 1. The range of
  unbounded components (forward velocity) comes from the trained policy's rollouts; the report
  shows sensitivity to that choice.
- **P4's DARB weights use the trained-policy statistics** (my call).

### Probe validation on cartpole (my call)

Run the P2 probe on a cartpole with the reference's angle/position reward components and compare
the empirical max gradients with the reference's analytic values (angle 2.93, position 1.97).
This is a cheap end-to-end check that the probe measures what DARB means. It is not a candidate
environment.

### Decision rule (my call)

A family "has something to balance" if `max k_c / min k_c ≥ 1.5` on its tasks. A null P4 result
(reweighting doesn't move learning) lowers a family's ranking but doesn't disqualify it. Desk
criteria break ties.

## Follow-ups (out of scope here, recorded so they aren't lost)

- Sparse/dense combination: balance sparse and dense groups independently, then prioritize
  between the groups and sum (user's suggestion).
- Modifying benchmark rewards to add components and produce more complex behaviors (user is open
  to this once the defaults are analyzed).

## Left to the builder

- Package and module names; internal API of the wrapper/probe.
- Choice of finalists, following the Phase A criteria (record the reasoning).
- Exact step budgets and seed counts, within "a few hours of compute total on this machine" (my call on the budget).
- Plotting and table formats; stats helpers.
