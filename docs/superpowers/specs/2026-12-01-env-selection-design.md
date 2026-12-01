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
3. **Implied-priority analysis** (user's framing): treat the environment's hand-tuned weights
   `k_gym` as if they were `k_p · k_c`, so `k_gym / k_c` reveals the designer's hidden priority
   `k_p`. Implied `k_p ≈ 1` for every component means the hand-tuning landed close to what DARB
   gives out of the gate (tuning time DARB could have saved). `k_p ≠ 1` exposes hidden
   prioritization: how much of the hand weighting was really compensating for controllability
   and how much was choosing one objective over another, which is the separation DARB provides.
   Exact formula and units: see Component-handling rules.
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
- Copying code from `dubins-rl` into this repo.

## Constraints

- uv-managed project; pytest; ruff; `ty`; Google-style docstrings; type hints (user defaults).
- Gymnasium API; candidate packages must be maintained, permissively licensed, installable via uv.
- RL library: **Stable-Baselines3** (user decision; active — 2.9.0, Jun 2026; adds PyTorch).
  Revisit if stage 2 needs training-loop changes SB3 can't express via callbacks/wrappers.
- The dissertation and the `dubins-waypoint` code are Distribution Statement A (public
  release); CoRL is public at https://github.com/act3-ace/CoRL. The AFRL headers in the old code
  are leftovers. **Reuse the existing DARB code** (`experiments/darb/utils/reward_balancing.py`
  and its tests), but **check it against the dissertation theory** (§3.4, Eqs. 13, 15/21d, worked
  example §3.4.2: `k_ψ = 291.57, k_d = 68.43`) and report any discrepancy to the user rather than
  silently fixing it. Still no CoRL dependency: the CoRL-coupled wrapper (`reward_balancer.py`)
  is a reference, not something to import.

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
- **P4 Reweighting sensitivity.** Short SB3 training (few seeds, small budget) under three
  weightings of the balanced components: (1) the environment's default `k_gym`; (2) all weights
  overwritten to 1 (the dissertation's "Naive"); (3) DARB with `k_p = 1`. Excluded sparse terms
  (e.g. `reward_survive`) keep their default weight in all three arms (my call). All arms are
  scored on a common yardstick: the environment's default-weighted return (and any task success
  metric). Purpose: does reweighting move learning at all, not a DARB-wins claim. SB3 reward
  normalization (`VecNormalize`) is applied identically in all arms so only weight *ratios*
  differ, not overall reward scale (my call).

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

- **Sparse terms are not mixed with dense terms** (user decision). Combining sparse and dense
  rewards is an open DARB research question (`docs/sparse_dense_darb.md` in the reference repo).
  Dense terms are balanced among themselves. Where an environment has **two or more sparse
  terms, balance them against each other** too, if their max gradients can be meaningfully
  defined. Where that isn't feasible (e.g. highway-env collision, which couples steering angle
  and speed), record why and stick to the dense terms. A lone sparse term (MuJoCo's
  `reward_survive`) is simply excluded. So Hopper, Walker2d and HalfCheetah are balanced over
  two dense components (forward, ctrl); Ant and Humanoid over three (forward, ctrl, contact).
  The report lists every sparse term per environment and how it was treated.
- **Action-dependent terms (control cost) are measured as-is** (user decision). They are fully
  controllable, so DARB giving them the least weight is the intended result. This matches
  classical control, where feedback gains are kept below 1 to avoid destabilizing the system.
- **Implied priority, with a unit correction** (my call). In the dissertation every reward
  function `f_i` was already on a unit scale (sigmoids on [0, 1]), so `k` multiplied
  comparably-scaled terms. Gym's weights multiply *raw* terms (forward velocity in m/s, control
  cost in squared action units), so `k_gym,i` folds in each term's scale as well. The comparable
  form is `k_p,implied,i ∝ k_gym,i · range(f_i) / k_c,i`. It is the user's `k_gym / k_c` once
  each term is expressed on DARB's normalized scale. It is normalized so its mean is 1, so
  "all ≈ 1" reads as "DARB-equivalent". The range of unbounded components (forward velocity)
  comes from the trained policy's rollouts; the report shows sensitivity to that choice and
  also reports the uncorrected `k_gym / k_c` for comparison.
- **P4's DARB weights use the trained-policy statistics** (my call).

### Probe validation on cartpole (my call)

Two checks (user request: verify the cartpole math):
1. **Analytic check.** Re-derive the reference's cartpole max gradients (angle 2.93, position
   1.97, and the `sigmoid_derivative` factor on position) from Gymnasium CartPole's dynamics and
   the reward definitions, and compare them with the dissertation and `cartpole_rewards()` in
   `reward_balancing.py`.
2. **Empirical check.** Run the P2 probe on cartpole with the same angle/position components
   and compare the measured max gradients with the analytic values.

Report agreement or discrepancies to the user before building on them. If the derivation can't
be reconstructed (e.g. the reward definitions or assumptions behind 2.93 can't be found), stop
and ask rather than guess. Cartpole is a validation case, not a candidate environment.

### Decision rule (my call)

No fixed `k_c`-spread threshold: the user judged 1.5× likely too large, and it's hard to set a
number before seeing samples. Instead:
- Report `max k_c / min k_c` per task with bootstrap confidence intervals across seeds.
- A task "has something to balance" if that interval excludes 1 (balancing is distinguishable
  from uniform) **and** P4 shows the weighting moves learning (the difference matters in
  practice).
- A null P4 result lowers a family's ranking but doesn't disqualify it. Desk criteria break ties.
- The report states the observed spreads so a threshold can be chosen with data in hand.

## Follow-ups (out of scope here, recorded so they aren't lost)

- Sparse/dense combination: balance sparse and dense groups independently, then prioritize
  between the groups and sum (user's suggestion).
- Experiment tracking (e.g. MLflow) for the multi-seed research runs; the provenance sidecars here
  are designed so results can be logged to a tracker later (user raised; future spec).
- Modifying benchmark rewards to add components and produce more complex behaviors (user is open
  to this once the defaults are analyzed).

## Left to the builder

- Package and module names; internal API of the wrapper/probe.
- Choice of finalists, following the Phase A criteria (record the reasoning).
- Exact step budgets and seed counts, within "a few hours of compute total on this machine" (my call on the budget).
- Plotting and table formats; stats helpers.
