# Env-selection study: report and recommendation

Stage 1 of the DARB port: which Gymnasium environment family should DARB research run on? Spec:
[`docs/superpowers/specs/2026-12-01-env-selection-design.md`](../../docs/superpowers/specs/2026-12-01-env-selection-design.md).
Every number below is copied from a committed results table under [`results/`](results/) (path given with each
table) or from the findings documents [`docs/theory_check.md`](../../docs/theory_check.md) and
[`docs/cartpole_check.md`](../../docs/cartpole_check.md). Values are rounded to 3–4 significant figures. Each table
has a `.meta.json` sidecar with the git commit, config hash and package versions that produced it. Probes,
training and evaluation ran at commit `8d8b571` with `arm_variant: exclude_sparse_event_steps` (the author's
ruling). `run.py weights` was rerun at `8d2a876` to add `range_sensitivity.csv`. It reproduced every earlier
table byte for byte.

## 1. Recommendation

1. **Gymnasium MuJoCo v5: recommended as the stage-2 family.** All four tasks meet the spec's test for "has
   something to balance". The `k_c`-spread CI excludes 1, and on the default-weighted yardstick the P4
   reweighting arms visibly move learning: on every task some pair of arms has per-seed ranges that do not
   overlap (§6). The clearest P4 effects on Hopper and Walker2d come from the equal arm (ctrl at 1000× its
   default); the DARB and default arms overlap there. The family also wins the desk criteria: separable `info` components, hand-tuned constructor
   weights, contact dynamics with no closed-form max gradient, the widest audience, and the lowest compute cost.
   - **Ant-v5** is the main stage-2 testbed. It has three dense terms. Its contact term's analytic bound is loose
     (78 vs. 26.16 observed), and that choice alone reorders `k_c` (§5). This is exactly the kind of quantity
     stage 2 must estimate from experience.
   - **Hopper-v5 and Walker2d-v5** have the largest spreads (8.318, 5.877) and the clearest P4 effects. Their
     balance is forward vs. an almost fully controllable ctrl term (trained ctrl `w` 0.989 and 0.864), which
     makes them the "obvious" cases.
   - **HalfCheetah-v5** has no sparse term, so it is the clean dense-only control. It is the only task where the
     DARB arm's per-seed range lies entirely above the default arm's.
2. **highway-env (`highway-fast-v0`): not recommended as a DARB balancing testbed.** Once the crash-step
   artifact is excluded, its two dense terms have almost equal controllability (spread 1.018). The three P4 arms
   are indistinguishable. Its CI "excludes 1" only in the formal sense (§4). It could serve later as a sparse-term
   and gating case (roadmap direction 5, dense + sparse), with a larger budget than this study's 20k steps.
3. Families screened but not probed (§2): MO-Gymnasium is kept as a fallback adapter source. DM Control,
   Gymnasium-Robotics and Meta-World are rejected.

Key evidence: trained-policy probes, `max` statistic, `exclude_sparse_event_steps`. Spread from
[`results/kc_spread.csv`](results/kc_spread.csv). P4 is mean ± across-seed std over 3 seeds, from
[`results/yardstick_summary.csv`](results/yardstick_summary.csv).

| Task | k_c spread, trained, max [95% CI] | CI excludes 1 | P4 default | P4 equal | P4 DARB |
|---|---|---|---|---|---|
| Hopper-v5 | 8.318 [8.168, 8.491] | True | 666.5 ± 34.7 | 343.7 ± 56.4 | 763.7 ± 107 |
| Walker2d-v5 | 5.877 [5.204, 6.482] | True | 529.5 ± 96 | 253.5 ± 5.08 | 551.7 ± 67.2 |
| HalfCheetah-v5 | 1.545 [1.445, 1.656] | True | 1284 ± 116 | 1776 ± 384 | 1929 ± 252 |
| Ant-v5 | 1.651 [1.547, 1.774] | True | 109.7 ± 33.5 | 5.698 ± 8.39 | 162.8 ± 44.2 |
| highway-fast-v0 | 1.018 [1.018, 1.018] | True | 4.654 ± 0.201 | 4.617 ± 0.472 | 4.66 ± 0.0559 |

"CI excludes 1" is shown next to the spread magnitude on purpose. On its own the flag says little (§4).

## 2. Desk screen (Phase A)

The full criteria table and reasoning are in [`desk_screen.md`](desk_screen.md). Summary:

| Family | Outcome | Main reason |
|---|---|---|
| Gymnasium MuJoCo v5 | Finalist (anchor) | Components in `info`, hand-tuned constructor weights, intractable contact dynamics, highest recognition, cheap |
| highway-env | Finalist (`highway-fast-v0` only) | Bounded [0, 1] unweighted terms (the dissertation's own regime), discrete actions, config weights. Built with `normalize_reward=False` so the config weights are the true multipliers. merge-v0 dropped: its sparse pair is binary and action-triggered, and its dense term depends on other agents |
| MO-Gymnasium | Fallback only | Native vector reward, but no default scalar weighting and not weight-faithful to v5, so it cannot serve the implied-priority analysis |
| DM Control (Shimmy) | Rejected | Scalar reward only, no component weights |
| Gymnasium-Robotics | Rejected | A single term, so nothing to balance |
| Meta-World | Rejected | Pins mujoco 3.3.0, and its staged reward is not an additive weighted sum |

## 3. Sparse terms and their treatment

Component weights per arm are in [`results/arm_weights.csv`](results/arm_weights.csv).

| Env | Term | Kind | Treatment |
|---|---|---|---|
| Hopper, Walker2d, Ant | `reward_survive` (0 or 1 per step) | Lone sparse term | Excluded from balancing. Kept at its default weight (1) in every arm |
| HalfCheetah | none | none | Nothing to exclude. The dense pair forward/ctrl is balanced |
| highway-fast-v0 | `collision` | Lone sparse term (and terminal) | Excluded. Kept at its default weight (−1) in every arm. A sparse pair would not qualify anyway, since collision couples steering and speed |
| highway-fast-v0 | `on_road` | Multiplicative gate | Not a summand, so it is kept out of the balance. Applied the same way in every arm (`reward = on_road · Σ w_i f_i`) |

Dense balanced sets: forward + ctrl (Hopper, Walker2d, HalfCheetah); forward + ctrl + contact (Ant); right_lane +
high_speed (highway). Control-cost terms are measured as-is.

**Gradient variant.** Whether a dense term's |Δf| on a step where a sparse term changes (a crash or a fall) counts
toward its max is a theory choice. Both variants are reported everywhere: `all_steps` and
`exclude_sparse_event_steps`. The DARB arm used `exclude_sparse_event_steps`, per the author's ruling. On MuJoCo
the two variants agree closely (§4 spread table). On highway they do not. Under `all_steps`, high_speed's
max |Δf| occurs on collision steps, where the crash clips the speed. That sets `w_high_speed` = 1 and the
spread to 2.0, an artifact of the crash rather than of the dynamics the policy controls. Excluding those steps
gives the dynamics-driven value. Trained, `max`, from [`results/weights.csv`](results/weights.csv):

| Variant | Component | w | k_c | DARB raw weight |
|---|---|---|---|---|
| all_steps | right_lane | 0.5 | 0.6667 | 0.3333 |
| all_steps | high_speed | 1 | 0.3333 | 0.1667 |
| exclude_sparse_event_steps | right_lane | 0.5 | 0.4956 | 0.2478 |
| exclude_sparse_event_steps | high_speed | 0.4913 | 0.5044 | 0.2522 |

## 4. Gradient statistics, weights and `k_c` spread (P2/P3)

Raw per-seed statistics are in [`results/gradient_stats.csv`](results/gradient_stats.csv): max, p99, p95 and
decayed max of the per-step |Δf|, the observed range, and the analytic bounds. |Δf| is per env step (Δt is one
step), not |Δf|/Δt in seconds; `w` is unaffected because Δt cancels in Eq. 15.
[`results/weights.csv`](results/weights.csv) has weights, gains and implied priorities for both policies, both
variants and all four statistics. Probes ran 6 seeds × 50k steps per policy on MuJoCo and 6 × 5k on highway.
The trained policies are the 3 default-arm P4 policies, probed twice each.

**`w`, `k_c` and DARB `k`.** `w` is averaged over seeds and then balanced. `k` uses the arm's `K = Σ k_gym·range`.
`max` statistic, `exclude_sparse_event_steps`, from [`results/weights.csv`](results/weights.csv):

| Task | Component | w (random) | k_c (random) | k (random) | w (trained) | k_c (trained) | k (trained) |
|---|---|---|---|---|---|---|---|
| Hopper-v5 | forward | 0.0909 | 0.909 | 3.71 | 0.119 | 0.893 | 4.22 |
| Hopper-v5 | ctrl | 0.903 | 0.0914 | 0.373 | 0.989 | 0.107 | 0.507 |
| Walker2d-v5 | forward | 0.219 | 0.759 | 3.14 | 0.147 | 0.855 | 5.99 |
| Walker2d-v5 | ctrl | 0.689 | 0.241 | 0.998 | 0.864 | 0.145 | 1.02 |
| HalfCheetah-v5 | forward | 0.449 | 0.612 | 3.94 | 0.569 | 0.607 | 3.89 |
| HalfCheetah-v5 | ctrl | 0.707 | 0.388 | 2.5 | 0.88 | 0.393 | 2.52 |
| Ant-v5 | forward | 0.368 | 0.362 | 3.92 | 0.373 | 0.375 | 4.69 |
| Ant-v5 | ctrl | 0.631 | 0.263 | 2.85 | 0.789 | 0.236 | 2.95 |
| Ant-v5 | contact | 0.331 | 0.376 | 4.07 | 0.331 | 0.389 | 4.87 |
| highway-fast-v0 | right_lane | 0.5 | 0.496 | 0.248 | 0.5 | 0.496 | 0.248 |
| highway-fast-v0 | high_speed | 0.491 | 0.504 | 0.252 | 0.491 | 0.504 | 0.252 |

Random vs. trained policy: the `k_c` ordering is the same under both policies on every task. The magnitudes
move: Walker2d's ctrl `k_c` falls from 0.241 (random) to 0.145 (trained), and Hopper's ctrl `w` rises from 0.903
to 0.989. On every MuJoCo task ctrl has the largest `w`, so it is the most controllable term and gets the
smallest `k_c`. The spec expects exactly this for control-cost terms.

**`k_c` / `k` per statistic.** Trained policy, `exclude_sparse_event_steps`, from
[`results/weights.csv`](results/weights.csv):

| Task | Component | max | p99 | p95 | decayed_max |
|---|---|---|---|---|---|
| Hopper-v5 | forward | 0.893 / 4.22 | 0.933 / 4.41 | 0.942 / 4.45 | 0.906 / 4.28 |
| Hopper-v5 | ctrl | 0.107 / 0.507 | 0.0667 / 0.315 | 0.0583 / 0.276 | 0.0943 / 0.446 |
| Walker2d-v5 | forward | 0.855 / 5.99 | 0.876 / 6.14 | 0.881 / 6.17 | 0.868 / 6.08 |
| Walker2d-v5 | ctrl | 0.145 / 1.02 | 0.124 / 0.87 | 0.119 / 0.836 | 0.132 / 0.922 |
| HalfCheetah-v5 | forward | 0.607 / 3.89 | 0.571 / 3.66 | 0.545 / 3.49 | 0.597 / 3.82 |
| HalfCheetah-v5 | ctrl | 0.393 / 2.52 | 0.429 / 2.75 | 0.455 / 2.91 | 0.403 / 2.58 |
| Ant-v5 | forward | 0.375 / 4.69 | 0.407 / 5.09 | 0.426 / 5.33 | 0.396 / 4.95 |
| Ant-v5 | ctrl | 0.236 / 2.95 | 0.194 / 2.43 | 0.196 / 2.45 | 0.218 / 2.72 |
| Ant-v5 | contact | 0.389 / 4.87 | 0.399 / 4.98 | 0.378 / 4.73 | 0.386 / 4.83 |
| highway-fast-v0 | right_lane | 0.496 / 0.248 | 0.486 / 0.243 | 0.466 / 0.233 | 0.479 / 0.24 |
| highway-fast-v0 | high_speed | 0.504 / 0.252 | 0.514 / 0.257 | 0.534 / 0.267 | 0.521 / 0.26 |

The choice of statistic moves `k_c` by up to about 0.06 (HalfCheetah ctrl 0.393 under `max` vs. 0.455 under
`p95`). The only change in ordering is Ant's forward vs. contact: contact is highest under `max` (0.389 vs.
0.375), and forward is highest under the other three statistics.

**`max k_c / min k_c` with 95% bootstrap CI**, all cells. Sources: [`results/kc_spread.csv`](results/kc_spread.csv)
and [`results/figures/kc_spread.png`](results/figures/kc_spread.png). The bootstrap resamples seeds for random
probes and trained policies for trained probes. A policy's two probes are resampled together, so the trained
rows have only 3 units.

| Task | Policy | Variant | max | p99 | p95 | decayed_max | Unit (n) |
|---|---|---|---|---|---|---|---|
| Hopper-v5 | random | all_steps | 9.84 [8.84, 11] | 12.4 [11.6, 13.3] | 13.2 [12.4, 14.1] | 11.2 [9.39, 12.9] | seed (6) |
| Hopper-v5 | random | exclude_sparse_event_steps | 9.94 [8.87, 11.1] | 12.5 [11.6, 13.3] | 13.3 [12.4, 14.2] | 11.2 [9.39, 12.9] | seed (6) |
| Hopper-v5 | trained | all_steps | 8.32 [8.17, 8.49] | 14 [13.3, 14.5] | 16.1 [15.3, 17.7] | 9.61 [8.42, 11] | policy (3) |
| Hopper-v5 | trained | exclude_sparse_event_steps | 8.32 [8.17, 8.49] | 14 [13.3, 14.5] | 16.1 [15.3, 17.7] | 9.61 [8.42, 11] | policy (3) |
| Walker2d-v5 | random | all_steps | 3.02 [2.91, 3.16] | 3.3 [3.19, 3.42] | 3.37 [3.26, 3.49] | 3.19 [2.91, 3.54] | seed (6) |
| Walker2d-v5 | random | exclude_sparse_event_steps | 3.15 [2.99, 3.3] | 3.33 [3.21, 3.45] | 3.39 [3.28, 3.51] | 3.38 [3.2, 3.64] | seed (6) |
| Walker2d-v5 | trained | all_steps | 5.88 [5.2, 6.48] | 7.06 [6.24, 7.91] | 7.38 [6.62, 8.13] | 6.6 [5.44, 7.65] | policy (3) |
| Walker2d-v5 | trained | exclude_sparse_event_steps | 5.88 [5.2, 6.48] | 7.05 [6.23, 7.91] | 7.38 [6.61, 8.12] | 6.6 [5.44, 7.65] | policy (3) |
| HalfCheetah-v5 | random | all_steps | 1.57 [1.48, 1.68] | 1.62 [1.58, 1.66] | 1.63 [1.59, 1.68] | 1.57 [1.5, 1.64] | seed (6) |
| HalfCheetah-v5 | random | exclude_sparse_event_steps | 1.57 [1.48, 1.68] | 1.62 [1.58, 1.66] | 1.63 [1.59, 1.68] | 1.57 [1.5, 1.64] | seed (6) |
| HalfCheetah-v5 | trained | all_steps | 1.54 [1.44, 1.66] | 1.33 [1.3, 1.4] | 1.2 [1.14, 1.28] | 1.48 [1.44, 1.56] | policy (3) |
| HalfCheetah-v5 | trained | exclude_sparse_event_steps | 1.54 [1.44, 1.66] | 1.33 [1.3, 1.4] | 1.2 [1.14, 1.28] | 1.48 [1.44, 1.56] | policy (3) |
| Ant-v5 | random | all_steps | 1.43 [1.38, 1.49] | 1.76 [1.73, 1.79] | 1.86 [1.84, 1.88] | 1.55 [1.5, 1.63] | seed (6) |
| Ant-v5 | random | exclude_sparse_event_steps | 1.43 [1.38, 1.49] | 1.76 [1.73, 1.79] | 1.86 [1.83, 1.88] | 1.55 [1.5, 1.63] | seed (6) |
| Ant-v5 | trained | all_steps | 1.67 [1.55, 1.77] | 2.09 [2.04, 2.18] | 2.18 [2.12, 2.23] | 1.82 [1.6, 2.07] | policy (3) |
| Ant-v5 | trained | exclude_sparse_event_steps | 1.65 [1.55, 1.77] | 2.09 [2.04, 2.18] | 2.17 [2.12, 2.22] | 1.82 [1.6, 2.07] | policy (3) |
| highway-fast-v0 | random | all_steps | 2 [2, 2] | 2 [2, 2] | 1 [1, 1] | 1.9 [1.86, 1.95] | seed (6) |
| highway-fast-v0 | random | exclude_sparse_event_steps | 1.02 [1.02, 1.02] | 1.02 [1.02, 1.02] | 1.15 [1.15, 1.15] | 1.05 [1.03, 1.08] | seed (6) |
| highway-fast-v0 | trained | all_steps | 2 [2, 2] | 2 [2, 2] | 1.17 [1.02, 1.53] | 1.98 [1.96, 2] | policy (3) |
| highway-fast-v0 | trained | exclude_sparse_event_steps | 1.02 [1.02, 1.02] | 1.06 [1.02, 1.15] | 1.15 [1.15, 1.15] | 1.09 [1.03, 1.14] | policy (3) |

Reading the CI flag:

- **highway CIs under the `max` statistic are (near) zero-width.** right_lane's max |Δf| is 0.5 and high_speed's
  is 0.4913 on every seed ([`results/gradient_stats.csv`](results/gradient_stats.csv)), so resampling has nothing
  to vary. Under `all_steps` the trained `max` CI is exactly [2, 2]. Other statistics are not degenerate: trained
  `all_steps` p95 is 1.17 [1.02, 1.53], and trained excluded p99 and decayed_max are 1.06 [1.02, 1.15] and
  1.09 [1.03, 1.14].
- **With 3 trained policies the CIs are tight and coarse.** `ci_excludes_1` is True for every row of
  `kc_spread.csv`. That includes highway's 1.018 (trained, `max`, excluded). The flag alone does not separate "something to balance" from "uniform". The spread
  magnitude and P4 do. The same holds for random-policy rows, where the unit is the seed (n = 6): highway's
  1.000956 [1.00007, 1.0027] (random, `p95`, `all_steps`) also excludes 1.
- **Convergence.** [`results/figures/convergence.png`](results/figures/convergence.png) plots the running max |Δf|
  as a fraction of its final value. highway's maxima are reached almost immediately. On MuJoCo most maxima
  settle early, but several forward and contact maxima (for example Hopper random forward, and Ant forward and
  contact) still step up late in the 50k-step probe. The trained ctrl curves on Walker2d, HalfCheetah and Ant
  also step up late (roughly 0.97 to 1.0 of the final value, read from the figure). The figure shows probe seed 0
  only. So the `max` statistic is not fully converged there. That
  bears on stage 2's choice of statistic.

## 5. Implied priority and its sensitivity to the range source

The user's framing: treat `k_gym` as if it were `k_p · k_c`, so that `k_gym / k_c` is the designer's hidden
priority. The corrected form is `k_gym·range/k_c`, which puts each term on DARB's normalized scale. The
uncorrected form is `k_gym/k_c`. Both are normalized to mean 1. "All ≈ 1" would mean the hand tuning landed where
DARB lands out of the gate. Values ≠ 1 expose hidden prioritization. From
[`results/weights.csv`](results/weights.csv), `max`, `exclude_sparse_event_steps`. The random-policy columns
show how sensitive the result is to which policy did the probing. The policy changes the gradient statistic, and
so `w` and `k_c` of every term, as well as the range of the unbounded forward term:

| Task | Component | k_gym | corrected (trained) | uncorrected (trained) | corrected (random) | uncorrected (random) |
|---|---|---|---|---|---|---|
| Hopper-v5 | forward | 1 | 1.99 | 1.98 | 1.99 | 1.98 |
| Hopper-v5 | ctrl | 0.001 | 0.0105 | 0.0165 | 0.0145 | 0.0197 |
| Walker2d-v5 | forward | 1 | 1.99 | 1.99 | 1.99 | 1.99 |
| Walker2d-v5 | ctrl | 0.001 | 0.01 | 0.0117 | 0.0091 | 0.00627 |
| HalfCheetah-v5 | forward | 1 | 1.72 | 1.73 | 1.72 | 1.73 |
| HalfCheetah-v5 | ctrl | 0.1 | 0.275 | 0.268 | 0.278 | 0.272 |
| Ant-v5 | forward | 1 | 1.71 | 1.67 | 1.65 | 1.78 |
| Ant-v5 | ctrl | 0.5 | 1.28 | 1.33 | 1.34 | 1.22 |
| Ant-v5 | contact | 0.0005 | 0.00759 | 0.000805 | 0.00913 | 0.000855 |
| highway-fast-v0 | right_lane | 0.1 | 0.406 | 0.406 | 0.406 | 0.406 |
| highway-fast-v0 | high_speed | 0.4 | 1.59 | 1.59 | 1.59 | 1.59 |

- **No task's hand weights are DARB-equivalent.** On Hopper and Walker2d the implied ctrl priority is about 0.01
  against 1.99 for forward. DARB already gives ctrl the least weight because ctrl is the most controllable term.
  The hand weights push it far lower still, which is a deliberate preference for forward progress over smooth
  control, not a controllability correction. HalfCheetah is milder (ctrl 0.275, forward 1.72).
- **Ant's forward and ctrl are the closest to DARB-equivalent** (1.71 and 1.28). Contact is deprioritized to
  0.00759 (corrected). Its default weight 0.0005 is hidden prioritization, not a controllability correction.
- **highway**: `k_c` is nearly uniform, so the implied priority mirrors `k_gym` (0.1 and 0.4): 0.406 and 1.59.
  All ranges are 1, so corrected equals uncorrected.
- Sensitivity to the probing policy is small for the forward terms (Ant forward, corrected: 1.71 trained vs.
  1.65 random) but not for ctrl: Walker2d ctrl uncorrected is 0.0117 trained vs. 0.00627 random, and Hopper ctrl
  corrected is 0.0105 trained vs. 0.0145 random. Sensitivity to the statistic, corrected, trained policy, from
  [`results/weights.csv`](results/weights.csv):

| Task | Component | max | p99 | p95 | decayed_max |
|---|---|---|---|---|---|
| Hopper-v5 | forward | 1.99 | 1.98 | 1.98 | 1.99 |
| Hopper-v5 | ctrl | 0.0105 | 0.0176 | 0.0203 | 0.0121 |
| Walker2d-v5 | forward | 1.99 | 1.99 | 1.99 | 1.99 |
| Walker2d-v5 | ctrl | 0.01 | 0.012 | 0.0126 | 0.0113 |
| HalfCheetah-v5 | forward | 1.72 | 1.76 | 1.78 | 1.73 |
| HalfCheetah-v5 | ctrl | 0.275 | 0.242 | 0.22 | 0.265 |
| Ant-v5 | forward | 1.71 | 1.5 | 1.48 | 1.61 |
| Ant-v5 | ctrl | 1.28 | 1.49 | 1.52 | 1.38 |
| Ant-v5 | contact | 0.00759 | 0.00708 | 0.00766 | 0.0076 |
| highway-fast-v0 | right_lane | 0.406 | 0.418 | 0.446 | 0.427 |
| highway-fast-v0 | high_speed | 1.59 | 1.58 | 1.55 | 1.57 |

**Range source: analytic bound vs. observed range.** New in this task:
[`results/range_sensitivity.csv`](results/range_sensitivity.csv). `weights.csv` uses the analytic bound as the
Eq. 15 range for every bounded component (MuJoCo ctrl, Ant contact, highway right_lane and high_speed). This table
recomputes everything with the observed range instead. Unbounded forward terms use the observed range on both
sides, but their `k_c` and gains can still shift through the other terms. Trained, `max`,
`exclude_sparse_event_steps`; the full grid is in the CSV:

| Task | Component | Source in weights.csv | range (bound) | range (obs) | w (bound) | w (obs) | k_c (bound) | k_c (obs) | raw wt (bound) | raw wt (obs) | impl. corr (bound) | impl. corr (obs) | impl. uncorr (bound) | impl. uncorr (obs) | spread (bound) | spread (obs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hopper-v5 | forward | observed | 4.725 | 4.725 | 0.119 | 0.119 | 0.893 | 0.893 | 0.893 | 0.893 | 1.99 | 1.99 | 1.98 | 1.98 | 8.32 | 8.32 |
| Hopper-v5 | ctrl | analytic | 3 | 2.998 | 0.989 | 0.99 | 0.107 | 0.107 | 0.169 | 0.169 | 0.0105 | 0.0105 | 0.0165 | 0.0165 | 8.32 | 8.32 |
| Walker2d-v5 | forward | observed | 7 | 7 | 0.147 | 0.147 | 0.855 | 0.857 | 0.855 | 0.857 | 1.99 | 1.99 | 1.99 | 1.99 | 5.88 | 5.97 |
| Walker2d-v5 | ctrl | analytic | 6 | 5.903 | 0.864 | 0.879 | 0.145 | 0.143 | 0.17 | 0.17 | 0.01 | 0.01 | 0.0117 | 0.0119 | 5.88 | 5.97 |
| HalfCheetah-v5 | forward | observed | 5.805 | 5.805 | 0.569 | 0.569 | 0.607 | 0.61 | 0.67 | 0.672 | 1.72 | 1.72 | 1.73 | 1.73 | 1.54 | 1.57 |
| HalfCheetah-v5 | ctrl | analytic | 6 | 5.922 | 0.88 | 0.891 | 0.393 | 0.39 | 0.419 | 0.421 | 0.275 | 0.275 | 0.268 | 0.271 | 1.54 | 1.57 |
| Ant-v5 | forward | observed | 8.467 | 8.467 | 0.373 | 0.373 | 0.375 | 0.415 | 0.554 | 0.601 | 1.71 | 1.87 | 1.67 | 1.8 | 1.65 | 1.51 |
| Ant-v5 | ctrl | analytic | 8 | 7.568 | 0.789 | 0.834 | 0.236 | 0.31 | 0.369 | 0.502 | 1.28 | 1.12 | 1.33 | 1.2 | 1.65 | 1.51 |
| Ant-v5 | contact | analytic | 78 | 26.16 | 0.331 | 0.988 | 0.389 | 0.275 | 0.0624 | 0.129 | 0.00759 | 0.00437 | 0.000805 | 0.00136 | 1.65 | 1.51 |
| highway-fast-v0 | right_lane | analytic | 1 | 1 | 0.5 | 0.5 | 0.496 | 0.496 | 0.248 | 0.248 | 0.406 | 0.406 | 0.406 | 0.406 | 1.02 | 1.02 |
| highway-fast-v0 | high_speed | analytic | 1 | 1 | 0.491 | 0.491 | 0.504 | 0.504 | 0.252 | 0.252 | 1.59 | 1.59 | 1.59 | 1.59 | 1.02 | 1.02 |

- **MuJoCo ctrl bounds are tight** (for example Hopper: 3 vs. 2.998 observed), so the gains barely move.
- **Ant's contact bound is loose**: 78 vs. 26.16 observed. The bound is the sum of squared clipped external
  forces over all non-world bodies. With the observed range:
  - contact `w` goes from 0.331 to 0.988, so the term can change by nearly its whole observed range in one step
    (under the random policy, exactly 1: `w_observed` = 1);
  - contact `k_c` drops from 0.389 (the largest) to 0.275 (the smallest);
  - the DARB raw contact weight goes from 0.0624 to 0.129;
  - the trained spread falls from 1.65 to 1.51 (under the random policy it rises from 1.43 to 1.53).

  Whether DARB's "range" should be the function's analytic range or its reachable range is an open theory
  question for stage 2.
- **highway**: the bounds equal the observed ranges (1), so nothing changes.

## 6. P4: does reweighting move learning?

Three arms:

- **default**: the env's `k_gym`;
- **equal**: every dense weight set to 1 (the dissertation's "Naive");
- **DARB**: `k_p = 1`, trained-policy `max` statistic, `exclude_sparse_event_steps`.

Excluded sparse terms keep their default weight, and `VecNormalize` is applied the same way in every arm.
Weights per arm, from [`results/arm_weights.csv`](results/arm_weights.csv):

| Task | Component | Kind | default | equal | DARB |
|---|---|---|---|---|---|
| Hopper-v5 | forward | dense | 1 | 1 | 0.8933 |
| Hopper-v5 | ctrl | dense | 0.001 | 1 | 0.1691 |
| Hopper-v5 | survive | sparse | 1 | 1 | 1 |
| Walker2d-v5 | forward | dense | 1 | 1 | 0.8553 |
| Walker2d-v5 | ctrl | dense | 0.001 | 1 | 0.1698 |
| Walker2d-v5 | survive | sparse | 1 | 1 | 1 |
| HalfCheetah-v5 | forward | dense | 1 | 1 | 0.6698 |
| HalfCheetah-v5 | ctrl | dense | 0.1 | 1 | 0.4195 |
| Ant-v5 | forward | dense | 1 | 1 | 0.554 |
| Ant-v5 | ctrl | dense | 0.5 | 1 | 0.3685 |
| Ant-v5 | contact | dense | 0.0005 | 1 | 0.06239 |
| Ant-v5 | survive | sparse | 1 | 1 | 1 |
| highway-fast-v0 | collision | sparse | -1 | -1 | -1 |
| highway-fast-v0 | right_lane | dense | 0.1 | 1 | 0.2478 |
| highway-fast-v0 | high_speed | dense | 0.4 | 1 | 0.2522 |

Yardstick: the environment's default-weighted return, measured on an un-reweighted env. The default arm is
therefore trained on the yardstick itself. On MuJoCo the yardstick includes `reward_survive`. On highway it is
the **un-normalized default-weighted return** (`normalize_reward=False`, so no lmap survival offset), gated by
`on_road`. Budgets from `config.yaml`: MuJoCo 409,600 PPO steps per run; highway 20,000 (the budget of
highway-env's SB3 example). Each arm has n = 3 training seeds. Sources:
[`results/yardstick_summary.csv`](results/yardstick_summary.csv) and
[`results/yardstick.csv`](results/yardstick.csv) (per-seed means over the evaluation episodes). Plot:
[`results/figures/yardstick.png`](results/figures/yardstick.png).

| Task | Arm | Mean ± std across 3 seeds | Per-seed means (seed 0, 1, 2) | Eval episodes/seed |
|---|---|---|---|---|
| Hopper-v5 | default | 666.5 ± 34.7 | 624.5, 665.7, 709.4 | 10 |
| Hopper-v5 | equal | 343.7 ± 56.4 | 298.4, 423.2, 309.4 | 10 |
| Hopper-v5 | darb | 763.7 ± 107 | 635.2, 897.2, 758.6 | 10 |
| Walker2d-v5 | default | 529.5 ± 96 | 490, 436.8, 661.8 | 10 |
| Walker2d-v5 | equal | 253.5 ± 5.08 | 260.4, 251.7, 248.4 | 10 |
| Walker2d-v5 | darb | 551.7 ± 67.2 | 518.7, 490.9, 645.4 | 10 |
| HalfCheetah-v5 | default | 1284 ± 116 | 1121, 1352, 1378 | 10 |
| HalfCheetah-v5 | equal | 1776 ± 384 | 1916, 1251, 2161 | 10 |
| HalfCheetah-v5 | darb | 1929 ± 252 | 1885, 1644, 2256 | 10 |
| Ant-v5 | default | 109.7 ± 33.5 | 104.7, 71.35, 152.9 | 10 |
| Ant-v5 | equal | 5.698 ± 8.39 | -0.7664, 0.3154, 17.55 | 10 |
| Ant-v5 | darb | 162.8 ± 44.2 | 191.4, 196.6, 100.4 | 10 |
| highway-fast-v0 | default | 4.654 ± 0.201 | 4.598, 4.922, 4.44 | 50 |
| highway-fast-v0 | equal | 4.617 ± 0.472 | 4.511, 4.099, 5.241 | 50 |
| highway-fast-v0 | darb | 4.66 ± 0.0559 | 4.671, 4.723, 4.587 | 50 |

This is sensitivity evidence, not a claim that DARB wins. With n = 3 the report states only means ± std and
whether the per-seed ranges overlap. No significance is claimed.

- **Hopper, Walker2d, Ant:** the equal arm's per-seed range lies entirely below both the default and the DARB
  ranges. The equal arm sets ctrl (and, on Ant, contact) to weight 1. Their default weights are 0.001 (Hopper,
  Walker2d ctrl) and 0.0005 (Ant contact). DARB vs. default: the ranges overlap on all three tasks, and DARB's
  mean is higher on each.
- **HalfCheetah:** the DARB range (1644–2256) lies entirely above the default range (1121–1378). The equal arm
  overlaps the default (seed 1: 1251).
- **highway:** all three ranges overlap, and the means span only 4.617–4.66. This is a null result. Power is
  limited by the 20k-step budget, the 3 seeds, and noisy episodes (per-episode std 2.08–2.98 in
  `yardstick.csv`), so only a large difference between arms could have shown up.

On every MuJoCo task the weighting moves learning, which is the P4 half of the decision rule. On highway it does
not.

## 7. Observed `k_c` spreads, for choosing a threshold

The spec sets no fixed threshold. The observed spreads (trained, `max`, `exclude_sparse_event_steps`, §1 table)
fall into three groups:

- Hopper 8.318 and Walker2d 5.877: a forward-vs-ctrl gap.
- Ant 1.651 and HalfCheetah 1.545: moderate spreads, and P4 still moves learning.
- highway 1.018: P4 is null.

Under `max`, the smallest MuJoCo spread in any cell is 1.43 (Ant, random policy), and highway's excluded-variant
spreads are about 1.018. Under the quantile statistics the gap narrows: highway (excluded variant) reaches 1.15
(`p95`), and HalfCheetah trained `p95` is 1.20. Across every cell, MuJoCo spreads lie between 1.20 and 16.1.
highway's lie between 1.000956 and 2.0, and the upper end comes only from the crash artifact. A threshold
therefore depends on the statistic chosen. Picking one is left to the author (open item 2). The full grid is in
[`results/kc_spread.csv`](results/kc_spread.csv).

## 8. Theory findings

Summarized here; details are in the linked documents.

- [`docs/theory_check.md`](../../docs/theory_check.md):
  - The port's DARB math matches Eqs. 13–14.
  - The §3.4.2 worked example reproduces only with state-range normalization, p = 4 and the 2022 buggy
    `sigmoid_derivative`.
  - The shipped wrapper and configs do not produce the printed Chapter III gain tables.
  - The author's responses (2026-12-02) are recorded there: #1 acknowledged; #6 reclassified as "units of Eq. 19
    unstated / inconsistent with the 50 ft in the following paragraph"; #10 annotated with the Position-subtask
    explanation (k = (1.979, 0.021) from the unrecognized-type ∂f/∂s fallback); #12 "by design, unused".
- [`docs/cartpole_check.md`](../../docs/cartpole_check.md): 0.186/0.814 reproduces from the reference script but
  carries two errors, and 2.93 and 1.97 are not maxima of the actual dynamics. The author says this cartpole
  implementation was not used in the dissertation, so it is a side case.
- This repo's convention (Eq. 15 with the reward range, empirical max |Δf| per step, `K = Σ k_gym·range`) is set
  out in `theory_check.md` under "Convention used in this repo".

## 9. Open items for the author

1. **Chapter IV training logs.** Which gains did the Position-subtask runs actually train with
   (`theory_check.md` #10)? This bears on the unexplained Naive-vs-DARB differences there.
2. **A `k_c`-spread threshold**, chosen from the observed spreads in §7, together with the statistic it applies
   to.
3. **The range definition for stage 2:** analytic bound or reachable/observed range (Ant contact, §5). This joins
   the stage-2 design questions already in CLAUDE.md: the statistic, the update cadence, and where the tracked
   maxima live.
