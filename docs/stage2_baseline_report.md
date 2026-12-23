# Stage-2 baseline: default weights vs analytic DARB on MuJoCo v5

Spec: `docs/superpowers/specs/2026-12-07-stage2-baseline-design.md` (ADR-008). Settings: ADR-019 and
`docs/hyperparameters.md`. Results: `studies/stage2_baseline/results/` (commit 8388b8e). Written 2026-12-17.

The results below use the pre-registered definitions as written, without reinterpretation. All intervals are 95%
paired percentile bootstraps (10,000 resamples) on the IQM. p-values are Wilcoxon signed-rank on the seed pairs.
They are reported per metric and per task, with no correction for multiple comparisons; none was pre-registered.

## Summary

- The default arm reproduces RL Zoo's published PPO scores on every task, so the pipeline is sound (ADR-019).
- Across the four tasks, analytic DARB and the default weights are indistinguishable on the headline measure. The
  normalized AUC difference (analytic − default) is −0.002, with a 95% interval of −0.070 to +0.061. On final
  return it is +0.050, with an interval of −0.064 to +0.159.
- Per task, the picture is mixed:
  - **Ant:** analytic DARB learns clearly more slowly. It takes about 580k more steps to reach the score threshold
    (p = 0.002) and about 560k more to converge (p = 0.002). It ends at the same final return.
  - **Hopper:** analytic DARB reaches the threshold about 82k steps sooner (p = 0.02).
  - **Walker2d:** analytic DARB ends higher, at a final IQM of 4,067 against 3,410. The interval excludes 0, but
    the Wilcoxon test is not reported for final return.
  - **HalfCheetah:** analytic DARB reaches the threshold about 168k steps later (p = 0.04). Its final return is
    the same as default's.
- The passive tracker shows that consecutive-step changes, which are what an online DARB can observe, overstate
  the controllability gain error by 2 to 3 times relative to action-driven changes. This is the gap spec 4
  inherits. **Added 2026-12-22:** in terms of the weights actually applied, the picture reverses. Consecutive
  changes with observed ranges give component weight ratios within about 25% of the analytic ones, and
  action-driven changes do not (see [the weight view](#weight-view-added-2026-12-22)).

## Setup

- **Tasks:** Hopper-v5, Walker2d-v5, HalfCheetah-v5 and Ant-v5. Ant drops the contact forces (`cfrc_ext`) from
  its observation, leaving 27 dimensions (ADR-019).
- **Arms:**
  - Default: Gymnasium's own reward weights.
  - Analytic DARB: dense weights set from the spec-1 analytic bounds (`analytic_raw_weight`), with K matched to
    the default scale (ADR-014).
- **Training:** PPO from SB3 2.9.2, with RL Zoo `ppo.yml` settings at commit eec15dc22e and one environment per
  run.
- **Tracker:** runs in shadow mode in both arms. It is passive, which a test pins.
- **Seeds:**
  - 15 paired seeds (0–14) for every task.
  - 20 for Walker2d and Ant, which got the fourth block (below).
  - The pilot's seeds (100–102) are not reported here.

## Pilot: budgets, overhead and seed blocks

- **Budgets.** The rule takes the slower arm's convergence point (IQM), divides by 0.8, and rounds up to a whole
  40,960-step evaluation interval. The pilot ran 2,990,080 steps, both arms, 3 seeds
  (`studies/stage2_pilot/results/budgets.csv`). No budget was capped.

  | Task | Budget (steps) | Set by |
  |---|---|---|
  | Hopper | 1,310,720 | Analytic arm (1.02M) |
  | Walker2d | 1,433,600 | Analytic arm (1.15M) |
  | HalfCheetah | 1,597,440 | Default arm (1.26M) |
  | Ant | 2,908,160 | Analytic arm (2.31M) |

- **Callback overhead** (`studies/stage2_pilot/results/timing.csv`). Measured at 983,040 steps and projected to
  the pilot length, every task is under the 0.5 limit, so the tracker summaries stayed as they were:

  | Task | Measured | Projected |
  |---|---|---|
  | Hopper | 0.38 | 0.39 |
  | Walker2d | 0.29 | 0.31 |
  | HalfCheetah | 0.39 | 0.40 |
  | Ant | 0.38 | 0.38 |

  Projected peak memory is 1.0–1.5 GB per job.
- **Fourth seed block.** The rule adds a block when the 95% interval on the normalized AUC difference is wider
  than 0.25. After 15 seeds the widths were:

  | Task | Interval width | Fourth block (seeds 15–19)? |
  |---|---|---|
  | Hopper | 0.217 | No |
  | Walker2d | 0.276 | Yes |
  | HalfCheetah | 0.095 | No |
  | Ant | 1.192 | Yes |

  The 15-seed record is commit 1958900. After the fourth block, Walker2d's width is 0.221 and Ant's is 1.040. The
  spec provides one extra block, so Ant stays wide and is reported as it is.
  - Ant's scale is narrow: its untrained policy already scores 995 against the trained default's 1,856. That
    stretches every difference on the normalized scale.
- **Compute.** The 140 finished runs used 367 job-hours on a 4-core laptop, within the author's schedule. Interruptions
  (two overnight shutdowns, a WSL termination and a planned restart) cost only the runs in progress at the time.

## Results per task

The threshold is the default step-0 IQM plus 0.9 × (default final IQM − step-0 IQM). Steps to convergence is
measured against each seed's own best, so read it beside final return.

| Task (seeds) | AUC: analytic / default, difference [95% CI], p | Final return: analytic / default, difference [95% CI] |
|---|---|---|
| Hopper (15) | 2,606 / 2,409, +197 [−108, +527], p = 0.21 | 3,025 / 3,029, −4 [−699, +713] |
| Walker2d (20) | 2,806 / 2,558, +247 [−139, +600], p = 0.33 | 4,067 / 3,410, +657 [+16, +1,322] |
| HalfCheetah (15) | 4,819 / 4,978, −159 [−470, +111], p = 0.08 | 5,785 / 5,848, −63 [−416, +276] |
| Ant (20) | 1,334 / 1,764, −430 [−859, +37], p = 0.19 | 1,839 / 1,856, −17 [−650, +712] |

| Task | Steps to threshold: analytic − default [95% CI], p (seeds reaching it, analytic / default) | Steps to convergence: analytic − default [95% CI], p |
|---|---|---|
| Hopper | −81,920 [−232,107, −9,102], p = 0.02 (15 / 14) | +9,102 [−182,044, +232,107], p = 0.86 |
| Walker2d | −61,440 [−323,584, +143,360], p = 0.32 (20 / 18) | −69,632 [−237,568, +155,648], p = 0.96 |
| HalfCheetah | +168,391 [−45,511, +459,662], p = 0.04 (14 / 15) | −22,756 [−163,840, +109,227], p = 0.59 |
| Ant | +581,632 [+303,104, +995,328], p = 0.002 (18 / 19) | +557,056 [+241,664, +847,872], p = 0.002 |

- **Default-arm final IQM against RL Zoo's published scores (1M steps, one agent):**

  | Task | Default arm | RL Zoo |
  |---|---|---|
  | Hopper | 3,029 | 2,410 |
  | Walker2d | 3,410 | 3,479 |
  | HalfCheetah | 5,848 | 5,819 |
  | Ant | 1,856 | 1,327 |

- On HalfCheetah, the steps-to-threshold interval includes 0 while the Wilcoxon test gives p = 0.04. The two
  measure different things (the IQM difference against the median of paired differences), and both are reported
  as computed.
- Learning curves are in `studies/stage2_baseline/results/<task>/learning_curves.png`.
  - Ant shows the gap clearly. The analytic arm sits near 0 until about 400k steps, then trails the default arm by
    roughly 500k steps until about 1.7M, after which the two curves overlap.
  - On Walker2d the analytic arm runs above the default arm from about 500k steps on.

## Cross-task aggregate

Each task is normalized so that the default step-0 IQM is 0 and the default final IQM is 1. The aggregate uses a
stratified bootstrap, and all 4 tasks are included (`aggregate.csv`).

| Measure | Default IQM [95% CI] | Analytic IQM [95% CI] | Difference [95% CI] |
|---|---|---|---|
| AUC | 0.803 [0.760, 0.841] | 0.801 [0.739, 0.855] | −0.002 [−0.070, +0.061] |
| Final return | 1.014 [0.917, 1.084] | 1.064 [0.975, 1.128] | +0.050 [−0.064, +0.159] |

## Costs of the analytic arm's K (ADR-014)

K is matched to the default scale, so the analytic arm differs from the default arm only in how the dense terms
are balanced against each other. On the spec-1 numerical extremes, that rebalancing has two costs:

- **A more negative worst dense step**, analytic against default:
  - Hopper: −2.9 against −2.3
  - Walker2d: −4.8 against −3.0
  - HalfCheetah: −8.0 against −3.6
  - Ant: −10.8 against −7.4
- **A halved forward incentive on Ant.** Ant's best dense step drops from +3.5 to +1.8, because the forward
  weight falls from 1.0 to 0.52.

Ant's slower learning is consistent with the halved forward incentive against an unchanged survival bonus.
Early in training the analytic arm stays near 0 return for longer (see its learning curve). This report does not
test that mechanism; a survive-protecting K is the ablation ADR-014 leaves open.

## Tracker in shadow mode

The tracker figures use the default arm, with sparse-event steps excluded (the stage-1 ruling). They are
`kc_error.png` and `df_vs_bound.png` per task.

- **Analytic range, both kinds of change.** Gains from tracked maxima differ from the analytic controllability
  gain $k_c$ by at most about 0.02 on Hopper, Walker2d and HalfCheetah. On Ant, which has three components, the
  difference is up to about 0.1. The ranges dominate $k_c$ there, which is why the gains agree so closely.
- **Observed range.** Normalizing by the range actually seen moves the gains away from the analytic ones:

  | Task | Action-driven change | Consecutive change |
  |---|---|---|
  | Hopper | About ±0.02 | About ±0.07 |
  | Walker2d | About ±0.05 | About ±0.14 |
  | HalfCheetah | About ±0.07 | About ±0.24 |
  | Ant | Up to about 0.15 (the contact and control terms) | Up to about 0.2 |

  In each case the tracked gains shift weight from forward progress toward control cost.
- **The spec-4 gap.** Consecutive change, the signal a black-box online DARB sees, overstates the $k_c$ error by
  2 to 3 times relative to action-driven change, the quantity the spec-1 bound measures (ADR-013, ADR-018). Most
  statistics have settled by about 400k steps.
- **Tightness of the bounds (HalfCheetah).** Tracked maxima reach about 0.2 to 0.55 of the analytic bound for
  forward progress, and up to 0.96 for control cost. The forward bound is loose and the control bound nearly
  tight, consistent with the spec-1 tightness check.

### Weight view (added 2026-12-22)

This note qualifies the spec-4 gap above. The $k_c$ finding stands, and no pre-registered result changes. But
$k_c$ is not what the agent is trained on. The weight applied to raw component $i$ is $K k_{c,i} / r_i$, with
$r_i$ the component's range, so an online rule that observes its own ranges changes both factors.

With two dense components the ranges cancel. Since $k_{c,1} = w_2 / (w_1 + w_2)$ and $w_i = \max|\dot f_i| / r_i$
(per step), the ratio of applied weights is

$$\frac{k_{c,2} / r_2}{k_{c,1} / r_1} = \frac{w_1 / r_2}{w_2 / r_1} = \frac{\max|\dot f_1|}{\max|\dot f_2|}.$$

A gain error that comes only from the observed range therefore does not reach the weight ratio on Hopper, Walker2d
and HalfCheetah. It still scales both weights together through $K$. On Ant, with three components, the ranges do
not cancel exactly.

The table replays the rule on the default arm's logs: running maximum, observed ranges, one update per rollout,
median over all 15 or 20 seeds. Each entry is a final weight divided by the forward weight; the percentage is
relative to the analytic ratio.

| Task | Component | Analytic | Consecutive change | Action-driven change |
|---|---|---|---|---|
| Hopper | Control cost | 0.192 | 0.215 (+12%) | 0.063 (−67%) |
| Walker2d | Control cost | 0.303 | 0.298 (−2%) | 0.109 (−64%) |
| HalfCheetah | Control cost | 0.862 | 0.681 (−21%) | 0.218 (−75%) |
| Ant | Control cost | 1.140 | 0.943 (−17%) | 0.733 (−36%) |
| Ant | Contact cost | 0.298 | 0.231 (−22%) | 0.216 (−27%) |

- Consecutive change, the signal available without a model, lands closer to the analytic weights on every row.
- These logs come from policies trained with the default weights. An online arm changes its own data, so the replay
  suggests where its weights will go; it does not show how well it learns. Spec 4 tests that.
- Source: `studies/stage2_online/results/weight_replay.csv`, whose sidecar defines each column. It also covers the
  99th percentile, the decayed maximum, averaging and freezing.

## Notes and limits

- This is one environment version, one algorithm and one hyperparameter source. The analytic arm's weights are
  fixed from the dynamics and never tuned on rollouts.
- Per-task tests are uncorrected; with 4 tasks × 4 measures, one or two p-values below 0.05 could arise by chance.
  The Ant efficiency results (p = 0.002 on both step measures) are the strongest.
- Spec 4, online DARB, reuses these seeds and this shared code unchanged (ADR-008).
