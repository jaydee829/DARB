# Stage 2, spec 4: online DARB (design)

Date: 2026-12-22. Status: reviewed for buildability; awaiting the author's approval. ADRs: 003, 005, 008 (spec split), 009 (online, not
probe-fixed), 011 (seeds, pairing), 012 (schedule), 014 (K), 018 (infrastructure), 019 (PPO settings), 020 (run
procedure).

## Intent

Online DARB sets the dense reward weights during training from the changes and ranges it observes, with no derivation
from the dynamics. The question is whether it does as well as analytic DARB, whose bounds took hand derivation
(spec 1). If it does, DARB can be used where the dynamics are complex or hard to measure (ADR-017).

**Success is matching analytic DARB, not beating the default weights** (author, 2026-12-22). Analytic DARB tied the
default overall in the baseline (`docs/stage2_baseline_report.md`), so a win over the default is not expected here.

A second question: does smoothing the weight updates make training more stable than applying each new estimate at
once (author, 2026-12-22)?

## What we know already

Replays of the update rule on the baseline's default-arm tracker logs (2026-12-22, throwaway scripts; the `replay`
deliverable below makes them reproducible). They change no training, so they cannot show how changed weights would
alter the policy and hence the data.

- **Weights land near the analytic ones.** Final control-to-forward weight ratio, median of 5 seeds:

  | Task | Default | Analytic | Consecutive change, running max | Action-driven change, running max |
  |---|---|---|---|---|
  | Hopper | 0.001 | 0.19 | 0.20 | 0.06 |
  | Walker2d | 0.001 | 0.30 | 0.26 | 0.11 |
  | HalfCheetah | 0.10 | 0.86 | 0.74 | 0.22 |
  | Ant | 0.50 | 1.14 | 1.00 | 0.76 |

- **With two dense terms the ranges cancel.** The applied weight is `K * k_c,i / range_i`, and for n = 2 this
  gives `weight_ctrl / weight_forward = max|df_forward| / max|df_ctrl|`. Ranges then affect only the dense group's total scale. Ant (n = 3) has no such
  cancellation.
- **The baseline report's "spec-4 gap" is therefore misleading.** It says consecutive changes are 2 to 3 times worse
  than action-driven ones, measured on `k_c`. On the weights that training uses, consecutive changes are closer.
  Part of that is that they include impacts and drift, which the analytic bound excludes (ADR-013).
- **Updating every rollout moves the weights rarely but in jumps.** Median over 15 seeds, control-to-forward ratio:

  | Task | Largest jump after 40,960 steps: naive / averaged | Within 10% of the final ratio for good: naive / averaged |
  |---|---|---|
  | Hopper | 20% / 4.5% | 125k / 150k steps |
  | Walker2d | 8% / 0.9% | 128k / 157k |
  | HalfCheetah | 19% / 0.4% | 547k / 559k |
  | Ant | 6% / 0.5% | 911k / 915k |

  "For good" means the first update after the last one outside 10% of the naive rule's final ratio. It varies widely
  by seed: on Ant, from about 20k to 1.6M steps for the naive rule.

## Goals

- An online weight rule in the training code, general to any env with a component adapter and usable without any
  analytic quantity.
- Two online arms on the baseline's four tasks, seeds, budgets and settings, compared with the stored baseline runs.
- A pre-registered equivalence test of online against analytic DARB, and a stability comparison of the two online
  arms.
- The weight trajectory of every online run, plotted against the analytic weights.
- A corrected gap section in the baseline report.

## Non-goals

- Beating the default weights, or new tasks where the default weights are poorly scaled.
- Priorities other than `k_p = 1`. A forward priority on Ant is a follow-up (below).
- Training arms for p99, decayed max, action-driven changes, annealing or freezing. They are compared by replay only.
- State-local or binned maxima, sparse-term balancing, a new K rule, mid-run resume.

## Anti-goals

- Any analytic quantity reaching the online rule. The analytic CSV may be read for logging and figures only.
- Retraining or altering the baseline runs, or a code change that would alter them if they were rerun.
- A margin, rule constant or seed count changed after seeing online results.
- A silent fallback when a weight cannot be computed.
- Compute on unreviewed code (ADR-007).

## Decisions

### The online rule (author, 2026-12-22, unless marked)

- **Signal:** consecutive change `|f_i[t] - f_i[t-1]|` within an episode. The first step after a reset is excluded, and
  so are steps where a sparse term changes value (ADR-005). This is the tracker's `consecutive` /
  `exclude_sparse_events` series.
- **Statistic:** running maximum over all training so far.
- **Range:** observed max minus min of `f_i` over all steps so far (sparse-event steps included, as the tracker does).
  This is used even for terms with a declared bound; it departs from ADR-003 because the arm must not need bounds.
- **Weights:** `w_i = max|df_i| / range_i`, then `k_c`, then `k_i = K * k_c,i` with `k_p = 1`, and the applied weight on
  the raw term is `k_i / range_i`. Use the existing functions in `darb.balancing`.
- **K:** `sum_i k_gym,i * range_i` over dense terms, the ADR-014 rule with observed ranges. It is recomputed with the
  ranges at every update. The default weights enter only here, as the dense group's scale against survival.
- **Sparse terms** keep their default weight (ADR-004).
- **Update time:** after each rollout, before the next one starts. Weights never change within a rollout, and rewards
  already in the buffer are not relabeled. With several envs the statistics are pooled and every env gets the same
  weights.
- **VecNormalize** is unchanged. Its return variance accumulates over all training, as in the baseline.

### Two online arms

- `online`: the new weights are applied in full after each rollout.
- `online_averaged`: the applied weights are an exponential moving average of the same targets,
  `applied += a * (target - applied)` with `a = 1 - 0.5 ** (rollout_steps / 20_000)`, starting from the even weights.
  It averages the applied weights, not `k_c`. `rollout_steps` counts env steps over all envs.
  The 20,000-step half-life is Claude's call from the replay above; it is fixed for all tasks.

### Even start and warm-up (author, 2026-12-22)

- **Warm-up:** 2,048 steps of the untrained policy (stochastic actions, ADR-006) in a separate env, before training.
  It gives each term's range. Nothing is learned from it.
- **Even weights:** `k_i = K / n` (every `k_c = 1/n`), so the applied weight is `K / (n * range_i)`. They are used for the
  first training rollout. Raw weights of 1 were rejected: on Ant, contact cost dominates by its units (first-rollout
  mean reward -5.5 per step against -1.1) and inflates the reward normalizer for hundreds of thousands of steps.
- The warm-up's ranges and maximum changes also seed the running statistics. (Claude's call: it is genuine
  experience of the untrained policy.)
- **Pairing is preserved:** after the warm-up, the global RNGs (python, numpy, torch), the policy, the training env and
  VecNormalize are exactly as they would be without it. The warm-up env is reset once with seed `2_000_000 + seed`
  (disjoint from training and eval seeds) and then unseeded, and uses its own observation statistics. (Claude's call.)
- Warm-up steps are not counted in the budget; the report states them (at most 0.16% of a budget).
- **Degenerate terms:** if a dense term has zero range after the warm-up, or the weights are not finite at any update,
  the run fails with an error naming the term. On stored logs every dense term moves within 2,048 steps on every seed.

### Study (reuses the baseline)

- `studies/stage2_online/`, a config of `darb.arm_study`, with arms `default`, `analytic`, `online`, `online_averaged`.
  Tasks, budgets, PPO and env settings, evaluation and tracker settings equal the baseline's, pinned by a test.
- The `default` and `analytic` runs are read from `studies/stage2_baseline/data/`, never retrained or copied, and pass
  the same stale-run check. `train` queues only the online arms.
- Seeds: 0-14 on every task, plus 15-19 on Walker2d and Ant, matching the baseline. No further blocks: the baseline has
  no more seeds to pair with. No decision depends on interim results.
- Both online arms keep the passive tracker and the learning-curve evaluation, unchanged.
- 140 runs, about 370 job-hours (the baseline's 140 runs took 367), about 5 days on the author's schedule. Schedule file
  and per-task step costs are the baseline's (ADR-020).

### Recording

- `run.json` records the weight rule and all its constants, and the stale-run check covers them.
- Each online run saves its weight schedule: per update, the step, running maxima, ranges, target weights and applied
  weights, plus the warm-up statistics. The live values also go to MLflow.
- The schedule must be reproducible offline from the run's `tracker.npz` and warm-up statistics. The log stores float32,
  so the updater and warm-up compute from float32 component values, which makes the match exact.
- `train/explained_variance` is saved per PPO update in the run directory, including the last update, which SB3 never
  logs. `analyze` does not read MLflow.

### Analysis (fixed before any online run)

- Scale: the baseline's per-task normalization (default step-0 IQM is 0, default final IQM is 1). IQM and paired
  stratified bootstrap as in the baseline (10,000 resamples).
- **Primary test:** `online` against `analytic`, normalized AUC pooled over the four tasks. They are declared equivalent
  if the 90% interval of the difference lies inside **±0.15** (two one-sided tests at 5%). (Margin approved by the author before any online run.)
  - Chance of passing if the arms are truly equal, simulated from the baseline's analytic-arm seeds: about 97% at ±0.15
    and 63% at ±0.10.
  - Outside the margin but including 0 means "not shown", not "different". The 95% interval is reported too.
  - The pooled IQM trims extremes, so a failure confined to Ant could be hidden. Per-task results are always reported
    beside it, with no per-task equivalence claim (Ant's interval was about 1 wide in the baseline).
- **Stability comparison:** `online_averaged` against `online`, paired differences with 95% intervals, per task and
  pooled, no margin (Claude's calls on the two stability measures):
  - Normalized AUC.
  - Largest fall in return: the largest drop of a seed's 3-point trailing-mean eval curve below its earlier best, on the
    normalized scale.
  - Mean explained variance of the value function over all PPO updates (SB3's `train/explained_variance`, from the
    run directory).
- **Secondary:** both online arms against `default`, and `online_averaged` against `analytic`, on the baseline's four
  measures (AUC, final return, steps to threshold, steps to convergence). Uncorrected, as in the baseline.
- **Weights:** each applied weight relative to forward, online over analytic, at the end of training: IQM and 95%
  interval per task. Descriptive only.
- The existing analytic-against-default numbers must come out identical to the committed baseline tables.
- **Figures:** learning curves with four arms; a weight-trajectory figure per task showing both online arms with bands
  and the analytic and default weights as reference lines. Labels: "Online DARB", "Online DARB (Averaged)".

### Replay table

- A `replay` command computes, from the default-arm tracker logs of all baseline seeds, the weights each alternative
  would have set: max, p99 and decayed max; consecutive and action-driven changes; naive, 20k-step average, running
  mean, and freezing at 100k and 400k steps. It writes one CSV in the study's results. No warm-up data exist for those
  runs, so the first rollout stands in for the warm-up. The table's
  metadata states the definition of every summary measure.

### Baseline report correction

- The gap section and its summary bullet in `docs/stage2_baseline_report.md` are corrected with a dated note: the
  original `k_c` finding stays, followed by the weight-ratio view and why the ranges cancel for two terms, with numbers
  over all seeds from the replay table. No pre-registered result changes.

### Follow-up, not in this spec

- **Ant forward priority:** the same `k_p > 1` on forward in both the analytic and online arms, Ant only, 40 runs and up
  to 170 job-hours. It tests whether the weaker forward incentive slowed Ant. Restoring the default forward weight of
  1.0 takes about `k_p = 4` online and 8 analytic. Its value and seeds are set in its own spec. Logged in `issues.md`.

## Approaches considered

- **Update rule:** (1) naive and averaged arms, **chosen by the author**; (2) naive only, which halves the compute but
  leaves the stability question open; (3) annealing or freezing, which end up to 6% (running mean) and 9-19% (freeze at
  100k) away from the naive rule's final ratio in replay.
- **Start:** (1) even on normalized terms after a warm-up, **chosen by the author**; (2) raw weights of 1, rejected above;
  (3) default weights, rejected by the author as human-tuned; (4) DARB weights straight from the warm-up, workable, but
  not a neutral start.
- **Ant priority:** (1) separate follow-up in both arms, **chosen by the author**; (2) online only, which would confound
  the comparison and pick `k_p` on seeds already seen.

## Order and gates

0. Checksum every baseline tracker log (done 2026-12-22: 140 of 140 pass; repeat before the replay). One log, Ant default
   seed 11, was reported failing from the memory cache earlier that day while the file on disk was intact, so a memory
   test before the full runs is recommended to the author.
1. Build the rule, the study config and the analysis, test-first. Produce the replay table and correct the report.
2. Automated checks:
   - An online run whose applied weights are forced to the default weights gives the same final parameters as a
     default-arm run (warm-up and updater leave training untouched).
   - The saved schedule equals an offline recomputation from `tracker.npz` and the warm-up statistics.
   - Baseline prefix: the default and analytic arms retrained on the new code to 81,920 steps reproduce the stored
     seed-0 `eval.csv` rows at steps 0 and 40,960 exactly, on every task.
   - The warm-up gives finite even weights for every (task, seed) of the study.
3. Smoke: both online arms, all four tasks, seed 100, 81,920 steps. Check the schedules, figures and overhead.
4. Whole-branch review, resolved (ADR-007), and the figures shown to the author, before the full runs.
5. Full runs in seed blocks 0-4, 5-9, 10-14, then 15-19 on Walker2d and Ant, on the author's go-ahead.
6. `analyze`, then the report `docs/stage2_online_report.md`, ADR-021 and the notes.

## Left to the builder

- Where the updater lives, provided the tracker's log and summaries stay bit-for-bit unchanged and the updater reads
  `info["darb_components"]` without needing the tracker (which is MuJoCo-only).
- The config schema for online arms and for reading runs from another study.
- File format of the weight schedule, and the layout of the weight-trajectory figure within the house style.
- How the analysis names comparisons that are not against the default arm.
