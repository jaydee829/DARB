# Stage 2, spec 1: Analytic max-gradient derivations for MuJoCo v5 — design

## Intent

Stage 2 compares **online DARB** (max gradients tracked from experience during training) against an
**analytic-DARB baseline** on Gymnasium MuJoCo v5. The comparison covers training efficiency, gradient
convergence, how the estimates affect training, and evaluation performance (ADR-008). The baseline needs
max-gradient and range values that come from the dynamics, not from probes (ADR-010). Reviewers must be able to
check every number by hand against the source: the environment code and the model XML. This spec produces those
values. Doing the dynamics homework in the open is the point.

Stage 1 had analytic ranges only for ctrl and Ant contact. Every max gradient was measured from probes. This spec
supplies, for each dense term, both quantities the DARB weight needs (Eq. 15, `w = max|Δf| / range(f)`, with
`Δt` = one env step). It derives them from the dynamics.

## Goals

1. A derivation document a reviewer can verify by hand. For each task and each dense term it gives the range of
   `f` and the max per-step change `|Δf|`. Every constant cites its source: an XML attribute or a Gymnasium env
   source line.
2. Tested code that computes each bound from the compiled MuJoCo model (not hard-coded numbers), with tests
   that check it against the hand-derived values in the document.
3. Analytic-arm DARB outputs (`w`, `k_c`, `k`, with `k_p = 1`) for each task, consumed by spec 3.
4. A tightness check: how loose each bound is compared with model-based numerical estimates and the stage-1 probe
   values. It is reported only, never used by the analytic arm.

## Non-goals

- Running any training (spec 3 runs the baseline; spec 4 the online arm).
- MLflow, analysis tooling, the runner schedule, the gradient tracker (spec 2).
- Sparse terms. Hopper and Walker2d `survive` is a lone sparse term and stays excluded (ADR-004).
- Changing the Gymnasium reward definitions.

## Anti-goals

- A number in the document a reviewer cannot trace to a file and line or an XML attribute.
- Probe or rollout data feeding the analytic arm (ADR-010).
- Hard-coding the derived constants in the code. The code must read them from the model so a version bump is
  detected, not silently carried.
- Presenting a grid maximum or a numerical estimate as a closed form.

## Constraints

- Tasks: Hopper-v5, Walker2d-v5, HalfCheetah-v5, Ant-v5, at default constructor kwargs (the stage-1 setting).
- Versions pinned and named together everywhere, e.g. "Hopper-v5 (Gymnasium 1.4.0, MuJoCo 4.1.0)". The env id
  fixes the reward rules; the package version fixes the cited lines and XML values; the engine version fixes the
  numerical tightness-check values. Citations use GitHub permalinks at those release tags. *(my call)*
- Δt is one env step: `model.opt.timestep × frame_skip` (e.g. Hopper 0.002 × 4, Ant 0.01 × 5), read from the env.
- Project tooling as usual: uv, pytest, ruff, ty, Google docstrings, TDD; reuse the `darb` package's existing
  math (`balancing.calculate_weights`, `calculate_c_gain`, `calculate_gain`) and `ComponentSpec.bounds`.
- Stage-1 DARB conventions stand (ADR-003): Eq. 15 with the range of `f`; `k_p = 1`; balancing over dense terms only.

## Approaches considered

1. **Closed-form bounds from model constants only.** Provable and hand-checkable, but likely very loose, and silent
   on contact.
2. **Model-based numerical estimates** (MuJoCo's own derivatives over sampled states). Tighter and tied to the
   model, but a max over samples is not a proof.
3. **Mix (chosen by the author).** Closed form wherever it exists, a stated-assumption bound for forward
   velocity, and approach 2 reported beside it as a tightness check. The analytic arm uses the closed-form /
   stated-assumption values.

For the forward-velocity assumption, three options were weighed. The author chose **no-slip push-off**: the body
cannot move faster than a planted foot can push it. A task-declared speed range was rejected because it is a
design choice, not dynamics. Using observed data for forward's range was rejected because it conflicts with ADR-010.

Builder-check rulings (author, 2026-12-02):
- **Planted means welded.** A stance foot neither slips nor rotates about its contact, and the bound is the max
  over feet, one stance foot at a time. A pure point or rolling contact leaves an unactuated, undamped pivot (the
  body pitching over the foot), and the bound would be infinite. The pivot and multi-foot (closed-chain) stances
  are stated limits of the bound, quantified by the tightness check.
- **Declared-limit extremes, not worst-case proofs.** Joint-speed ceilings are max torque against damping. Joint
  springs (HalfCheetah stiffness 60–240), gravity, coupling torques between links and joint-limit impulses are
  stated assumptions. They are not folded into the bound. This matches the dissertation's use of max control and
  max velocity (V = 400 ft/s).
- **Max |Δf| is action-driven.** It counts only the change an action can cause in one step. DARB's formulation is
  in terms of ∂s/∂a (`k_c = ∇_a r`). Touchdown impacts and other state-driven jumps are excluded. This rule
  applies to every term, including Ant contact.

## Design

### Classification rule for ranges (author's framing)

Every range is labelled one of two kinds:
- **Dynamics-based:** the system itself limits it. Examples are velocity under no-slip push-off, or distance
  under a fuel limit.
- **Task-based:** it describes where the agent operates. An example is the dissertation's d ∈ [0, 10000].

The document labels each bound with its kind. In this spec every range is meant to be dynamics-based. Any bound
that turns out task-based is flagged to the author.

Every derived number also carries a **derivation label**:
- `closed form`: an exact expression in model constants.
- `assumption`: closed form under a stated assumption, here no-slip.
- `grid max`: the expression needs a max over configurations, taken over a fixed grid.
- `numerical`: tightness check only.

### Per-term derivations

`f` is the unweighted component, as the stage-1 `ComponentRewardWrapper` exposes it.

- **ctrl**, `f = −Σ a_j²`, over the action box from the XML `ctrlrange` (all ±1 here). Labelled `closed form`.
  - Range: `[−Σ a_max,j², 0]`.
  - Max |Δf|: the full range. The action is chosen fresh each step, so it can jump from 0 to a corner.
- **contact** (Ant), `f = −Σ clip(cfrc_ext, lo, hi)²` over the 13 non-world bodies × 6 components. The world
  body row is structurally 0.
  - Range: `[−78·max(|lo|,|hi|)², 0]`, which is `[−78, 0]` at the default `contact_force_range = (−1, 1)`.
    Labelled `closed form`.
  - Max |Δf|: action-driven (per the ruling above). Count only the change in clipped contact force that a
    one-step torque change can cause on bodies already in contact. Map `Δτ_max` through the contact Jacobian
    against the 1 N clip, with the max over contact configurations taken as a `grid max`. Impacts from bodies
    making or breaking contact are excluded. If the derivation shows the actuators can drive every
    contact-capable element across its full clip range in one step, the result equals the swing over those
    elements. The document shows which. If no action-driven bound can be derived, this is a stop-and-report
    point. Labelled `assumption`.
  - The document also notes whether all 13 bodies can reach saturation at once. This is a reachability note,
    not a change to the number (ADR-010).
- **forward**, `f` = the env's forward velocity: the root/torso x displacement over the step ÷ Δt, exactly as
  each v5 env computes it (cite the line). Labelled `assumption` (welded stance foot, declared-limit extremes,
  action-driven change):
  - Joint-speed ceilings: for each actuated joint, `q̇_max,j = gear_j · |ctrl|_max,j / damping_j`. This is the
    terminal speed under max torque against viscous damping. All of these values are present in the XMLs
    (e.g. Hopper gear 200, damping 1; HalfCheetah per-joint damping 1.5–6).
  - Range: with a stance foot welded to the ground, the torso's x velocity equals the foot-to-torso chain's
    joint velocities mapped through that chain's Jacobian. Bound: `v_max = max_q Σ_j |J_x,j(q)| · q̇_max,j` over
    the chain. The range is `[−v_max, v_max]`.
  - Max |Δf| per step: the joint-speed change over one env step under max torque is
    `|Δq̇| ≤ ‖M(q)⁻¹ τ_max‖ · Δt` (mass matrix from the model, including armature). That change is mapped through
    the same Jacobian bound. Where this needs a max over `q`, it is `grid max`. Impact-driven changes are
    excluded (action-driven rule). The document states how damping and the step-averaged definition of `f`
    enter, and lists springs, gravity and coupling as assumptions.
  - Per-task chain definition (which foot, which joints, which body's x is `f`): Hopper and Walker2d have one or
    two legs to the torso; HalfCheetah has front/back feet; Ant has four legs, with the torso as the main body.
  - The author's dissertation derived Dubins gains the same way: maximum control, maximum velocity, then the
    extremum of the reward derivative.
- **Configuration grids** *(my call)*: a fixed, deterministic grid over each joint's `range` from the XML.
  Its resolution is set so that refining it changes the result by under 1% (the check is reported). Unlimited
  joints get their grid over one revolution.

### Total reward K (author ruling, 2026-12-02)

`K = Σ k_gym,i · range(f_i)` over the dense terms. This is stage 1's formula (`src/darb/study.py`, `_darb_raw`),
here with the analytic ranges.
- **It keeps the default scale on purpose, as a control.** K sets only the scale of the dense group as a whole.
  The ratios within that group come from `k_c` alone (`k_p = 1`), so the hand-tuned weights do not affect the
  balance DARB is judged on.
- **K carries the designer's dense-vs-sparse scale.** This is a priority between groups (survive in Hopper,
  Walker2d and Ant), and sparse/dense balancing is out of scope (ADR-004). Holding it at the default means that in
  spec 3 the analytic arm differs from the default arm only in the balance within the dense group.
- **What is preserved is the maximum possible dense reward** (Σ k_gym·range at the analytic extremes), not the
  typical per-step reward. A loose analytic range shifts the typical reward toward the tighter terms. The
  tightness check reports this shift.
- The CSV reports both `k` and the raw env weight `k_i / range_i`.
- A K free of `k_gym` is a logged future ablation (`docs/project_notes/issues.md`), not part of this spec.

### Tightness check (reported only)

For each bound, put two estimates beside it:
- **Numerical:** MuJoCo's finite-difference transition derivatives (`mjd_transitionFD`) and direct one-step
  simulation under extreme actions, at states sampled within joint limits. This gives model-based numerical maxima
  of |Δf|.
- **Probe:** the stage-1 trained-policy probe maxima and observed ranges (`studies/env_selection/results/`).

Report the ratios (bound ÷ numerical, bound ÷ probe), and the `w`, `k_c` and `k` each set of values would give. This
shows reviewers and the author how loose each bound is and whether looseness reorders `k_c`.

### Outputs

- `docs/analytic_gradients.md`: the derivation document. Per task: the chain definition, each term's
  derivation with the label, the range kind, citations, final values, and the tightness table. A short
  assumptions section up front (no-slip; the contact-swing assumption; grid resolution).
- Package code computing every bound from a constructed env's compiled model (e.g. a module under
  `src/darb/`). It returns per-component `(range, max_abs_df, label)`, and the analytic arm feeds it into
  `ComponentSpec.bounds` and a max-gradient value.
- Tests:
  - Hand-derived values from the document, pinned for the cases a reviewer can check by hand, e.g. ctrl
    ranges, Ant contact 78, and one forward joint-speed ceiling.
  - The grid-convergence check.
  - An assertion that the code reads constants from the model: changing an XML/constructor value changes the
    bound.
- A committed results table (`analytic_bounds.csv` with a `.meta.json` sidecar, following stage-1 provenance
  conventions) with the analytic-arm `w`, `k_c` and `k` per task, under a new `studies/analytic_gradients/`
  (config + runner + results). Spec 3 reads this.

### Stop-and-report points

Stop and report to the author before building on these:
- A bound that cannot be made dynamics-based.
- An env whose forward definition does not fit the chain model.
- A bound whose looseness reorders `k_c` relative to both the numerical and probe estimates.

Don't silently pick an alternative.

## Follow-ups (other specs)

- Spec 2: passive tracker, MLflow, analysis, runner schedule.
- Spec 3: baseline runs that consume `analytic_bounds.csv`.
- Spec 4: online DARB.

## Left to the builder

- Module and function names; internal structure of the bound computations.
- How to pick states for the numerical check (count, sampling scheme), within joint limits and reproducible from
  a seed.
- Exact layout of the document's tables and the CSV columns, consistent with stage 1.
