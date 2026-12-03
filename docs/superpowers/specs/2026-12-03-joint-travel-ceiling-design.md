# Spec 1 follow-on: travel-limited joint speed ceilings — short design

Follows `2026-12-02-analytic-gradients-design.md` (spec 1). Same branch and PR (#2), since that PR's forward
spans are what this changes.

## Intent and why

The spec-1 joint-speed ceiling is the terminal speed under full torque against damping, `gear·|ctrl|max /
damping`, so Ant's joints reach 150 rad/s and the forward range is ±127.3 m/s. But a joint can only
accelerate across its own travel: Ant's hips move 1.05 rad and ankles 0.70 rad, so at about 152 rad/s² a
stroke from rest ends near 15–18 rad/s. The ceiling ignores joint limits (ADR-013 left joint-limit impulses
out), which makes the forward spans 15×–870× looser than any reachable speed. That looseness skews the
realized balance between terms and makes every K rule tried so far unworkable (2026-12-03 discussion). The
author: "if the joint can only move so far, we should be considering that in how it contributes to the
maximum achievable acceleration, and thus the maximum velocity."

## Goals

- Joint-speed ceiling per actuated dof: `q̇max_j = min(gear_j·|ctrl|max_j / damping_j, √(2·α_j·θ_j))`, where
  `θ_j` is the joint's travel (XML range width) and `α_j` the largest joint acceleration.
- `α_j` = max over modes (each welded foot and flight, the same modes as the forward rate) and configurations
  (the same domain and grid machinery as the forward `max|Δf|`) and ctrl-box vertices of
  `|(A · (B·τmax·a + qfrc_passive − qfrc_bias))_j|` at zero joint velocity. Gravity and springs are included
  because the range is about which states are reachable, not about what the action alone changes (the `Δf`
  stays action-driven, ADR-013).
- The forward `v_max` (column-norm sum) uses the new ceilings. `max|Δf|`, ctrl and contact are unchanged.
- Doc and tables (agreed 2026-12-03, item 1): drop `K` and `k` from the cross-source tightness comparison
  (they are in normalized units of different spans), state that raw-weight ratios
  `(k_c,i/span_i)/(k_c,j/span_j)` do not depend on K, and report the per-step dense swing
  (Σ weight × span) over the numerical spans under the default and analytic weights, as a diagnostic.

## Non-goals

- Choosing a new K rule. ADR-014 stays in force until the author revisits it on the tighter numbers.
- Tightening `max|Δf|` or contact, or folding Coriolis terms into `α`.

## Constraints

- Every number keeps its labels (`closed form`, `assumption`, `grid max`) and the range stays `dynamics`.
- Same grid rules as spec 1 (nested grids, two settled refinements ≤ 1%, raise at the cap).
- Results regenerate with clean provenance sidecars; doc tests (values match the CSVs, citations) pass.
- Code review before the regeneration run.

## Approaches

1. **`min(terminal, √(2αθ))` with a gridded `α`** (chosen). Dynamics-derived, conservative (ignoring damping
   during the stroke only raises the reach), reuses the spec-1 grid machinery.
2. **Exact damped stroke** (solve `q̈ = α − c·q̇` over the travel). Tighter, but needs an effective inertia per
   joint that the coupled model does not give cleanly. Rejected for now: approach 1 already removes the ~10×.
3. **Episode-time reachability** (`α·T`). Rejected: the bound's own acceleration reaches 127 m/s in 1.7 s, so
   episode length never binds.

## Assumptions (stated in notes and the doc)

- A stroke starts from rest: at a joint stop (the models' limits use MuJoCo's default `solref` damping ratio 1,
  critically damped, so no bounce) or at an interior reversal, and covers at most the travel.
- `α` uses zero joint velocity: Coriolis and centrifugal terms are left out (velocity-dependent).
- Unlimited joints have unbounded travel, so the terminal ceiling applies alone.
- `α` is a max over a finite domain, like every grid max here.

## Left to the builder

Function names, caching of per-configuration evaluations so the per-joint searches share work, how the
ceiling's binding limit (damping or travel) is reported in the notes.
