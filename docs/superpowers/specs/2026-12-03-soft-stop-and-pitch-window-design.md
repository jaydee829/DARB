# Spec 1 follow-on 2: soft joint stops and the healthy pitch window — short design

Follows `2026-12-03-joint-travel-ceiling-design.md`, on the same branch (PR #2), before merge.

## Intent and why

The travel-limited ceiling `min(terminal, √(2·α·θ))` assumes a stroke starts from rest at a rigid stop. The final
review showed that MuJoCo's stops are soft, and Ant's ankles reach 21.07 rad/s against a 14.58 ceiling in
bang-bang rollouts. A decomposition (2026-12-03) puts the excess on the ankle's own stop: actuator +11.3 rad/s,
own joint limit +8.9, other limits, contact and gravity ≈ 0. Separately, the author pointed out that termination
limits reachable states. With the foot welded, torso pitch rate is the sum of the chain joint rates, so the
healthy pitch window (Hopper ±0.2 rad, Walker2d ±1.0 rad) caps it. A sampled check tightens v_max from 58.0 to
39.8 m/s (Hopper) and from 232 to 172 m/s (Walker2d). Both stay dynamics-derived. Author, 2026-12-03: "yes to
both".

## Goals

1. **Soft-stop ceiling.** Inside an active joint limit, MuJoCo's constraint gives the joint, in its own coordinate,
   `r̈ = (1 − d)·u + d·(−b·ṙ − k·r)`. Here `r` is penetration and `u ∈ [−α, α]` is the unconstrained joint
   acceleration. `b`, `k` and `d` come from the joint's `solref` and `solimp` (MuJoCo's documented soft-constraint
   model: `b = 2/(dmax·timeconst)`, `k = d(r)/(dmax²·timeconst²·dampratio²)`, `timeconst ≥ 2·timestep`; checked
   against the MuJoCo modeling and computation docs, 2026-12-03).
   - From this, derive the largest exit speed `g(v_in)` from a stop, given the entry speed.
   - Bounded input and real eigenvalues allow bang-bang control with at most one switch (Pontryagin/Feldbaum), so
     the worst case is a one-parameter search over the switch time, not a guess.
   - Combine with the stroke across the travel, `v_in,next² = g(v)² + 2·α·θ`, and take the fixed point `v*` of
     the cycle.
   - Ceiling = `min(terminal, v*)`. Use the model's integrator and timestep, so the result describes the
     discrete step the env actually runs.
2. **Pitch window**, on tasks with `terminate_when_unhealthy` and a `healthy_angle_range` (Hopper, Walker2d).
   - Pitch rate is capped by `w_max = √(2·α_pitch·W)`, where `W` is the window width. `α_pitch` is the largest
     torso pitch acceleration over modes (each welded foot and flight) and configurations. It includes joint-limit
     constraint forces, bounded by goal 1's maximum constraint acceleration.
   - `v_max` = max over configurations of the vertex max of `‖G·q̇‖` over the box `|q̇_j| ≤ ceiling_j` intersected
     with the slab `|c·q̇| ≤ w_max`, where `c` is the pitch row of the welded root map.
   - The episode's last step still pays forward reward, so the range is `v_max + max|Δf|`.
3. **Validation (slow tests).** Over seeded bang-bang rollouts on every task, assert:
   - joint speed ≤ ceiling;
   - torso pitch rate ≤ `w_max` while healthy;
   - forward velocity is within the range.
   These validate the derivation; they never set a value.
4. **Carry-overs.** The previous follow-on's final-review minors: the `forward_bound` Raises docstring, the
   √-scaling test, labelling Ant's `α ≈ τ/armature` as an observation, and the `cmd_tightness` docstring length.
   The doc must also drop the "conservative" claim that the review refuted.

## Fallback (author ruling)

Use the fallback if the soft-stop derivation needs a fitted constant, relies on unsupported guesses, has no fixed
point, or fails validation. The author: "our fallback can be the 17 m/s ... a generous range anyway". That figure
uses the measured ankle peak (21.07 rad/s) in Ant's column sum; the hard-stop ceiling itself gives 13.3 m/s.

Pending the author's confirmation, I read the fallback as: Ant's forward range 17 m/s, labelled `assumption` and
sourced to the measured peak, with the departure from dynamics-only derivation stated. The pitch window has its
own fallback: if its validation fails, drop it and keep the travel-limited v_max.

## Non-goals

- A new K rule (ADR-014, still under revisit).
- The healthy height range.
- Gait-level speed limits.

## Constraints

- Labels, grid rule, the `combine_mode_maxima` ruling and clean provenance, as before.
- Code review before regeneration.
- Report theory discrepancies; don't tune constants to make the tests pass.

## Approaches

1. **Constraint-space 1-D model with extremal control** (chosen). It is derived from documented model parameters,
   with a finite search.
2. **Simulate the isolated joint under searched action sequences.** Less transparent, and the joint's isolated
   inertia differs from its in-body inertia. It is used only as a cross-check.
3. **Measured peaks.** These are experience, not derivation. Fallback only.

## Left to the builder

Function names, how `d(r)` from `solimp` enters (exact curve, or its max as a conservative choice, stated), and
the fixed-point solver.
