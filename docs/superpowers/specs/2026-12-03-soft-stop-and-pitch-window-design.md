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

## Revision (author rulings, 2026-12-04) — supersedes goal 1 and the fallback below

Task 1 of the plan came back blocked (2026-12-03; the implementer report is summarized here):
- Ant's `init_qpos` puts every ankle at 0°, outside its range (±[30°, 70°]), so each episode starts about 30°
  past the stop. The 21 rad/s peaks are the expulsion after reset. After about 20 physics steps the ankle peak is
  ≤ 15.18 rad/s against the rigid-stop ceiling 14.58 (about 4%).
- The soft-stop model needs MuJoCo's effective impedance `d_eff = I/(I + ρ(1 − I))`, which makes Walker2d's and
  HalfCheetah's stops underdamped, so the one-switch worst case is not proven there. The fallback condition is met.
- HalfCheetah's terminal ceiling `gear·|ctrl|max/damping` is not a bound: rollout peaks 29.6–40.5 rad/s against
  20–26.7. Spec 1 left the joint springs (stiffness 60–240) out of it (ADR-013).

Rulings:
1. **Joint ceilings use the rigid-stop reach** `√(2αθ)` (the fallback; Ant forward range 13.3 m/s), labelled
   `assumption`. The doc states both known Ant violations and their sizes. The reset transient is excluded from
   the ceiling: no action causes it, and `k_c` measures how much the state changes due to control (author).
   The steady-state soft-stop excess (≤ 15.18 against 14.58) is stated as a known violation.
2. **Terminal ceiling counts springs and gravity**, so it is a bound:
   `terminal_j = (gear_j·|ctrl|max_j + spring_j + gravity_j) / damping_j`, where `spring_j = k_j·max(|lo − ref|,
   |hi − ref|)` over the joint's range, and `gravity_j` is a configuration- and orientation-free closed-form bound
   on the gravity torque about joint j (subtree mass × g × the longest kinematic lever to any subtree COM). Inertial
   coupling and constraint forces stay out (stated, checked by the rollouts). A prototype (2026-12-04) put
   HalfCheetah's ceilings at 40–68 rad/s, above every rollout peak, and its forward range near ±118 m/s.
3. **Considered and not taken (prototype numbers, 2026-12-04):** integrating the acceleration along the stroke,
   `v² ≤ 2∫α(q)dq`, with or without the joint's own damping, lowers HalfCheetah's ceilings by about 4% on one
   joint, because the acceleration is mostly the motor on light limbs. Even ceilings equal to the measured peaks
   give a forward range of ±73.3 m/s against roughly 10–15 m/s for trained agents. The looseness is gait-level
   (every joint at its peak at once, best pose), which stays a non-goal.
4. **Pitch window** stays, under the same rigid-stop assumption: `α_pitch` leaves out joint-limit constraint forces
   (stated). It is used only if the rollout check (pitch rate ≤ `w_max` while healthy) passes; otherwise dropped.
5. **Validation test:** every task must pass, except Ant's joint-speed check, which is `xfail(strict=True)` with
   both known violations in its reason, so a future fix shows up.
6. **Framing (author):** where the dynamics give a good gradient approximation, analytic DARB saves work; where
   they are complex or hard to measure, that motivates online DARB (stage 2, spec 4). Every task gets the
   analytic-vs-observed comparison of `k_c` and performance; the author expects HalfCheetah to be the one to
   watch and the motivating example.

No soft-stop module is built. Goal 1 below and the fallback section are kept as the record of the first attempt.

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

## Fallback (author ruling, 2026-12-03)

If the soft-stop derivation needs a fitted constant, relies on unsupported guesses, has no fixed point, or fails
validation: keep the rigid-stop ceiling (Ant forward range 13.3 m/s), labelled `assumption`, and state plainly that
MuJoCo's soft stops violate it (measured ankle peak 21.07 rad/s against 14.58). Author: "We don't want to use
empirical limits where it's possible to use analytic." The pitch window's fallback is to drop it and keep the
travel-limited v_max.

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
