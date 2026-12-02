# Architectural Decision Records

This file documents key architectural decisions, their context, and trade-offs.

## Templates

### ADR-XXX: Decision Title (YYYY-MM-DD)

**Context:**
- Why the decision was needed
- What problem it solves

**Decision:**
- What was chosen

**Alternatives Considered:**
- Option 1 -> Why rejected
- Option 2 -> Why rejected

**Consequences:**
- Benefits
- Trade-offs

## Decisions

<!-- Newest first. -->

### ADR-001: Gymnasium + Stable-Baselines3, no CoRL (2026-12-01)
**Context:**
- Move DARB off CoRL/RLlib onto standard tooling for research reach.
**Decision:**
- Gymnasium envs + SB3 (PPO, CPU) + PyTorch; uv-managed Python 3.12.
**Alternatives Considered:**
- CoRL/RLlib -> Narrow audience; explicitly excluded.
**Consequences:**
- Pros: Widely used, simple callbacks/wrappers. Trade-offs: revisit if stage 2 needs training-loop changes SB3 can't express.

### ADR-002: Stage-1 environment family = Gymnasium MuJoCo v5 (2026-12-02)
**Context:**
- Env-selection study (`studies/env_selection/report.md`): does DARB have something to balance, and does reweighting move learning?
**Decision:**
- MuJoCo v5 (Hopper, Walker2d, HalfCheetah, Ant); Ant is the main stage-2 testbed. highway-fast-v0 ranked second (spread 1.018, null P4).
**Alternatives Considered:**
- DMC, Gymnasium-Robotics, Meta-World -> rejected at desk screen; MO-Gymnasium -> fallback only (`desk_screen.md`).
**Consequences:**
- Pros: All four tasks have k_c spread CI excluding 1 and a P4 effect. Trade-offs: aerospace envs deferred.

### ADR-003: DARB weight uses Eq. 15 reward range; analytic bounds where declared (2026-12-01)
**Context:**
- Reference CoRL wrapper double-normalizes (reward range then state range); see `docs/theory_check.md`.
**Decision:**
- w_i = max|Δf_i| / range(f_i); range = analytic bound where one exists, observed range otherwise (forward velocity).
**Alternatives Considered:**
- State-range convention (reference wrapper) -> disagrees with Eq. 15. Observed range everywhere -> unstable ctrl weights.
**Consequences:**
- Bound vs reachable range is an open theory question (Ant contact 78 vs 26 observed).

### ADR-004: Sparse terms never mixed with dense; lone sparse excluded (2026-12-01)
**Context:**
- Sparse/dense combination is an open DARB research question.
**Decision:**
- Balance dense terms among themselves; lone sparse terms (MuJoCo reward_survive, highway collision) keep default weight in every arm; highway on_road is a multiplicative gate outside balancing.
**Consequences:**
- Follow-up: balance sparse and dense groups independently, then prioritize between groups (author's suggestion).

### ADR-005: Crash/fall steps excluded from dense gradient stats for DARB arms (2026-12-01)
**Decision:**
- `arm_variant: exclude_sparse_event_steps` (author ruling); both variants always reported.

### ADR-006: Trained-policy probes use the stochastic policy (2026-12-01)
**Decision:**
- deterministic=False: the action distribution training explores is DARB's "achievable change".

### ADR-007: Code review before compute (2026-12-01)
**Decision:**
- No experiment/training beyond a smoke test until reward/env code, configs and metric logging are reviewed (user rule, `~/.claude/CLAUDE.md`).


## Usage Tips

- Check this file **before** proposing an architectural change. If the proposal
  conflicts with an existing ADR, acknowledge the prior decision and explain why
  revisiting it is warranted.
- ADRs are lightweight and historical — keep all of them.
- Find decisions about a topic with
  `Grep(pattern="^### ADR-", path="docs/project_notes/decisions.md")` or a keyword search.
