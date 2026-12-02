# Cartpole check: the DARB numbers 2.93, 1.97 and 0.186 / 0.814

> **Author response (2026-12-02):** this cartpole implementation was not used in the dissertation. The findings below are acknowledged as a side case.

Question from the author: check the actual values on cartpole to make sure the math is right.

Sources:

- Reference code in `dubins-waypoint`. The constants and gains are in `experiments/darb/utils/reward_balancing.py::cartpole_rewards`. The reward gains are in `config/cartpole/agents/rewards.yml` (angle 0.186, position 0.814). At `7b4d5e90`, where they were set, the same file was at `config/agents/cartpole/rewards.yml`; it moved to `config/cartpole/agent/rewards.yml` in `3f902282` and to its current path in `f3b43d10` (both 2023-01-06). The dynamics are in `dubins_waypoint/core/simulators/cartpole/{platform,simulator,properties}.py`. The swing-up experiment loads the friction platform (§4). The bounds are in `config/cartpole/agents/{standard,swingup}_agent.yml` and `config/cartpole/environment.yml`.
- `dubins-waypoint` git history: commits `caf95c1a`, `e64da259`, `4371fc32` and `08c56158` (2022-11-16 to 2022-12-02), and `7b4d5e90` (2022-12-06).
- The dissertation PDF. **It has no cartpole DARB section.** The only mention of cartpole is the Episode Parameter Provider example (PDF p. 69, printed p. 45). None of 2.93, 1.97, 0.186 or 0.814 appears in it. The numbers checked here exist only in the code and the config.
- This repo: `src/darb/adapters/cartpole.py` (the Gymnasium port of the two rewards) and `studies/cartpole_check.py`, which regenerates every number below in well under a minute: `uv run python studies/cartpole_check.py`.

The rewards, as configured in `rewards.yml` from commit `08c56158` on:

- Angle: f_θ = 0.5·(cos θ + 1), a `CosineDecayFromTargetValue` with `positive: True`. It is 1 at upright.
- Position: f_x = 1 − 1/((|x|/0.5)^(−2) + 1), a `SingleMeasSigmoidTVR` with tolerance 0.5 and p = 2.

## 1. Summary

| Item | Finding |
|---|---|
| 0.186 / 0.814 | **Reproduced exactly** by the reference `cartpole_rewards(max_reward=1, angle_max=45°, x_max=3)`, which is the current `__main__` call and the one at `7b4d5e90`. Output: (0.18610, 0.81390). The config gains were set from this script's output in the same commit (`7b4d5e90`, 2022-12-06). The brief's hand estimate of about 0.10 / 0.90 does not match the code; the arithmetic is in §3. |
| But the 0.186 computation has errors | (a) The angle term omits ∂f/∂θ. The cosine reward's maximum slope is 0.5, or 0.354 within ±45°. The script uses 1. With the factor included, which is also what `GradBalancedReward.calc_df_ds` would do, k_c = (0.314, 0.686). (b) It uses the state-range convention (theory_check #1), not Eq. 15. With Eq. 15 (reward range), k_c = (0.208, 0.792) using slope 0.5, or (0.271, 0.729) using slope 0.354. |
| 2.93 (angle) | **Reconstructed (inference, numeric match):** it is the angular rate of a pole that falls from rest at upright to 45° about a **fixed pivot** with **no applied force**: θ̇ = √(3g(1 − cos 45°)/(2l)) with l = 0.5 m. That gives 2.9345 (g = 9.8), 2.9360 (g = 9.81) and 2.9375 (g = 9.82). No comment, commit message or document states this. The match to three significant figures at the 45° bound used in the script is the evidence. |
| 1.97 (position) | **Not reconstructed.** No source, and no simple analytic candidate gives 1.97 (§2.2). Its context makes it max \|ẋ\|: it multiplies the position sigmoid's ∂f/∂x. |
| 2.93 and 1.97 as maxima | **Neither is a maximum of the actual dynamics.** With ±10 N force on Gymnasium CartPole at 45° / 3 m, a random policy reaches max \|θ̇\| = 5.30–5.55 and max \|ẋ\| = 3.26–4.60 (5 seeds). A push-toward-lean policy reaches \|θ̇\| = 3.62–3.67 and \|ẋ\| = 9.39–10.70. |
| Empirical k_c vs. analytic | Random policy, Eq. 15: k_c,angle = 0.252–0.267, close to the analytic Eq. 15 value 0.271. Push-toward-lean: 0.677–0.714, which **reverses which term gets the larger gain**. The k_c on cartpole depends strongly on the probe policy. |

## 2. Where 2.93 and 1.97 came from

### 2.1 History

Every gain in `rewards.yml` was set from the `cartpole_rewards` output of the same commit:

| Commit (date) | `cartpole_rewards` max_grads and call | Printed k | Gains written to `rewards.yml` |
|---|---|---|---|
| `caf95c1a` (2022-11-16) | angle 2.93·σ′(12°, p=2), position 1.0·σ′(0.5, 2). K = 0.1, angle_max = π (default), x_max = 4 | (0.01009, 0.08991) | 0.01 / 0.09 (angle reward = sigmoid p=2) |
| `e64da259` (2022-11-16) | angle 2.93·σ′(12°, 5), k_p,position = 100. Angle_max = 45° | (1.4e‑5, 0.09999) | 0.000014 / 1.0 |
| `4371fc32` (2022-11-18) | angle 2.93·σ′(12°, 5), **position 1.97**·σ′(0.5, 4). K = 0.01, 30°, 3 m | (0.000387, 0.009613) | 0.00039 / 0.00961 |
| `08c56158` (2022-12-02) | same, K = 1 | (0.0387, 0.9613) | **0.039 / 0.961, applied to the cosine angle reward**, although the script balanced a p = 5 sigmoid angle reward |
| `7b4d5e90` (2022-12-06) | **angle 2.93** (∂f/∂θ dropped), position 1.97·σ′(0.5, **2**). K = 1, **45°, 3 m** | (0.18610, 0.81390) | **0.186 / 0.814** |

2.93 first appears in `caf95c1a` and 1.97 in `4371fc32`. That commit's message is "chore: cartpole long horizon eval", and it adds evaluation launch configs. *Inference:* 1.97 may have been read off an evaluation run, but no evaluation output is in the repo, so this cannot be checked.

The σ′ used here is the corrected `sigmoid_derivative` (σ′(0.5, 2) = 1.29904), not the buggy 2022‑06 version from theory_check #2. I checked its source at `7b4d5e90`.

### 2.2 Candidates tested

All candidates use the cartpole equations: m_c = 1.0, m_p = 0.1, half-length l = 0.5, τ = 0.02, explicit Euler.

| Candidate | Value | Matches |
|---|---|---|
| Fixed-pivot free fall, 0° to 45° (√(3g(1−cos θ)/(2l))) | 2.934 / 2.936 / 2.938 (g = 9.8 / 9.81 / 9.82) | **2.93** |
| Free-cart free fall, 0° to 45° (momentum conserved, Gym's 4/3 − m_p cos²θ/m_t inertia) | 2.986 / 2.987 / 2.989 | no |
| The same unforced free-cart fall under the platform's own τ = 0.02 Euler steps (θ₀ = 0.001 / 0.01 / 0.05, g = 9.81) | 3.100 / 3.123 / 3.128 | no |
| 2.93 · 2/3 (checked by the reviewer) | 1.953 | no (for 1.97) |
| Fixed-pivot free fall, 0° to 30° | 1.985 / 1.986 / 1.987 | no (this is an angular rate, not a cart speed, and it rounds to 1.99) |
| Free-cart free fall, 0° to 30° | 2.037–2.040 | no |
| Constant ±10 N push from rest until \|θ\| reaches 12° / 30° / 45° (θ₀ ∈ {0, ±0.05}): max \|ẋ\| | 1.57–2.15 / 2.54–2.92 / 3.09–3.46 | no |
| Cart speed from momentum coupling while the pole falls freely | 0.08–0.10 | no |

Under a constant ±10 N push, \|θ̇\| at 45° is 5.6–6.0, about twice 2.93. 2.93 therefore holds only when **no force is applied**. It is a lower bound on what a ±10 N controller can produce, not an upper bound.

## 3. Arithmetic for 0.186 / 0.814

`cartpole_rewards(max_reward=1, angle_max=π/4, x_max=3, step_size=0.02)`:

- State ranges: θ ∈ [−π/4, π/4], so range(θ) = π/2 = 1.5708. x ∈ [−3, 3], so range(x) = 6.
- σ′(0.5, 2): u* = 0.57735. The numerator is (2/0.5)·u*⁻³ = 4 × 5.19615 = 20.7846. The denominator is (u*⁻² + 1)² = 16. σ′ = 1.29904 per m.
- w_θ = 2.93 × 0.02 / 1.5708 = **0.037306**. ∂f/∂θ is not included.
- w_x = 1.97 × 1.29904 × 0.02 / 6 = **0.0085304**.
- Σw = 0.045836. With n = 2, k_c,i = 1 − w_i/Σw = w_j/Σw. So k_c,θ = 0.0085304/0.045836 = **0.18610** and k_c,x = **0.81390**.
- With K = 1 and k_p = (1, 1), k = k_c = (0.186, 0.814).

So the larger gain goes to position, because by this measure the angle term changes about 4.4 times faster per unit range.

Variants with the same 2.93 and 1.97:

| Convention | w_θ | w_x | k_c (angle, position) |
|---|---|---|---|
| Reference script as run (state range, ∂f/∂θ = 1) | 0.037306 | 0.008530 | **(0.186, 0.814)** |
| Reference script, `no_dfds=True` | 0.037306 | 0.006567 | (0.150, 0.850) |
| State range with ∂f/∂θ = 0.5 (the `GradBalancedReward.calc_df_ds` path: cosine gives 0.5/1, sigmoid gives σ′/1) | 0.018653 | 0.008530 | (0.314, 0.686) |
| **Eq. 15** (reward range: f_θ ∈ [0.8536, 1], range 0.1464; f_x ∈ [0.0270, 1], range 0.9730), slope 0.5 | 0.2001 | 0.0526 | (0.208, 0.792) |
| **Eq. 15**, slope 0.5·sin 45° = 0.354 (the steepest slope within ±45°) | 0.1415 | 0.0526 | (0.271, 0.729) |

The brief's hand estimate of about 0.10 / 0.90 matches none of these. I could not tell which arithmetic produced it.

The cartpole configs do not use `GradBalancedReward`. It appears in the table only as the reference code's other path.

## 4. Reference platform vs. Gymnasium CartPole

| | Reference (`dubins-waypoint`) | Gymnasium `CartPole-v1` (1.4.0) |
|---|---|---|
| Gravity | 9.82 (simulator validator default), **overridden to 9.81** by `config/cartpole/environment.yml` | 9.8 |
| Masses / pole half-length | m_c 1.0, m_p 0.1, l 0.5 | same |
| Force | ±10 N: discrete (standard agent) or continuous Box [−10, 10] (swing-up agent) | ±10 N, discrete only |
| τ | 0.02 (frame_rate 50) | 0.02 |
| Integrator | explicit Euler, positions updated from old velocities | same |
| Friction | **Swing-up (the 45° / 3 m case the gains were set for) uses the friction platform.** `config/cartpole/experiments/swingup.yml` loads `platform_friction.yml` (`name: CARTPOLE_W_FRICTION`), and `simulator.py:45-46` then builds `CartpoleWithFrictionPlatform`. That platform has Coulomb cart friction μ_c = 5e‑4, pole friction μ_p = 2e‑6, and switches the sign of the normal force. The same chain held at `7b4d5e90` (`config/platforms/swingup_cartpole.yml`). The standard experiment uses the frictionless `CARTPOLE` platform | none |
| Angle | wrapped to [−π, π] | not wrapped (irrelevant inside 45°) |
| Termination | standard 30° / 2.5 m. Swing-up 45° / 3.0 m. Both agents share `rewards.yml` | 12° / 2.4 m by default. **Set to 45° / 3 m here**, matching the script and the swing-up agent |
| Initial state | x ~ U[−2, 2]. ẋ, θ, θ̇ ~ U[−0.05, 0.05] | all four ~ U[−0.05, 0.05] |
| Time limit | none in the agent config | 500 steps (TimeLimit). **It never truncated an episode in these runs**: the longest episode was 156 steps (random) and 292 steps (push-toward-lean), so it does not affect the numbers |

Apart from friction in the swing-up case, the equations of motion are the same. The friction is negligible here. The cart friction force is about μ_c·N ≈ 5e‑4 × 10.8 N = 5.4e‑3 N, or 0.05 % of the 10 N push. The pole term μ_p·θ̇/(m_p·l) is 4e‑5·θ̇ rad/s². In a simulation of the friction platform's equations, a constant ±10 N push to 45° gives max \|θ̇\| = 5.995 vs 5.998 without friction, and max \|ẋ\| = 3.455 vs 3.457. That leaves k_c unchanged to three decimals. 2.93 itself is a continuous, force-free, fixed-cart value, so friction does not enter it. Unforced Euler falls differ by up to 4 % with and without friction (2.99–3.14 vs 3.10–3.13). That spread comes from where the step that crosses 45° lands, not from the friction force. The gravity differences shift 2.93 only in the fourth digit (2.9345 to 2.9375). The initial cart position is the one material difference: the reference spreads x over ±2 m, while Gymnasium starts at about 0. That changes which positions a probe visits, and therefore the observed range of f_x.

## 5. Empirical check

Setup: `CartpoleDarbRewards(gym.make("CartPole-v1"))` with 45° / 3 m / tolerance 0.5 / p = 2, under `ComponentRewardWrapper`. Five seeds (0–4), 50 000 steps each, using `darb.probes.gradient.collect`. Rates come from the post-step observations, including terminal ones (obs = [x, ẋ, θ, θ̇]). They are summarized with `gradient_stats`.

The Eq. 15 k_c is `darb_from_probe(stat="max")`: w = max\|Δf\| / observed range(f). The "reference convention" column plugs the measured max \|θ̇\| and max \|ẋ\| into the script's formula in place of 2.93 and 1.97: state range, with ∂f/∂θ = 1, or 0.5 in the last column.

Two policies were used. "Random" is uniform actions. "Push-toward-lean" applies action 1 (push right) when θ > 0.

| Quantity | Analytic (reference) | Random, 5-seed range (mean) | Push-toward-lean, 5-seed range (mean) |
|---|---|---|---|
| max \|θ̇\| (rad/s) | 2.93 | 5.30–5.55 (5.48) | 3.62–3.67 (3.66) |
| p99 \|θ̇\| | – | 4.01–4.04 | 3.21–3.23 |
| max \|ẋ\| (m/s) | 1.97 | 3.26–4.60 (3.99) | 9.39–10.70 (10.06) |
| p99 \|ẋ\| | – | 2.00–2.17 | 6.28–6.69 |
| observed range f_θ | 0.1464 (to 45°) | 0.179–0.183 | 0.158–0.159 |
| observed range f_x | 0.9730 (to 3 m) | 0.913–0.974 | 0.975–0.976 |
| k_c,angle, Eq. 15 (empirical max\|Δf\|) | 0.208 / 0.271 | 0.252–0.267 (0.258) | 0.677–0.714 (0.701) |
| k_c,angle, reference convention, ∂f/∂θ = 1 | **0.186** | 0.167–0.221 (0.198) | 0.466–0.498 (0.483) |
| k_c,angle, reference convention, ∂f/∂θ = 0.5 | 0.314 | 0.287–0.362 (0.330) | 0.636–0.665 (0.651) |
| mean / longest episode (steps) | – | 37.4 / 156 | 146.0 / 292 |

The observed f_θ range exceeds the analytic 0.1464 because termination is checked after the step that crosses 45°: max \|θ\| = 0.87–0.88 rad, about 50°.

## 6. Discrepancies, stated plainly

1. **2.93 is not the maximum pole rate of the system the gains were used on.** It is the force-free, fixed-pivot fall rate to 45°. Under the same equations with ±10 N, rates of 5.3–6.0 rad/s occur (random policy, constant push). The conditions under which 2.93 holds are: no applied force, cart held still, start at rest upright, stop at 45°, g ≈ 9.8, continuous time. Even unforced, letting the cart move gives 2.986–2.989, and the platform's own τ = 0.02 Euler integration gives 3.10–3.13. So 2.93 is the idealized cart-fixed, continuous-time value.
2. **1.97 could not be reconstructed.** Every analytic candidate I tried failed (§2.2), and the repo holds no source. Measured max \|ẋ\| is 3.3–4.6 (random) or 9.4–10.7 (push-toward-lean). The p99 under random actions (2.0–2.2) is the only measured value near 1.97. That may be a coincidence.
3. **The angle term in the 0.186 computation drops ∂f/∂θ.** It is a leftover from `7b4d5e90`, which removed the sigmoid derivative after the angle reward had become a cosine. The cosine's slope is at most 0.5, or 0.354 inside ±45°. Including it moves k_c from (0.186, 0.814) to (0.314, 0.686) under the same state-range convention.
4. **The 0.186 computation uses state-range normalization, not Eq. 15.** Under Eq. 15 with the same constants, k_c,angle = 0.208–0.271. This is the same convention issue as theory_check #1.
5. **The 0.039 / 0.961 gains (`08c56158`, in use until `7b4d5e90`) were computed for a p = 5 sigmoid angle reward but applied to the cosine angle reward.**
6. **The empirical k_c depends on the policy.** Under random actions, Eq. 15 gives k_c,angle ≈ 0.26, which agrees with analytic Eq. 15 (0.271). Under push-toward-lean it gives about 0.70, because the cart drifts at up to 10 m/s and the position reward then changes fastest. The two policies disagree on which term gets the larger gain.
7. Coincidence, not agreement: the reference formula fed with random-policy rates gives k_c,angle ≈ 0.20, near 0.186. That happens only because both measured maxima are about 2× the constants (5.48/2.93 = 1.87, 3.99/1.97 = 2.03), so their ratio is nearly preserved.

Nothing in `src/` was changed to "fix" these. The adapter reproduces the rewards. The choice of balancing convention stays Eq. 15, as in theory_check.md.
