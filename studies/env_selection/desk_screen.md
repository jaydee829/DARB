# Phase A desk screen (2026-12-01)

Goal: pick 2-3 environment families for the Phase B probes. A finalist must give DARB several
separable reward components with differing controllability, ideally hand-tuned default weights, and
dynamics whose max gradients are analytically intractable. Task 7 must also be able to build a
component adapter for it.

Evidence: PyPI JSON (versions and requirements as of 2026-12-01) and throwaway `uv run --with <pkg>`
runs of one env step, with no change to the project. "Observed" below means seen in those runs. The
literature-recognition column is a judgement from the author's knowledge, not a measured quantity.

## Criteria table

| Family | License | Last release / Gymnasium | Footprint | Components separable? | Components (dense / sparse / terminal) | Hand-tuned default weights? | Max gradient intractable? | Recognition | Probe cost (8 CPU, est.) |
|---|---|---|---|---|---|---|---|---|---|
| **Gymnasium MuJoCo v5** | MIT | gymnasium 1.4.0 (2026-10-05); installed here | mujoco 4.1 wheel, small | Yes, `info` keys; observed on Hopper (3 keys), Ant (4 keys) | Dense: forward, ctrl, contact (Ant, Humanoid). Lone sparse: survive (constant per step). Terminal: falling | Yes, constructor kwargs (`forward_reward_weight`, `ctrl_cost_weight`, ...) | Yes, contact dynamics, no closed form | Highest (default RL benchmark) | Cheap; thousands of steps/s per core |
| **highway-env** | MIT | 1.12.2 (2026-12-01); gymnasium>=1.0.0a2 | pygame-ce, matplotlib, pandas; light | Yes, `info["rewards"]` dict observed (collision, right_lane, high_speed, on_road) | Unweighted terms bounded in [0,1]: right_lane, high_speed (dense); collision (lone sparse, also terminal); on_road is a multiplicative gate | Yes, config weights (collision -1, right_lane 0.1, high_speed 0.4, speed range [20, 30]); the scalar is an affine-normalized, on_road-gated sum, not a plain weighted sum (see below) | Yes, stochastic traffic, discrete meta-actions on a kinematic model | High (widely used, MORL variant exists) | Moderate; `highway-fast-v0` is the cheap variant; DQN/PPO on CPU |
| MO-Gymnasium | MIT | 1.3.3 (2026-11-25); python>=3.11 | pygame-ce; light | Yes, native vector reward; observed `mo-hopper-v5` 3-D, `mo-ant-v5` 3-D, `mo-highway-v0` 3-D | Observed: Hopper vector (not the `info` keys), Ant includes survive in obj 0 | No single scalar weighting is the default (MORL: weights are the user's choice), so implied-priority analysis does not apply | Same dynamics as MuJoCo/highway | High in MORL | Same as the wrapped env |
| DeepMind Control via Shimmy | Apache-2.0 (dm-control); shimmy license field is empty on PyPI | dm-control 1.0.53 (2026-12-01); shimmy 2.1.0 (2026-12-01) | glfw, labmaze, lxml, protobuf, dm-env; heavy | No. No. Observed scalar reward only (hopper-hop); `info` has just discount/step_type, no component keys | Observed only a scalar; many DM Control rewards are compositions of bounded tolerance terms (e.g. via products), so an additive decomposition is not generally available | No; no `k_gym` to speak of | Yes | High | Cheap; reconstruction from state would be bespoke per task |
| Gymnasium-Robotics | MIT | 1.4.2 (2026-01-02) | mujoco, PettingZoo, Jinja2; medium | Observed: `FetchReachDense` import failed under the throwaway env (mujoco 4.1 joint-type assertion), so unverified | One distance term (dense variant) or one sparse success term | Not applicable (single term) | Yes | High | Moderate |
| Meta-World | MIT | 3.1.2 (2026-11-30); python>=3.11, pins mujoco==3.3.0 | scipy, imageio; conflicts with the installed mujoco 4.1 | Partial. Observed `info` has `grasp_reward`, `in_place_reward`, `near_object`, but the scalar reward is a staged composition, not their weighted sum, and the reward is on a 0-10 scale | Dense, gated/multiplicative, plus sparse `success` flag | Hand-designed but not as additive weights | Yes | High (multi-task RL) | Moderate; must pin mujoco 3.3.0 |

SB3: stable-baselines3 2.9.2 (2026-10-26), MIT, requires gymnasium>=0.29.1,<2.0 and torch>=2.8.

## Sparse-term treatment per candidate

- MuJoCo v5: `reward_survive` is a lone sparse term, excluded and left at its default weight in every arm. Terminal falling is not a reward term. No sparse pair exists, so nothing to balance among sparse terms.
- highway-env: `collision_reward` is a lone sparse term, so it is excluded. Even a sparse pair would not qualify, since collision couples steering angle and speed (see the spec). `on_road_reward` is a multiplicative gate in the scalar reward. Task 7 must record whether it stays out of the balance. Dense: right_lane and high_speed.
- MO-Gymnasium: inherits the wrapped env's terms.
- DM Control: no sparse terms, but components are not separable additively.
- Meta-World: `success` is sparse and alone, so it is excluded.
- Gymnasium-Robotics: single term; nothing to balance.

## Shortlist

1. **Gymnasium MuJoCo v5 (anchor).** Tasks: Hopper-v5, Walker2d-v5, HalfCheetah-v5, Ant-v5.
   - Components: read `info["reward_forward"]`, `["reward_ctrl"]`, `["reward_contact"]` (Ant), divided by the actual constructor weights to recover unweighted `f_i` (Task 3); check that the weighted sum equals the scalar reward.
   - Balanced set: forward and ctrl on Hopper, Walker2d and HalfCheetah; forward, ctrl and contact on Ant. `reward_survive` is excluded.
   - Package: already installed (`gymnasium[mujoco]`).
   - Rationale: it is the only candidate with hand-tuned weights, exposed components and intractable dynamics together, and it is the benchmark with the widest reach. Caveat: HalfCheetah has only two components (forward, ctrl). Ant's contact term is usually near zero, so Ant may add little. The probes will show this.
2. **highway-env.** Task: `highway-fast-v0` only (see merge-v0 below).
   - Verified scalar form (HighwayEnv._reward, highway-env 1.12.2, `normalize_reward=True` default): `reward = lmap(sum_i w_i f_i, [collision_reward, high_speed_reward + right_lane_reward], [0, 1]) * on_road_reward`, with w = collision -1, right_lane 0.1, high_speed 0.4, speed range [20, 30]. The unweighted terms f_i (from `info["rewards"]`) are bounded in [0,1]; the scalar is not, in general, a plain weighted sum.
   - Consequence for Task 7: the affine map is invertible, but on_road is a gate (0 zeroes the reward), so P1 must check `scalar == lmap(sum w f, ...) * on_road`, not `sum w f`. Recommended choice: build the env with `normalize_reward=False`, so the scalar is `sum w f * on_road`; this keeps the default weights `k_gym` = (-1, 0.1, 0.4) as the actual per-term multipliers (normalization only rescales all terms by one positive constant 1/(0.5+1) and shifts, which leaves ratios k_gym/k_c unchanged), and the yardstick is then defined on that same unnormalized return. The on_road gate stays out of the balance and is applied to every arm identically.
   - Balanced set: right_lane and high_speed (dense). collision is a lone sparse term, excluded and kept at its default weight.
   - Package to add: `highway-env` (1.12.2, MIT, light).
   - Rationale: the strongest contrast to MuJoCo: bounded, normalized unweighted components (the dissertation's own regime), discrete actions, stochastic traffic. Caveat: with only two dense terms and discrete actions, the probe may show near-uniform k_c, and right_lane is lane-quantized (a "max gradient" there is one lane change). Report this honestly.
   - merge-v0 dropped (verified in MergeEnv source): terms collision (-1), right_lane (0.1, lane index, 0/1), high_speed (0.2, not clipped), lane_change (-0.05, binary, action-triggered), merging_speed (-0.5, dense, unbounded, altruistic penalty on other vehicles); normalization range [collision + merging_speed, high_speed + right_lane]; no `normalize_reward` flag and no on_road gate. Sparse terms: collision and lane_change. Balancing them against each other is not meaningful: both are binary (max |Δf| = 1, range 1, so both get w = 1 whatever the dynamics), and lane_change is chosen by the action rather than driven by dynamics. So only the dense terms would be balanced, and merging_speed depends on other agents, which is a different problem. Not worth a second task.

Optional third (not selected): **MO-Gymnasium MuJoCo/highway.** It is the cheapest way to get separated components (native vector reward), but it is not weight-faithful to the v5 defaults (observed: mo-halfcheetah-v5 ctrl is -2.36 where info reward_ctrl is -0.236, so its scaling differs; mo-hopper-v5 uses different objectives), so it cannot serve the implied-priority analysis. Its highway variant duplicates highway-env. Keep it as a fallback adapter source if `info["rewards"]` proves unreliable.

## Rejected

- **DM Control (Shimmy):** the scalar reward comes with no components, only a scalar reward is exposed with no component keys (and many tasks compose tolerance terms multiplicatively), and there are no per-component weights to compare with. Components would have to be reconstructed per task from physics state. Rejected on adapter cost and on DARB fit.
- **Gymnasium-Robotics:** a single distance term or a single sparse term, so nothing to balance. Install check also failed under mujoco 4.1.
- **Meta-World:** pins mujoco==3.3.0, conflicting with the installed 4.1, and its staged reward is not an additive weighted sum, so weighted-sum identity (P1) cannot hold. Revisit later if desired.

## Sources

- Gymnasium MuJoCo v5: https://farama.org/Gymnasium-MuJoCo-v5_Environments
- MO-Gymnasium release notes: https://mo-gymnasium.farama.org/release_notes/
- PyPI JSON: https://pypi.org/pypi/gymnasium/json, /mo-gymnasium/, /shimmy/, /dm-control/, /gymnasium-robotics/, /highway-env/, /metaworld/, /stable-baselines3/, /mujoco/
- highway-env: https://github.com/Farama-Foundation/HighwayEnv
