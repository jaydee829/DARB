# PPO hyperparameters and their provenance

Every training setting for the stage-2 MuJoCo experiments (default and DARB arms alike), where each value comes
from, and the evidence that the set reproduces published performance. Decided by the author on 2026-12-08/09
(ADR-019); the live values are in `studies/stage2_zoo_check/config.yaml`, `studies/stage2_pilot/config.yaml` and
`studies/stage2_baseline/config.yaml` (identical per task).

## Sources

- **RL Zoo** (rl-baselines3-zoo), the one source for the PPO settings:
  - Settings: `hyperparams/ppo.yml` at commit `eec15dc22e1ec7167064aae0c1218eefccaf0ff4`
    (https://github.com/DLR-RM/rl-baselines3-zoo/blob/eec15dc22e1ec7167064aae0c1218eefccaf0ff4/hyperparams/ppo.yml).
    The file was identical to `master` when fetched on 2026-12-08.
  - Published scores: `benchmark.md` at commit `61a0d1349fa98ff3ee371c70cb4f1f45ec29f5b0`. These scores are on
    the v3 envs at 1M steps, from one trained agent evaluated deterministically. The ± is the spread over that
    agent's evaluation episodes, not over seeds.
  - The `-v4` entries are the v3 entries renamed, with no values changed, in commit `8cecab4297` ("upgrade to
    MuJoCo v4 envs", 2024-01-16).
  - Environment and normalization rules are from `rl_zoo3/exp_manager.py` at `eec15dc`:
    - `n_envs` defaults to 1 (line 446).
    - `normalize: true` wraps the env in `VecNormalize` with the hyperparameters' `gamma` when set (lines 437-438).
    - Evaluation is deterministic for MuJoCo (line 184).
- **Stable-Baselines3 2.9.2 defaults**, for every setting an RL Zoo entry leaves unset. These were read from the
  installed `PPO.__init__`, `ActorCriticPolicy.__init__` and `VecNormalize.__init__` signatures. The default network
  is `pi [64, 64], vf [64, 64]` (`stable_baselines3/common/policies.py`).

## Which RL Zoo entry each task uses

| Task (ours) | RL Zoo entry | Line in `ppo.yml` at `eec15dc` | Tuned? |
|---|---|---|---|
| Hopper-v5 | `Hopper-v4: <<: *mujoco-defaults` (commented out in the file) | 398-399 | No (SB3 defaults) |
| Walker2d-v5 | `Walker2d-v4` | 573-587 | Yes |
| HalfCheetah-v5 | `HalfCheetah-v4` | 421-441 | Yes |
| Ant-v5 | `Ant-v4: &mujoco-defaults` | 393-396 | No (SB3 defaults) |

Hopper does not use RL Zoo's tuned `Hopper-v4` entry (lines 459-479). With it, the policy stood still in 7 of 7
seeds and scored about 1,000:
- 3 seeds in our pipeline on v5;
- 2 seeds of plain SB3 on v5 and 2 on v4.

Those policies ran the full 1,000 steps, moved less than 0.2 m, and their return was the survival bonus alone. The
author switched Hopper to the untuned entry on 2026-12-09. RL Zoo's own file lists that entry for Hopper, so every
task still takes its settings from that one file.

## PPO settings per task

(Z) means the value is set by the task's RL Zoo entry. (D) means it is the SB3 2.9.2 default, which applies because
the entry leaves it unset.

| Setting | Hopper-v5 | Walker2d-v5 | HalfCheetah-v5 | Ant-v5 |
|---|---|---|---|---|
| `learning_rate` | 0.0003 (D) | 5.05041e-05 (Z) | 2.0633e-05 (Z) | 0.0003 (D) |
| `n_steps` | 2048 (D) | 512 (Z) | 512 (Z) | 2048 (D) |
| `batch_size` | 64 (D) | 32 (Z) | 64 (Z) | 64 (D) |
| `n_epochs` | 10 (D) | 20 (Z) | 20 (Z) | 10 (D) |
| `gamma` | 0.99 (D) | 0.99 (Z) | 0.98 (Z) | 0.99 (D) |
| `gae_lambda` | 0.95 (D) | 0.95 (Z) | 0.92 (Z) | 0.95 (D) |
| `clip_range` | 0.2 (D) | 0.1 (Z) | 0.1 (Z) | 0.2 (D) |
| `ent_coef` | 0.0 (D) | 0.000585045 (Z) | 0.000401762 (Z) | 0.0 (D) |
| `vf_coef` | 0.5 (D) | 0.871923 (Z) | 0.58096 (Z) | 0.5 (D) |
| `max_grad_norm` | 0.5 (D) | 1 (Z) | 0.8 (Z) | 0.5 (D) |
| `policy_kwargs.net_arch` | pi [64, 64], vf [64, 64] (D) | pi [64, 64], vf [64, 64] (D) | pi [256, 256], vf [256, 256] (Z) | pi [64, 64], vf [64, 64] (D) |
| `policy_kwargs.activation_fn` | Tanh (D) | Tanh (D) | ReLU (Z) | Tanh (D) |
| `policy_kwargs.log_std_init` | 0.0 (D) | 0.0 (D) | -2 (Z) | 0.0 (D) |
| `policy_kwargs.ortho_init` | True (D) | True (D) | False (Z) | True (D) |

The remaining PPO settings are SB3 defaults on every task, because no RL Zoo entry sets them:
- `clip_range_vf` None, `normalize_advantage` True, `target_kl` None, `use_sde` False;
- `full_std` True, `share_features_extractor` True, `FlattenExtractor`;
- Adam with its default settings.

Learning rates and clip ranges are constant, as in RL Zoo's entries; none uses a schedule.

`tests/test_stage2_configs.py::test_zoo_check_settings_match_documented_provenance` pins these values and the env
settings. They were also checked against `ppo.yml` by script on 2026-12-08, and the code review of d1c42c0 checked
them again.

## Environment and normalization (same on every task)

| Setting | Value | Source |
|---|---|---|
| Env version | Gymnasium MuJoCo v5 (gymnasium 1.4.0, mujoco 4.1.0) | ADR-002; RL Zoo used v3 (see "Differences") |
| `n_envs` | 1 (`DummyVecEnv`) | RL Zoo `exp_manager.py` default; no entry overrides it |
| `VecNormalize` | `norm_obs` True, `norm_reward` True, `clip_obs` 10, `clip_reward` 10, `epsilon` 1e-8, `gamma` = the task's PPO `gamma` | RL Zoo `normalize: true` and `exp_manager.py` 437-438; the rest are SB3 defaults |
| Ant-v5 `include_cfrc_ext_in_observation` | False (27-dim observation, as in v4) | Author, 2026-12-08; see "Differences" |
| Other env kwargs | Gymnasium v5 defaults | — |
| Device and threads | CPU, 1 torch thread per job | Ours (does not change the results) |

## Settings that are ours, not RL Zoo's

- **Training length:** 1,024,000 steps, which is 25 eval intervals of 40,960. RL Zoo trains 1e6, which is not a
  whole number of rollouts here. We compare against two of our points:
  - the 983,040-step eval point, 5 episodes;
  - the final score at 1,024,000 steps, 30 episodes.

  The stage-2 pilot and baseline set their own budgets.
- **Evaluation:** the deterministic policy on fixed episode seeds, every 40,960 steps, 5 episodes per point, and 30
  episodes at the end (ADR-018). It uses the training `VecNormalize` observation statistics and the env's own
  reward.
- **Seeds:** the reproduction check uses 200-202, the pilot 100-102, and the baseline 0-14 (ADR-011).

## Differences from RL Zoo's benchmark setup

- **v5 instead of v3.** Gymnasium's v5 change notes:
  - HalfCheetah: no model or reward change.
  - Hopper and Walker2d: the survival bonus is no longer paid on the step where the agent falls.
  - Walker2d also gives the right foot the left foot's friction (1.9 instead of 0.9).
  - Ant: the contact cost is always in the reward, and `cfrc_ext` (contact forces) joins the observation by default.
- **Ant's observation.** In v3 the `cfrc_ext` inputs were zeros under mujoco-py 2.x, so the published Ant score
  had 27 informative inputs. With v5's default 105-dim observation, plain SB3 scored 259
  (`studies/stage2_repro/`). We therefore set `include_cfrc_ext_in_observation: false`. The contact cost stays in
  the reward, so Ant keeps its contact component for DARB.
- **Hopper's entry.** We use the untuned entry instead of the tuned one (see "Which RL Zoo entry each task uses").

## Evidence: published scores reproduce

| Task | Our pipeline, final at 1.024M (seeds 200 / 201 / 202) | Plain SB3, seed 0, 1M (`studies/stage2_repro/`) | RL Zoo (v3, 1M) |
|---|---|---|---|
| Hopper-v5, untuned entry | 1,866 / 3,432 / 1,643 (983,040-step point: 3,224 / 3,429 / 2,050) | — | 2,410 ± 10 |
| Hopper-v5, tuned entry (rejected) | 982 / 1,000 / 69 | 1,008, 998 (v4: 1,004, 987), seeds 0-1 | — |
| Walker2d-v5 | 3,109 / 4,554 / 1,796 | — | 3,479 ± 822 |
| HalfCheetah-v5 | 4,825 / 6,166 / 5,505 | 6,754 | 5,819 ± 664 |
| Ant-v5, 27-dim observation | 747 / 2,780 / 1,731 | 1,172 (v4: 1,671; 105-dim v5: 259) | 1,327 ± 452 |

Superseded: the 2026-12-07/08 pilot (`studies/stage2_pilot/`) used SB3 defaults with `n_envs` 4 and Ant's 105-dim
observation. Under those settings Ant never beat standing still, and HalfCheetah's default arm stalled near 2,200.
