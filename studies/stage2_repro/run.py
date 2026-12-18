"""Reproduces RL Zoo's published PPO MuJoCo scores with plain Stable-Baselines3, without any DARB code.

Diagnostic (author, 2026-12-08): the stage-2 pilot's default arm fell far short of RL Zoo's benchmark on Ant
(1,327 +/- 452 at 1M on Ant-v3) and HalfCheetah (5,819 +/- 664). Before more DARB work, this checks whether the
published numbers reproduce with the library alone, and on which env version, so a gap can be pinned on the env,
the hyperparameters or our pipeline. Hyperparameters are copied from rl-baselines3-zoo `hyperparams/ppo.yml`
(master, fetched 2026-12-08); RL Zoo's benchmark scores the deterministic policy after training.

Usage: uv run python studies/stage2_repro/run.py <variant> <seed>
"""

import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

# RL Zoo's tuned MuJoCo entries share these policy settings.
_ZOO_POLICY = {
    "log_std_init": -2,
    "ortho_init": False,
    "activation_fn": nn.ReLU,
    "net_arch": {"pi": [256, 256], "vf": [256, 256]},
}
_HALFCHEETAH = {
    "batch_size": 64, "n_steps": 512, "gamma": 0.98, "learning_rate": 2.0633e-05, "ent_coef": 0.000401762, "clip_range": 0.1,
    "n_epochs": 20, "gae_lambda": 0.92, "max_grad_norm": 0.8, "vf_coef": 0.58096, "policy_kwargs": _ZOO_POLICY,
}  # fmt: skip

_HOPPER = {
    "batch_size": 32, "n_steps": 512, "gamma": 0.999, "learning_rate": 9.80828e-05, "ent_coef": 0.00229519,
    "clip_range": 0.2, "n_epochs": 5, "gae_lambda": 0.99, "max_grad_norm": 0.7, "vf_coef": 0.835671,
    "policy_kwargs": _ZOO_POLICY,
}  # fmt: skip

# variant: (env id, env kwargs, PPO kwargs). RL Zoo's Ant entry is the untuned "mujoco-defaults" (SB3 defaults).
VARIANTS: dict[str, tuple[str, dict, dict]] = {
    "ant_v5_zoo": ("Ant-v5", {}, {}),
    "ant_v4_zoo": ("Ant-v4", {}, {}),
    "ant_v5_nocfrc_zoo": ("Ant-v5", {"include_cfrc_ext_in_observation": False}, {}),
    "halfcheetah_v5_zoo": ("HalfCheetah-v5", {}, _HALFCHEETAH),
    # Our pipeline's Hopper-v5 stayed near 1,000 (standing still) with these settings (studies/stage2_zoo_check/).
    "hopper_v5_zoo": ("Hopper-v5", {}, _HOPPER),
    "hopper_v4_zoo": ("Hopper-v4", {}, _HOPPER),
}
TOTAL_TIMESTEPS = 1_000_000
EVAL_FREQ = 50_000
EVAL_EPISODES = 10
FINAL_EPISODES = 30


def main(variant: str, seed: int) -> None:
    """Trains one variant and seed, then writes eval curve and final score under data/ and results/."""
    env_id, env_kwargs, ppo_kwargs = VARIANTS[variant]
    torch.set_num_threads(1)
    root = Path(__file__).parent
    out = root / "data" / variant / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    def make() -> gym.Env:
        return Monitor(gym.make(env_id, **env_kwargs))

    gamma = ppo_kwargs.get("gamma", 0.99)
    venv = VecNormalize(DummyVecEnv([make]), gamma=gamma)
    eval_env = VecNormalize(DummyVecEnv([make]), training=False, norm_reward=False, gamma=gamma)
    eval_env.seed(10_000 + seed)
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **ppo_kwargs)
    # EvalCallback syncs VecNormalize stats into eval_env before each evaluation.
    cb = EvalCallback(eval_env, n_eval_episodes=EVAL_EPISODES, eval_freq=EVAL_FREQ, log_path=str(out), verbose=0)
    t0 = time.time()
    model.learn(TOTAL_TIMESTEPS, callback=cb)
    wall = time.time() - t0
    eval_env.obs_rms = venv.obs_rms
    returns, lengths = evaluate_policy(model, eval_env, FINAL_EPISODES, deterministic=True, return_episode_rewards=True)
    curve = np.load(out / "evaluations.npz")
    result = {
        "variant": variant, "env_id": env_id, "env_kwargs": env_kwargs, "seed": seed,
        "total_timesteps": TOTAL_TIMESTEPS, "wall_time_s": wall,
        "final_mean": float(np.mean(returns)), "final_std": float(np.std(returns)),
        "final_mean_ep_len": float(np.mean(lengths)),
        "curve_steps": curve["timesteps"].tolist(), "curve_mean": curve["results"].mean(axis=1).round(1).tolist(),
    }  # fmt: skip
    res_dir = root / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / f"{variant}_seed{seed}.json").write_text(json.dumps(result, indent=1))
    print(variant, seed, f"final {result['final_mean']:.0f} +/- {result['final_std']:.0f}", f"{wall:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
