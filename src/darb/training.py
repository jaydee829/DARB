"""SB3 PPO training and evaluation on component-reporting environments.

Every arm trains under ``VecNormalize(norm_obs=True, norm_reward=True)`` so arms differ only in weight ratios. The
yardstick is always measured on an un-reweighted env with the raw env reward, never the training reward.
"""

from __future__ import annotations

import importlib
import json
import pickle
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from darb.adapters import prepare_env
from darb.components import ComponentRewardWrapper, ReweightWrapper
from darb.provenance import git_state, package_versions

# Env ids registered by importing a third-party package rather than by gymnasium itself.
_ENV_MODULES = {"highway": "highway_env"}

RUN_INFO = "run.json"


def _ensure_registered(env_id: str) -> None:
    if env_id in gym.registry:
        return
    for prefix, module in _ENV_MODULES.items():
        if env_id.startswith(prefix):
            importlib.import_module(module)


def make_env(env_id: str, weights: Mapping[str, float] | None = None, **env_kwargs: Any) -> gym.Env:
    """Builds a component-reporting env, optionally reweighted.

    Args:
        env_id: Gymnasium env id with a registered DARB adapter.
        weights: New dense-component weights; the env's own reward is kept when None.
        **env_kwargs: Passed to ``gym.make`` (e.g. ``config={"normalize_reward": False}`` for highway-env).

    Returns:
        ``ComponentRewardWrapper`` (with the family pre-wrapper and gate applied), wrapped in ``ReweightWrapper``
        when ``weights`` is given.
    """
    _ensure_registered(env_id)
    env: gym.Env = ComponentRewardWrapper(prepare_env(gym.make(env_id, **env_kwargs)))
    if weights is not None:
        env = ReweightWrapper(env, weights)  # type: ignore[arg-type]
    return env


def component_env(env: gym.Env) -> ComponentRewardWrapper:
    """Returns the ``ComponentRewardWrapper`` inside ``env``.

    Raises:
        ValueError: If there is none.
    """
    e: Any = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, ComponentRewardWrapper):
            return e
        e = e.env
    raise ValueError("env has no ComponentRewardWrapper")


def dense_names(env: gym.Env) -> list[str]:
    """Names of the dense components of ``env``, in spec order (the set DARB balances)."""
    return [s.name for s in component_env(env).specs if s.kind == "dense"]


# Elementwise activations that build with no arguments, as SB3's MLP builder requires.
_ACTIVATIONS = frozenset(
    {"ReLU", "Tanh", "ELU", "GELU", "LeakyReLU", "SiLU", "Sigmoid", "Softplus", "SELU", "CELU", "Mish", "Hardswish"}
)


def resolve_ppo_kwargs(ppo_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Returns ``ppo_kwargs`` ready for ``PPO``, with ``policy_kwargs.activation_fn`` given by torch.nn class name.

    Configs and ``run.json`` hold settings as JSON, so the activation is named (e.g. ``"ReLU"``, as in RL Zoo's
    ``nn.ReLU``) and only turned into the class here; the input is not modified.

    Raises:
        ValueError: If the name is not one of the supported torch.nn activations.
    """
    out = dict(ppo_kwargs)
    policy = dict(out.get("policy_kwargs") or {})
    name = policy.get("activation_fn")
    if isinstance(name, str):
        if name not in _ACTIVATIONS:
            raise ValueError(f"activation_fn {name!r} is not a torch.nn activation")
        policy["activation_fn"] = getattr(torch.nn, name)
        out["policy_kwargs"] = policy
    return out


def build_model(
    env_id: str,
    weights: Mapping[str, float] | None,
    seed: int,
    n_envs: int,
    env_kwargs: Mapping[str, Any],
    ppo_kwargs: Mapping[str, Any],
) -> PPO:
    """Builds the PPO model and its ``VecNormalize``-wrapped training env, as ``train_ppo`` trains them.

    Args:
        env_id: Gymnasium env id.
        weights: Dense-component weights for the training reward; the env default when None.
        seed: Seeds SB3 (python, numpy, torch, action spaces) and the env resets.
        n_envs: Number of environments in the ``DummyVecEnv``.
        env_kwargs: Passed to ``gym.make``.
        ppo_kwargs: ``PPO`` keyword arguments, see ``train_ppo``.

    Returns:
        The untrained model; ``get_vec_normalize_env()`` gives its env.
    """
    w = dict(weights) if weights is not None else None
    venv = DummyVecEnv([lambda: make_env(env_id, w, **env_kwargs) for _ in range(n_envs)])
    # Reward normalization discounts with the same gamma as the learner, else its return scale is off.
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=ppo_kwargs.get("gamma", 0.99))
    return PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **resolve_ppo_kwargs(ppo_kwargs))


def train_ppo(
    env_id: str,
    weights: Mapping[str, float] | None,
    seed: int,
    total_timesteps: int,
    out_dir: Path,
    n_envs: int = 4,
    env_kwargs: Mapping[str, Any] | None = None,
    ppo_kwargs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    callbacks: Sequence[BaseCallback] | None = None,
    sb3_logger: Logger | None = None,
) -> Path:
    """Trains PPO under ``VecNormalize`` and saves the model and normalization stats.

    Args:
        env_id: Gymnasium env id.
        weights: Dense-component weights for the training reward; the env default when None.
        seed: Seeds SB3 (python, numpy, torch, action spaces) and the env resets.
        total_timesteps: Training budget in env steps (summed over the vectorized envs).
        out_dir: Directory for ``model.zip``, ``vecnormalize.pkl`` and ``run.json``.
        n_envs: Number of environments in the ``DummyVecEnv``.
        env_kwargs: Passed to ``gym.make``; recorded so the yardstick env matches.
        ppo_kwargs: Extra ``PPO`` keyword arguments (hyperparameters). ``gamma`` is also used by VecNormalize;
            ``policy_kwargs.activation_fn`` may be a torch.nn class name (see ``resolve_ppo_kwargs``), and
            ``run.json`` keeps the name.
        metadata: Extra JSON-serializable entries for ``run.json`` (e.g. a settings fingerprint, config hash).
        callbacks: SB3 callbacks passed to ``learn`` (e.g. the passive gradient tracker).
        sb3_logger: Replaces SB3's default logger (e.g. ``sb3_mlflow_logger()``) when given.

    Returns:
        ``out_dir``; ``run.json`` records ``wall_time_s``, the wall time of ``model.learn``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(env_kwargs or {})
    ppo_kwargs = dict(ppo_kwargs or {})
    w = dict(weights) if weights is not None else None
    model = build_model(env_id, w, seed, n_envs, env_kwargs, ppo_kwargs)
    venv = model.get_vec_normalize_env()
    assert venv is not None
    if sb3_logger is not None:
        model.set_logger(sb3_logger)
    start = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=CallbackList(list(callbacks)) if callbacks else None)
    wall_time_s = time.perf_counter() - start
    model.save(out_dir / "model.zip")
    venv.save(str(out_dir / "vecnormalize.pkl"))
    sha, dirty = git_state()
    info = {
        "env_id": env_id,
        "weights": w,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "wall_time_s": wall_time_s,
        "env_kwargs": env_kwargs,
        "ppo_kwargs": ppo_kwargs,
        "git_sha": sha,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "versions": package_versions(),
        **dict(metadata or {}),
    }
    (out_dir / RUN_INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    venv.close()
    return out_dir


def load_policy(run_dir: Path, deterministic: bool, seed: int | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """Loads a trained policy as an obs-to-action function.

    Args:
        run_dir: Directory written by ``train_ppo``.
        deterministic: Use the distribution's mode (evaluation) rather than sampling (probing the action
            distribution that training explores).
        seed: Seeds SB3's RNGs (torch included) so sampled actions are reproducible. Recommended when
            ``deterministic`` is False.

    Returns:
        A function of one raw (unnormalized) observation that applies the saved obs normalization first.
    """
    run_dir = Path(run_dir)
    model = PPO.load(run_dir / "model.zip", device="cpu")
    if seed is not None:
        model.set_random_seed(seed)
    with open(run_dir / "vecnormalize.pkl", "rb") as fh:
        norm: VecNormalize = pickle.load(fh)
    norm.training = False

    def policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(norm.normalize_obs(np.asarray(obs)), deterministic=deterministic)  # type: ignore[arg-type]
        return action

    return policy


def evaluate_yardstick(
    run_dir: Path,
    env_id: str,
    n_episodes: int,
    seed: int,
    env_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Scores a trained policy by the env's raw, default-weighted episode return.

    The env is built without ``ReweightWrapper`` or ``VecNormalize``, so neither the arm's weights nor reward
    normalization can leak into the score.

    Args:
        run_dir: Directory written by ``train_ppo``.
        env_id: Gymnasium env id.
        n_episodes: Episodes to average; episode ``i`` is reset with ``seed + i``.
        seed: Base reset seed.
        env_kwargs: ``gym.make`` kwargs; read from the run's ``run.json`` when None.

    Returns:
        ``mean`` and ``std`` (population) of the episode return, and ``n_episodes``.
    """
    run_dir = Path(run_dir)
    if env_kwargs is None:
        info_path = run_dir / RUN_INFO
        env_kwargs = json.loads(info_path.read_text())["env_kwargs"] if info_path.exists() else {}
    env = make_env(env_id, **dict(env_kwargs))
    policy = load_policy(run_dir, deterministic=True)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        ret, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs))
            ret += float(reward)
            done = terminated or truncated
        returns.append(ret)
    env.close()
    return {"mean": float(np.mean(returns)), "std": float(np.std(returns)), "n_episodes": float(n_episodes)}
