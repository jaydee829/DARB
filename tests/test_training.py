import json
import platform

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from darb.training import component_env, dense_names, evaluate_yardstick, load_policy, make_env, train_ppo

HIGHWAY = {"config": {"normalize_reward": False}}


def manual_default_return(run, env_id, n_episodes, seed):
    """Un-wrapped env, raw env reward, loaded policy: what the yardstick must equal."""
    env = gym.make(env_id)
    policy = load_policy(run, deterministic=True)
    total = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            ret += float(r)
            done = term or trunc
        total.append(ret)
    return float(np.mean(total))


@pytest.fixture(scope="module")
def hopper_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    return train_ppo("Hopper-v5", {"forward": 5.0, "ctrl": 5.0}, seed=0, total_timesteps=2048, out_dir=out)


def test_yardstick_ignores_reweighting_and_normalization(hopper_run):
    y = evaluate_yardstick(hopper_run, "Hopper-v5", n_episodes=2, seed=0)
    assert y["mean"] == pytest.approx(manual_default_return(hopper_run, "Hopper-v5", n_episodes=2, seed=0))
    assert set(y) >= {"mean", "std", "n_episodes"}


def test_train_ppo_saves_artifacts(hopper_run):
    import json

    assert (hopper_run / "model.zip").is_file() and (hopper_run / "vecnormalize.pkl").is_file()
    info = json.loads((hopper_run / "run.json").read_text())
    assert len(info["git_sha"]) == 40 and info["weights"] == {"forward": 5.0, "ctrl": 5.0}
    assert info["python"] == platform.python_version() and isinstance(info["git_dirty"], bool)
    assert info["versions"]["stable-baselines3"] and info["versions"]["gymnasium"]


def test_load_policy_applies_saved_obs_normalization(hopper_run):
    import pickle

    from stable_baselines3 import PPO

    model = PPO.load(hopper_run / "model.zip", device="cpu")
    with open(hopper_run / "vecnormalize.pkl", "rb") as fh:
        vn = pickle.load(fh)
    assert not np.allclose(vn.obs_rms.mean, 0.0)  # normalization stats were actually learned
    obs = np.random.default_rng(0).normal(size=11).astype(np.float32)
    expected, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
    np.testing.assert_allclose(load_policy(hopper_run, deterministic=True)(obs), expected)


def test_train_ppo_is_deterministic(tmp_path, hopper_run):
    again = train_ppo("Hopper-v5", {"forward": 5.0, "ctrl": 5.0}, seed=0, total_timesteps=2048, out_dir=tmp_path)
    from stable_baselines3 import PPO

    a = PPO.load(hopper_run / "model.zip", device="cpu").policy.state_dict()
    b = PPO.load(again / "model.zip", device="cpu").policy.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_make_env_reweights_dense_and_keeps_sparse_default():
    # healthy_reward=3.0 so a sparse weight reset to 1.0 would change the reward.
    base = make_env("Hopper-v5", healthy_reward=3.0)
    rew = make_env("Hopper-v5", {"forward": 1.0, "ctrl": 1.0}, healthy_reward=3.0)
    base.reset(seed=0)
    rew.reset(seed=0)
    a = np.full(3, 0.5, dtype=np.float32)
    _, _, _, _, info = base.step(a)
    _, r, _, _, _ = rew.step(a)
    f = info["darb_components"]
    assert r == pytest.approx(f["forward"] + f["ctrl"] + 3.0 * f["survive"])


def test_make_env_highway_has_gate_and_components():
    env = make_env("highway-fast-v0", **HIGHWAY)
    assert dense_names(env) == ["right_lane", "high_speed"]
    env.reset(seed=0)
    _, _, _, _, info = env.step(1)
    assert "darb_gate" in info and set(info["darb_components"]) == {"collision", "right_lane", "high_speed"}


def test_make_env_passes_env_kwargs_to_specs():
    env = make_env("Hopper-v5", ctrl_cost_weight=0.5)
    assert next(s for s in component_env(env).specs if s.name == "ctrl").weight == 0.5


def test_stochastic_probe_policy_is_seeded_and_reproducible(hopper_run):
    from darb.probes.gradient import collect

    def probe(seed):
        return collect(
            component_env(make_env("Hopper-v5")), 300, seed, load_policy(hopper_run, deterministic=False, seed=seed)
        ).f

    a, b = probe(3), probe(3)
    np.testing.assert_array_equal(a, b)
    det = collect(component_env(make_env("Hopper-v5")), 300, 3, load_policy(hopper_run, deterministic=True)).f
    assert not np.array_equal(a, det)  # it really samples


def test_train_ppo_records_wall_time(hopper_run):
    import json

    assert json.loads((hopper_run / "run.json").read_text())["wall_time_s"] > 0


def test_policy_activation_given_by_name(tmp_path):
    from torch import nn

    from darb.training import resolve_ppo_kwargs

    kwargs = {"n_steps": 512, "policy_kwargs": {"activation_fn": "ReLU", "log_std_init": -2}}
    resolved = resolve_ppo_kwargs(kwargs)
    assert resolved["policy_kwargs"]["activation_fn"] is nn.ReLU
    assert kwargs["policy_kwargs"]["activation_fn"] == "ReLU"  # the stored settings stay JSON
    with pytest.raises(ValueError, match="Relu"):
        resolve_ppo_kwargs({"policy_kwargs": {"activation_fn": "Relu"}})
    for bad in ("Linear", "MultiheadAttention", "Threshold"):
        with pytest.raises(ValueError, match=bad):
            resolve_ppo_kwargs({"policy_kwargs": {"activation_fn": bad}})
    out = train_ppo(
        "Hopper-v5", None, seed=0, total_timesteps=64, out_dir=tmp_path, n_envs=1,
        ppo_kwargs={"n_steps": 64, "batch_size": 32, "policy_kwargs": {"activation_fn": "ReLU", "log_std_init": -2}},
    )  # fmt: skip
    model = PPO.load(out / "model.zip", device="cpu")
    assert model.policy.activation_fn is nn.ReLU
    assert float(model.policy.log_std.detach()[0]) == pytest.approx(-2, abs=0.1)
    assert json.loads((out / "run.json").read_text())["ppo_kwargs"]["policy_kwargs"]["activation_fn"] == "ReLU"
