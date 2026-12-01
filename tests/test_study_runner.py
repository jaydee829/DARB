"""Fast tests of the env-selection runner's reuse rules (tiny probes and 2048-step training)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

RUN = Path(__file__).resolve().parents[1] / "studies" / "env_selection" / "run.py"


def _module():
    spec = importlib.util.spec_from_file_location("env_selection_run", RUN)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


run = _module()


def write_cfg(tmp_path: Path, **over) -> Path:
    cfg = {
        "data_dir": "data",
        "results_dir": "results",
        "jobs": 1,
        "families": {"mujoco": {"package": "gymnasium", "tasks": {"Hopper-v5": {}}}},
        "probe_seeds": [0],
        "probe_steps": 200,
        "train_seeds": [0],
        "train_timesteps": 2048,
        "n_envs": 1,
        "stats": ["max"],
        "arm_stat": "max",
        "half_life": 100,
        "bootstrap_resamples": 20,
        "bootstrap_seed": 0,
        "eval_episodes": 1,
        "eval_seed": 1000,
        **over,
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_changed_probe_steps_refuses_stale_probe(tmp_path):
    run.cmd_probe_random(run.load_study(write_cfg(tmp_path)))
    run.cmd_probe_random(run.load_study(write_cfg(tmp_path)))  # same settings: reused silently
    with pytest.raises(run.StaleArtifactError, match="n_steps"):
        run.cmd_probe_random(run.load_study(write_cfg(tmp_path, probe_steps=300)))


def test_changed_env_kwargs_refuses_stale_probe(tmp_path):
    run.cmd_probe_random(run.load_study(write_cfg(tmp_path)))
    fams = {"mujoco": {"package": "gymnasium", "tasks": {"Hopper-v5": {"env_kwargs": {"ctrl_cost_weight": 0.5}}}}}
    with pytest.raises(run.StaleArtifactError, match="env_kwargs"):
        run.cmd_probe_random(run.load_study(write_cfg(tmp_path, families=fams)))


def test_probe_without_settings_sidecar_is_refused(tmp_path):
    study = run.load_study(write_cfg(tmp_path))
    run.cmd_probe_random(study)
    run.settings_path(study.probe_path("Hopper-v5", "random", 0)).unlink()
    with pytest.raises(run.StaleArtifactError, match="no settings"):
        run.cmd_probe_random(study)


def test_changed_ppo_kwargs_refuses_stale_run_and_run_json_has_provenance(tmp_path):
    study = run.load_study(write_cfg(tmp_path))
    run.cmd_train_default(study)
    info = json.loads((study.run_dir("Hopper-v5", "default", 0) / "run.json").read_text())
    assert len(info["git_sha"]) == 40 and len(info["config_sha256"]) == 64 and info["settings"]["arm"] == "default"
    fams = {"mujoco": {"package": "gymnasium", "tasks": {"Hopper-v5": {"ppo_kwargs": {"learning_rate": 1e-3}}}}}
    with pytest.raises(run.StaleArtifactError, match="ppo_kwargs"):
        run.cmd_train_default(run.load_study(write_cfg(tmp_path, families=fams)))


def test_trained_probe_refused_when_its_policy_run_changes(tmp_path):
    study = run.load_study(write_cfg(tmp_path))
    run.cmd_train_default(study)
    run.cmd_probe_trained(study)
    # Simulate the default run being regenerated with other settings after the probe was taken.
    info_path = study.run_dir("Hopper-v5", "default", 0) / "run.json"
    info = json.loads(info_path.read_text())
    info["settings"]["steps"] = 4096
    info_path.write_text(json.dumps(info))
    with pytest.raises(run.StaleArtifactError):
        run.cmd_probe_trained(study)


def test_probe_seeds_must_be_a_multiple_of_train_seeds(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        run.load_study(write_cfg(tmp_path, probe_seeds=[0, 1, 2], train_seeds=[0, 1]))


def test_longest_jobs_queued_first():
    jobs = [{"id": "a", "cost": 1.0}, {"id": "b", "cost": 30.0}, {"id": "c", "cost": 5.0}]
    assert [j["id"] for j in run.longest_first(jobs, lambda j: j["cost"])] == ["b", "c", "a"]
