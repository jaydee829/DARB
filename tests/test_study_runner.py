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


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """Probes and default runs shared by the variant tests; every stage before train-arms."""
    d = tmp_path_factory.mktemp("staged")
    study = run.load_study(write_cfg(d))
    run.cmd_probe_random(study)
    run.cmd_train_default(study)
    run.cmd_probe_trained(study)
    return d


def _study(d: Path, results: str, **over):
    cfg = write_cfg(d, results_dir=results, **over)
    return run.load_study(cfg)


def test_unset_arm_variant_blocks_arms_but_not_earlier_stages(staged):
    import pandas as pd

    study = _study(staged, "res_unset")
    run.cmd_weights(study)
    run.cmd_figures(study)  # no yardstick yet; the figure stage must not need evaluate
    spread = pd.read_csv(study.results / "kc_spread.csv")
    assert set(spread["variant"]) == set(run.VARIANTS)
    assert set(pd.read_csv(study.results / "weights.csv")["variant"]) == set(run.VARIANTS)
    arms = pd.read_csv(study.results / "arm_weights.csv")
    assert "darb" not in set(arms["arm"])
    for stage in (run.cmd_train_arms, run.cmd_evaluate):
        with pytest.raises(run.ArmVariantNotChosenError, match="arm_variant"):
            stage(study)
    assert not study.run_dir("Hopper-v5", "equal", 0).exists()


def test_invalid_arm_variant_rejected(staged):
    with pytest.raises(ValueError, match="arm_variant"):
        run.cmd_weights(_study(staged, "res_bad", arm_variant="nope"))


def test_chosen_variant_writes_darb_arm_rows_and_enters_fingerprint(staged):
    import pandas as pd

    a = _study(staged, "res_a", arm_variant="all_steps")
    b = _study(staged, "res_b", arm_variant="exclude_sparse_event_steps")
    run.cmd_weights(a)
    arms = pd.read_csv(a.results / "arm_weights.csv")
    assert set(arms.query("arm == 'darb'")["variant"]) == {"all_steps"}
    w = {"forward": 1.0, "ctrl": 2.0}
    fa = run.run_settings(a, "Hopper-v5", "darb", 0, w, "all_steps")
    fb = run.run_settings(b, "Hopper-v5", "darb", 0, w, "exclude_sparse_event_steps")
    assert fa != fb and fa["arm_variant"] == "all_steps"


def test_weights_tables_reach_disk_even_if_darb_arm_raises(staged, monkeypatch):
    study = _study(staged, "res_degenerate", arm_variant="all_steps")

    def boom(*a, **k):
        raise ValueError("degenerate DARB arm")

    monkeypatch.setattr(run, "darb_arm_weights", boom)
    with pytest.raises(ValueError, match="degenerate"):
        run.cmd_weights(study)
    for name in ("weights", "kc_spread", "gradient_stats"):
        assert (study.results / f"{name}.csv").is_file()
