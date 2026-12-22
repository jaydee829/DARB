import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow.tracking import MlflowClient

from darb.callbacks import VALUE_DIAGNOSTICS
from darb.experiment import run_job
from darb.online import SCHEDULE_FILE, OnlineConfig
from darb.online_rule import DegenerateComponentError
from darb.tracking import tracking_uri

ROOT = Path(__file__).resolve().parents[1]
ANALYTIC_CSV = ROOT / "studies/analytic_gradients/results/analytic_bounds.csv"
SMOKE = ROOT / "studies/stage2_smoke"


@pytest.fixture
def store(tmp_path):
    """Throwaway MLflow store; restores the process-global tracking state afterwards."""
    previous = mlflow.get_tracking_uri()
    yield tmp_path / "mlflow"
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(previous)


def _job(tmp_path: Path, store: Path, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "env_id": "Hopper-v5",
        "arm": "default",
        "weights": None,
        "seed": 0,
        "total_timesteps": 256,
        "out_dir": str(tmp_path / "runs" / "seed0"),
        "experiment": "test",
        "n_envs": 2,
        "ppo_kwargs": {"n_steps": 64, "batch_size": 64},
        "env_kwargs": {},
        "tracker": {"half_life": 10_000, "analytic_csv": str(ANALYTIC_CSV)},
        "evaluation": {"eval_every": 128, "eval_episodes": 1},
        "config_path": None,
        "mlflow_root": str(store),
    }
    kwargs.update(overrides)
    return kwargs


def _only_run(store: Path):
    client = MlflowClient(tracking_uri=tracking_uri(store))
    exp = client.get_experiment_by_name("test")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    return client, runs[0]


def test_run_job_creates_mlflow_run_and_artifacts(tmp_path, store):
    out = Path(run_job(**_job(tmp_path, store)))

    client, run = _only_run(store)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "Hopper-v5/default/0"
    metrics = run.data.metrics
    assert "eval/mean_return" in metrics
    assert "tracker/consecutive/all/max/forward" in metrics
    assert any(k.startswith("train/") for k in metrics)
    tags = run.data.tags
    assert tags["git_sha"]
    assert tags["run_dir"] == str(out)
    assert tags["tracker_log"] == str(out / "tracker.npz")
    assert run.data.params["arm"] == "default"
    assert json.loads(run.data.params["ppo_kwargs"]) == {"n_steps": 64, "batch_size": 64}
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"run.json", "eval.csv"} <= artifacts

    for name in ("run.json", "tracker.npz", "eval.csv", "model.zip"):
        assert (out / name).is_file(), name
    assert not out.with_name(out.name + ".tmp").exists()
    info = json.loads((out / "run.json").read_text())
    assert info["arm"] == "default"
    assert info["mlflow_run_id"] == run.info.run_id
    assert pd.read_csv(out / "eval.csv")["step"].max() == 256


def test_run_job_writes_summary_timing(tmp_path, store):
    out = Path(run_job(**_job(tmp_path, store)))

    timing = pd.read_csv(out / "summary_timing.csv")
    assert list(timing.columns) == ["rows", "summary_s"]
    assert timing["rows"].tolist() == [64, 128]
    assert (timing["summary_s"] > 0).all()


def test_run_job_failure_marks_failed_and_leaves_no_out_dir(tmp_path, store):
    kwargs = _job(tmp_path, store, env_id="NoSuchEnv-v0")
    with pytest.raises(Exception, match="NoSuchEnv"):
        run_job(**kwargs)
    _, run = _only_run(store)
    assert run.info.status == "FAILED"
    out = Path(kwargs["out_dir"])
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_run_job_rejects_budget_that_is_not_whole_rollouts(tmp_path, store):
    # PPO would overrun 200 to 256 steps and the eval's final point would not sit at the configured budget.
    with pytest.raises(ValueError, match="multiple"):
        run_job(**_job(tmp_path, store, total_timesteps=200))
    assert not Path(_job(tmp_path, store)["out_dir"]).exists()


@pytest.mark.slow
def test_smoke_study_end_to_end(tmp_path):
    cfg = yaml.safe_load((SMOKE / "config.yaml").read_text())
    cfg.update(
        {
            "data_dir": str(tmp_path / "data"),
            "results_dir": str(tmp_path / "results"),
            "mlflow_root": str(tmp_path / "mlflow"),
            "analytic_csv": str(ANALYTIC_CSV),
            "tasks": {"Hopper-v5": {"total_timesteps": 4096}},
            "tracker_plot_every": 2048,
            "ppo_kwargs": {"n_steps": 512},
            "eval_every": 2048,
            "eval_episodes": 1,
            "poll_s": 0.5,
        }
    )
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "-m", "darb.arm_study", "all", "--config", str(config)], check=True)

    results = tmp_path / "results"
    outputs = [
        "comparison.csv",
        "seed_blocks.csv",
        "timing.csv",
        "Hopper-v5/learning_curves.png",
        "Hopper-v5/df_vs_bound.png",
        "Hopper-v5/kc_error.png",
    ]
    for name in outputs:
        assert (results / name).is_file(), name
        assert (results / f"{name}.meta.json").is_file(), name
    assert not (results / "aggregate.csv").exists()
    comparison = pd.read_csv(results / "comparison.csv")
    assert list(comparison["arm"]) == ["analytic"]
    assert set(comparison[["n_seeds", "default_n_seeds"]].iloc[0]) == {2}
    timing = pd.read_csv(results / "timing.csv")
    assert {"with_callbacks_s", "without_s", "overhead_frac", "projected_overhead_frac", "peak_rss_mb"} <= set(
        timing.columns
    )

    client = MlflowClient(tracking_uri=tracking_uri(tmp_path / "mlflow"))
    exp = client.get_experiment_by_name(cfg["experiment"])
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert sorted(str(r.info.run_name) for r in runs) == [
        f"Hopper-v5/{arm}/{seed}" for arm in ("analytic", "default") for seed in (0, 1)
    ]
    assert {r.info.status for r in runs} == {"FINISHED"}


def test_run_job_end_retries_when_locked(tmp_path, store, monkeypatch):
    monkeypatch.setattr("darb.tracking._LOCK_BACKOFF_S", 0.0)
    real = MlflowClient.set_terminated
    calls = {"n": 0}

    def set_terminated(self: MlflowClient, *args: Any, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise mlflow.exceptions.MlflowException("(sqlite3.OperationalError) database is locked")
        real(self, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "set_terminated", set_terminated)
    out = Path(run_job(**_job(tmp_path, store)))
    _, run = _only_run(store)
    assert run.info.status == "FINISHED"
    assert calls["n"] == 2
    assert (out / "run.json").exists()
    assert mlflow.active_run() is None


_ONLINE = {"smoothing_half_life": None, "warmup_steps": 64, "warmup_seed_base": 2_000_000, "rule": OnlineConfig().rule}


def test_run_job_online_writes_schedule_and_settings(tmp_path, store):
    out = Path(run_job(**_job(tmp_path, store, weights={}, online=_ONLINE)))

    for name in (SCHEDULE_FILE, VALUE_DIAGNOSTICS, "tracker.npz", "eval.csv", "run.json"):
        assert (out / name).is_file(), name
    info = json.loads((out / "run.json").read_text())
    assert info["online"] == _ONLINE
    assert set(info["online"]) == {"smoothing_half_life", "warmup_steps", "warmup_seed_base", "rule"}
    _, run = _only_run(store)
    assert run.info.status == "FINISHED"
    assert run.data.params["online.warmup_steps"] == "64"
    assert any(k.startswith("online/applied/") for k in run.data.metrics)


def test_run_job_online_resolves_defaults_into_run_json(tmp_path, store):
    out = Path(run_job(**_job(tmp_path, store, weights={}, online={"warmup_steps": 64})))
    assert json.loads((out / "run.json").read_text())["online"] == _ONLINE


def test_run_job_online_rejects_fixed_weights(tmp_path, store):
    kwargs = _job(tmp_path, store, weights={"forward": 1.0}, online=_ONLINE)
    with pytest.raises(ValueError, match="weights"):
        run_job(**kwargs)
    assert not Path(kwargs["out_dir"]).exists()


def test_run_job_online_rejects_unknown_key_before_training(tmp_path, store):
    kwargs = _job(tmp_path, store, weights={}, online={"warmup": 64})
    with pytest.raises(TypeError, match="warmup"):
        run_job(**kwargs)
    assert not Path(kwargs["out_dir"]).exists()


def test_run_job_offline_records_null_online(tmp_path, store):
    out = Path(run_job(**_job(tmp_path, store)))
    assert json.loads((out / "run.json").read_text())["online"] is None
    assert not (out / SCHEDULE_FILE).exists()
    _, run = _only_run(store)
    assert not any(k.startswith("online.") for k in run.data.params)
    assert (out / VALUE_DIAGNOSTICS).is_file()


def test_run_job_degenerate_term_fails_the_job(tmp_path, store, monkeypatch):
    # A warm-up that never moves the component leaves a zero range; the run must fail, not fall back.
    monkeypatch.setattr("darb.online.run_warmup", _frozen_warmup)
    kwargs = _job(tmp_path, store, weights={}, online=_ONLINE)
    with pytest.raises(DegenerateComponentError, match="forward"):
        run_job(**kwargs)
    _, run = _only_run(store)
    assert run.info.status == "FAILED"
    out = Path(kwargs["out_dir"])
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def _frozen_warmup(model, env_id, env_kwargs, config, seed):
    from darb.online_rule import RunningStats
    from darb.training import component_env, make_env

    specs = component_env(make_env(env_id, **env_kwargs)).specs
    stats = RunningStats([s.name for s in specs], [s.kind for s in specs])
    stats.push(np.zeros((1, len(specs))), np.array([False]))
    return stats
