import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
import yaml
from mlflow.tracking import MlflowClient

from darb.experiment import run_job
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
            "total_timesteps": 4096,
            "ppo_kwargs": {"n_steps": 512},
            "eval_every": 2048,
            "eval_episodes": 1,
            "poll_s": 0.5,
        }
    )
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, str(SMOKE / "run.py"), "all", "--config", str(config)], check=True)

    results = tmp_path / "results"
    outputs = [
        "comparison.csv",
        "timing.csv",
        "learning_curves.png",
        "shadow_kc_consecutive.png",
        "shadow_kc_action.png",
        "gradient_match.png",
        "consecutive_vs_action.png",
    ]
    for name in outputs:
        assert (results / name).is_file(), name
        assert (results / f"{name}.meta.json").is_file(), name
    comparison = pd.read_csv(results / "comparison.csv")
    assert list(comparison["arm"]) == ["analytic"]
    assert set(comparison[["n_seeds", "default_n_seeds"]].iloc[0]) == {2}
    timing = pd.read_csv(results / "timing.csv")
    assert {"with_callbacks_s", "without_s", "overhead_frac"} <= set(timing.columns)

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


def _smoke_module() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage2_smoke_run", SMOKE / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up in sys.modules.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_smoke_settings_store_analytic_csv_relative_to_repo_root(tmp_path):
    mod = _smoke_module()
    study = mod.load_study(SMOKE / "config.yaml")
    kwargs = study.job_kwargs("default", 0)
    rel = kwargs["tracker"]["analytic_csv"]
    assert rel == "studies/analytic_gradients/results/analytic_bounds.csv"
    # The stored relative path matches wherever the checkout lives; an absolute one from elsewhere does not.
    stored = {k: kwargs[k] for k in mod.SETTINGS_KEYS}
    (tmp_path / "run.json").write_text(json.dumps(stored))
    mod.check_run(tmp_path, kwargs)
    stored["tracker"] = {**stored["tracker"], "analytic_csv": "/old/checkout/" + rel}
    (tmp_path / "run.json").write_text(json.dumps(stored))
    with pytest.raises(mod.StaleRunError, match="tracker"):
        mod.check_run(tmp_path, kwargs)
