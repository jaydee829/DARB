import multiprocessing as mp
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from darb.tracking import MLflowOutputFormat, artifact_location, get_or_create_experiment, tracking_uri


@pytest.fixture
def store(tmp_path):
    """Points MLflow at a throwaway store and restores the global state afterwards."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri(tmp_path))
    yield tmp_path
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(previous)


def _log_points(root: str, experiment: str, name: str) -> None:
    mlflow.set_tracking_uri(tracking_uri(Path(root)))
    exp_id = get_or_create_experiment(experiment, Path(root))
    fmt = MLflowOutputFormat()
    with mlflow.start_run(experiment_id=exp_id, run_name=name):
        for i in range(200):
            fmt.write({"m": float(i)}, {"m": None}, step=i)


def test_tracking_uri_is_sqlite_under_root(tmp_path):
    assert tracking_uri(tmp_path) == f"sqlite:///{tmp_path}/mlflow.db"


def test_get_or_create_experiment_is_idempotent(store):
    first = get_or_create_experiment("exp", store)
    assert get_or_create_experiment("exp", store) == first
    exp = MlflowClient().get_experiment(first)
    assert exp.artifact_location.endswith("artifacts/exp")
    assert artifact_location(store, "exp").endswith("artifacts/exp")


def test_output_format_logs_numeric_metrics(store):
    exp_id = get_or_create_experiment("exp", store)
    with mlflow.start_run(experiment_id=exp_id) as run:
        MLflowOutputFormat().write({"train/loss": 0.5, "note": "x"}, {"train/loss": None, "note": None}, step=7)
    client = MlflowClient()
    hist = client.get_metric_history(run.info.run_id, "train/loss")
    assert [(m.value, m.step) for m in hist] == [(0.5, 7)]
    assert client.get_metric_history(run.info.run_id, "note") == []


def test_output_format_respects_mlflow_exclusion(store):
    exp_id = get_or_create_experiment("exp", store)
    with mlflow.start_run(experiment_id=exp_id) as run:
        MLflowOutputFormat().write({"a": 1.0, "b": 2.0}, {"a": "mlflow", "b": None}, step=0)
    client = MlflowClient()
    assert client.get_metric_history(run.info.run_id, "a") == []
    assert len(client.get_metric_history(run.info.run_id, "b")) == 1


def test_mlflow_concurrent_processes(store):
    exp_id = get_or_create_experiment("exp", store)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_log_points, args=(str(store), "exp", f"r{i}")) for i in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
        assert p.exitcode == 0
    client = MlflowClient()
    runs = client.search_runs([exp_id])
    assert len(runs) == 2
    for r in runs:
        assert len(client.get_metric_history(r.info.run_id, "m")) == 200


def test_sb3_logger_close_does_not_raise():
    from darb.tracking import sb3_mlflow_logger

    sb3_mlflow_logger().close()
