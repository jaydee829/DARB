"""MLflow store location, run provenance tags and the SB3 logger bridge.

One SQLite-backed store at the repo root serves every study (one experiment per study), so a single ``mlflow ui``
shows all runs. MLflow is an index and live view; ``run.json`` and committed CSVs remain the record of results.
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
from stable_baselines3.common.logger import KVWriter, Logger

from darb.provenance import _sha256, git_state, package_versions

MLFLOW_DIR = Path(__file__).resolve().parents[2] / "mlflow"

_LOCK_RETRIES = 8
_LOCK_BACKOFF_S = 0.05


def tracking_uri(root: Path = MLFLOW_DIR) -> str:
    """SQLite tracking URI for the store at ``root``."""
    return f"sqlite:///{root}/mlflow.db"


def artifact_location(root: Path, experiment: str) -> str:
    """Artifact directory of ``experiment`` under ``root``."""
    return str(Path(root) / "artifacts" / experiment)


def get_or_create_experiment(name: str, root: Path = MLFLOW_DIR) -> str:
    """Returns the id of experiment ``name`` in the store at ``root``, creating it (and the directory) if needed.

    Args:
        name: Experiment name (one per study).
        root: Store root holding ``mlflow.db`` and ``artifacts/``.

    Returns:
        The experiment id.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri(root))
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    try:
        return client.create_experiment(name, artifact_location=artifact_location(root, name))
    except mlflow.exceptions.MlflowException:
        # Another process created it between the lookup and the insert.
        existing = client.get_experiment_by_name(name)
        if existing is None:
            raise
        return existing.experiment_id


def _retry_when_locked(fn: Callable[[], Any]) -> Any:
    """Calls ``fn``, backing off while concurrent writers hold the SQLite lock."""
    for attempt in range(_LOCK_RETRIES):
        try:
            return fn()
        except Exception as exc:
            if "locked" not in str(exc).lower() or attempt == _LOCK_RETRIES - 1:
                raise
            time.sleep(_LOCK_BACKOFF_S * 2**attempt)


def write_or_warn(write: Callable[[], Any]) -> None:
    """Runs an MLflow write with lock retries; a write that still fails is warned about and dropped.

    MLflow is only the index: ``run.json``, ``eval.csv`` and ``tracker.npz`` are the record, so a lost write must
    not fail a training job and discard its run directory.
    """
    try:
        _retry_when_locked(write)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"MLflow write failed, continuing without it: {exc!r}", RuntimeWarning, stacklevel=2)


class MLflowOutputFormat(KVWriter):
    """SB3 logger output that forwards numeric values to the active MLflow run."""

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: Mapping[str, tuple[str, ...] | str | None],
        step: int = 0,
    ) -> None:
        """Logs every numeric value not excluded for ``"mlflow"``; strings and other types are skipped."""
        metrics = {
            key: float(value)
            for key, value in key_values.items()
            if isinstance(value, int | float)
            and not isinstance(value, bool)
            and "mlflow" not in (key_excluded.get(key) or ())
        }
        if metrics:
            write_or_warn(lambda: mlflow.log_metrics(metrics, step=step))

    def close(self) -> None:
        """No-op: the MLflow run belongs to the caller, not to the logger."""


def sb3_mlflow_logger() -> Logger:
    """SB3 ``Logger`` that writes to MLflow only (no stdout, no files)."""
    return Logger(folder=None, output_formats=[MLflowOutputFormat()])


def provenance_tags(config_path: Path | None) -> dict[str, str]:
    """Run tags with the same provenance fields as ``run.json``.

    Args:
        config_path: Study config to hash; ``config_sha256`` is omitted when None.

    Returns:
        String-valued tags (MLflow tags are strings); ``versions`` is a JSON string.
    """
    sha, dirty = git_state()
    tags = {
        "git_sha": str(sha),
        "git_dirty": str(dirty),
        "python": platform.python_version(),
        "versions": json.dumps(package_versions(), sort_keys=True),
    }
    if config_path is not None:
        tags["config_sha256"] = _sha256(Path(config_path))
    return tags


__all__ = [
    "MLFLOW_DIR",
    "MLflowOutputFormat",
    "artifact_location",
    "get_or_create_experiment",
    "provenance_tags",
    "sb3_mlflow_logger",
    "tracking_uri",
    "write_or_warn",
]
