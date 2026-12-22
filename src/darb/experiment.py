"""One tracked training job: PPO with the passive tracker and learning-curve evaluation, recorded in MLflow.

``run_job`` is the job function the runner launches for each (task, arm, seed). It trains into ``<out_dir>.tmp``
and renames it to ``out_dir`` only on success, so a directory holding ``run.json`` is always a complete run.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from darb.callbacks import VALUE_DIAGNOSTICS, GradientTracker, LearningCurveEval, ValueDiagnostics
from darb.online import SCHEDULE_FILE, OnlineConfig, OnlineWeights
from darb.tracking import (
    MLFLOW_DIR,
    _retry_when_locked,
    get_or_create_experiment,
    provenance_tags,
    sb3_mlflow_logger,
    tracking_uri,
    write_or_warn,
)
from darb.training import RUN_INFO, train_ppo

# SB3 PPO's default rollout length per env.
_DEFAULT_N_STEPS = 2048


def rollout_size(n_envs: int, ppo_kwargs: dict[str, Any]) -> int:
    """Env steps PPO collects per rollout, summed over the vectorized envs."""
    return int(ppo_kwargs.get("n_steps", _DEFAULT_N_STEPS)) * n_envs


def _params(
    env_id: str,
    arm: str,
    weights: dict[str, float] | None,
    seed: int,
    total_timesteps: int,
    n_envs: int,
    ppo_kwargs: dict,
    env_kwargs: dict,
    tracker: dict,
    evaluation: dict,
    online: dict[str, Any] | None = None,
) -> dict[str, str]:
    params = {
        "env_id": env_id,
        "arm": arm,
        "seed": str(seed),
        "weights": json.dumps(weights, sort_keys=True),
        "n_envs": str(n_envs),
        "total_timesteps": str(total_timesteps),
        "ppo_kwargs": json.dumps(ppo_kwargs, sort_keys=True),
        "env_kwargs": json.dumps(env_kwargs, sort_keys=True),
    }
    params.update({f"tracker.{k}": str(v) for k, v in tracker.items()})
    params.update({f"eval.{k}": str(v) for k, v in evaluation.items()})
    params.update({f"online.{k}": str(v) for k, v in (online or {}).items()})
    return params


def _terminate(run_id: str, status: str) -> None:
    """Ends ``run_id`` with ``status``; safe to retry.

    ``mlflow.end_run`` pops the fluent run stack before writing, so a retry after a failed write goes straight to the
    client.
    """
    active = mlflow.active_run()
    if active is not None and active.info.run_id == run_id:
        mlflow.end_run(status)
    else:
        MlflowClient().set_terminated(run_id, status)


def run_job(
    env_id: str,
    arm: str,
    weights: dict[str, float] | None,
    seed: int,
    total_timesteps: int,
    out_dir: str,
    experiment: str,
    n_envs: int,
    ppo_kwargs: dict,
    env_kwargs: dict,
    tracker: dict,
    evaluation: dict,
    config_path: str | None,
    mlflow_root: str | None = None,
    online: dict[str, Any] | None = None,
) -> str:
    """Trains one (task, arm, seed) run with the tracker and evaluation callbacks inside an MLflow run.

    The MLflow run is named ``env_id/arm/seed`` and ends FINISHED, or FAILED if anything raises (the exception is
    re-raised and no ``out_dir`` is left behind). ``run.json`` and ``eval.csv`` are logged as artifacts; the model
    and the raw tracker log stay in ``out_dir`` and are referenced by the ``run_dir`` and ``tracker_log`` tags.

    Args:
        env_id: Gymnasium env id.
        arm: Arm name (recorded only; the arm is defined by ``weights``).
        weights: Dense-component training weights; the env default when None.
        seed: Training seed.
        total_timesteps: Budget in env steps; must be a whole number of rollouts.
        out_dir: Final run directory.
        experiment: MLflow experiment (one per study).
        n_envs: Vectorized training envs.
        ppo_kwargs: PPO hyperparameters.
        env_kwargs: ``gym.make`` kwargs; the tracker's shadows and the eval env use exactly these, so ``f0`` and
            the eval score see the same env as training.
        tracker: ``GradientTracker`` keyword arguments (e.g. ``half_life``, ``analytic_csv``).
        evaluation: ``LearningCurveEval`` keyword arguments (e.g. ``eval_every``, ``eval_episodes``).
        config_path: Study config, hashed into the provenance tags; None to omit.
        mlflow_root: Store root; the repo-root ``mlflow/`` when None.
        online: ``OnlineConfig`` fields; adds the ``OnlineWeights`` callback, which sets the dense weights during
            training, so ``weights`` must be ``{}`` (the env's components without weights). Recorded in ``run.json``
            as the full resolved config.

    Returns:
        ``out_dir``.

    Raises:
        ValueError: If ``total_timesteps`` is not a multiple of ``n_steps * n_envs``. PPO always finishes its last
            rollout, so any other budget overruns and the final eval point would not sit at the budget; or if
            ``online`` is given with non-empty ``weights``.
        TypeError: If ``online`` has a key that is not an ``OnlineConfig`` field.
        DegenerateComponentError: If an online run's warm-up leaves a dense term without a range.
    """
    rollout = rollout_size(n_envs, ppo_kwargs)
    if total_timesteps % rollout:
        raise ValueError(f"total_timesteps {total_timesteps} is not a multiple of n_steps * n_envs = {rollout}")
    online_config = OnlineConfig(**online) if online is not None else None
    if online_config is not None and weights != {}:
        raise ValueError(f"online jobs set the weights themselves, so weights must be {{}}, got {weights}")
    out = Path(out_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    root = Path(mlflow_root) if mlflow_root is not None else MLFLOW_DIR
    # The callbacks log through MLflow's fluent API, which reads the process-global tracking URI.
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri(root))
    try:
        exp_id = _retry_when_locked(lambda: get_or_create_experiment(experiment, root))
        run = _retry_when_locked(lambda: mlflow.start_run(experiment_id=exp_id, run_name=f"{env_id}/{arm}/{seed}"))
        status = "FAILED"
        try:
            tags = {
                **provenance_tags(Path(config_path) if config_path is not None else None),
                "run_dir": str(out),
                "tracker_log": str(out / "tracker.npz"),
            }
            _retry_when_locked(lambda: mlflow.set_tags(tags))
            params = _params(
                env_id,
                arm,
                weights,
                seed,
                total_timesteps,
                n_envs,
                ppo_kwargs,
                env_kwargs,
                tracker,
                evaluation,
                None if online_config is None else asdict(online_config),
            )
            _retry_when_locked(lambda: mlflow.log_params(params))
            try:
                callbacks = [
                    GradientTracker(env_id, out_path=tmp / "tracker.npz", env_kwargs=env_kwargs, **tracker),
                    LearningCurveEval(env_id, out_csv=tmp / "eval.csv", env_kwargs=env_kwargs, **evaluation),
                    ValueDiagnostics(tmp / VALUE_DIAGNOSTICS),
                ]
                if online_config is not None:
                    callbacks.append(
                        OnlineWeights(env_id, seed, tmp / SCHEDULE_FILE, online_config, env_kwargs=env_kwargs)
                    )
                train_ppo(
                    env_id,
                    weights,
                    seed,
                    total_timesteps,
                    tmp,
                    n_envs=n_envs,
                    env_kwargs=env_kwargs,
                    ppo_kwargs=ppo_kwargs,
                    metadata={
                        "arm": arm,
                        "experiment": experiment,
                        "mlflow_run_id": run.info.run_id,
                        "tracker": tracker,
                        "evaluation": evaluation,
                        "online": None if online_config is None else asdict(online_config),
                    },
                    callbacks=callbacks,
                    sb3_logger=sb3_mlflow_logger(),
                )
                for name in (RUN_INFO, "eval.csv"):
                    _retry_when_locked(lambda name=name: mlflow.log_artifact(str(tmp / name)))
                tmp.rename(out)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            status = "FINISHED"
        finally:
            # Past this point the run directory is complete (or already removed), so a lost status is only a stale
            # index entry: warn rather than fail the job or mask the training error.
            write_or_warn(lambda: _terminate(run.info.run_id, status))
    finally:
        mlflow.set_tracking_uri(previous_uri)
    return str(out)


__all__ = ["rollout_size", "run_job"]
