"""Timing of an arm study: callback overhead, its projection to the full budget, and peak memory."""

from __future__ import annotations

import json
import multiprocessing
import resource
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from darb.arm_study.config import DEFAULT_ARM, Study
from darb.callbacks import SUMMARY_TIMING
from darb.experiment import run_job
from darb.training import RUN_INFO, train_ppo

THREADS_KEY = "torch_threads"
_RUNNERS = {"run_job": run_job, "train_ppo": train_ppo}


def project_overhead(
    with_s: float,
    without_s: float,
    measured_steps: int,
    summary_rows: np.ndarray,
    summary_s: np.ndarray,
    rollout_rows: int,
    n_envs: int,
    target_steps: int,
) -> dict[str, float]:
    """Projects the callbacks' relative overhead from the measured run to ``target_steps``.

    The tracker's per-rollout summary recomputes over all rows so far, so its cost grows with run length; a line
    fitted to the measured (rows, seconds) samples is extrapolated over the target's rollouts. The remaining callback
    cost is taken as linear in steps.

    Args:
        with_s: Wall time of the run with callbacks.
        without_s: Wall time of the bare run.
        measured_steps: Training steps of both runs.
        summary_rows: Per-env rows summarized at each rollout.
        summary_s: Seconds each of those summaries took.
        rollout_rows: Rows added per rollout (PPO ``n_steps``).
        n_envs: Number of vectorized envs.
        target_steps: Training length to project to.

    Returns:
        ``summary_s_total``, ``fit_intercept_s``, ``fit_slope_s_per_row`` and ``projected_overhead_frac``.
    """
    if len(summary_rows) < 2:
        raise ValueError(
            f"need at least 2 summary timing samples to fit the overhead trend, got {len(summary_rows)}; "
            "lengthen timing_timesteps to span more rollouts"
        )
    slope, intercept = np.polyfit(summary_rows, summary_s, 1)
    total = float(np.sum(summary_s))
    other_per_step = (with_s - without_s - total) / measured_steps
    n_rollouts = target_steps // (rollout_rows * n_envs)
    k = np.arange(1, n_rollouts + 1)
    projected_summary = float(np.sum(intercept + slope * k * rollout_rows))
    projected_without = without_s * target_steps / measured_steps
    return {
        "summary_s_total": total,
        "fit_intercept_s": float(intercept),
        "fit_slope_s_per_row": float(slope),
        "projected_overhead_frac": (other_per_step * target_steps + projected_summary) / projected_without,
    }


def project_peak_rss(with_mb: float, without_mb: float, measured_steps: int, target_steps: int) -> float:
    """Projects the with-callbacks peak RSS to ``target_steps``.

    Only the growth over the bare run is scaled: the tracker's buffers and the summary's transient arrays grow with
    the number of rows, while the base process does not.
    """
    return without_mb + (with_mb - without_mb) * target_steps / measured_steps


def _child_main(fn_name: str, kwargs: dict[str, Any], out_json: Path) -> None:
    kwargs = dict(kwargs)
    torch.set_num_threads(int(kwargs.pop(THREADS_KEY)))
    result = _RUNNERS[fn_name](**kwargs)
    run_dir = Path(result)
    # ru_maxrss is KiB on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = json.loads((run_dir / RUN_INFO).read_text())["wall_time_s"]
    out_json.write_text(json.dumps({"run_dir": str(run_dir), "wall_time_s": wall, "peak_rss_mb": peak}))


def _run_child(fn_name: str, kwargs: dict[str, Any], out_json: Path) -> dict[str, Any]:
    """Runs ``fn_name`` (``run_job`` or ``train_ppo``) in a fresh spawned process and returns its wall time and peak RSS.

    A separate process per run keeps one run's memory high-water mark from masking the other's. ``kwargs`` carries
    the torch thread count under ``THREADS_KEY``, which is removed before the call.
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    proc = multiprocessing.get_context("spawn").Process(target=_child_main, args=(fn_name, kwargs, out_json))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"{fn_name} child exited with code {proc.exitcode} ({kwargs.get('env_id')})")
    return json.loads(out_json.read_text())


def _time_task(study: Study, task: str) -> dict[str, Any]:
    seed = 0
    kwargs = study.job_kwargs(task, DEFAULT_ARM, seed)
    steps = study.timing_timesteps(task)
    timing_dir = study.data / "timing" / task
    if timing_dir.exists():
        shutil.rmtree(timing_dir)
    threads = int(study.cfg.get("torch_threads", 1))
    with_kwargs = {
        **kwargs,
        "total_timesteps": steps,
        "out_dir": str(timing_dir / "with_callbacks"),
        "experiment": f"{kwargs['experiment']}_timing",
        "mlflow_root": str(timing_dir / "mlflow"),
        THREADS_KEY: threads,
    }
    without_kwargs = {
        "env_id": task,
        "weights": kwargs["weights"],
        "seed": kwargs["seed"],
        "total_timesteps": steps,
        "out_dir": timing_dir / "without",
        "n_envs": kwargs["n_envs"],
        "env_kwargs": kwargs["env_kwargs"],
        "ppo_kwargs": kwargs["ppo_kwargs"],
        THREADS_KEY: threads,
    }
    with_res = _run_child("run_job", with_kwargs, timing_dir / "with_callbacks.json")
    without_res = _run_child("train_ppo", without_kwargs, timing_dir / "without.json")
    with_s, without_s = float(with_res["wall_time_s"]), float(without_res["wall_time_s"])
    samples = pd.read_csv(Path(with_res["run_dir"]) / SUMMARY_TIMING)
    n_envs = int(kwargs["n_envs"])
    proj = project_overhead(
        with_s,
        without_s,
        steps,
        samples["rows"].to_numpy(float),
        samples["summary_s"].to_numpy(float),
        study.rollout(task) // n_envs,
        n_envs,
        study.budget(task),
    )
    return {
        "task": task,
        "arm": DEFAULT_ARM,
        "seed": seed,
        "total_timesteps": steps,
        "n_envs": n_envs,
        "with_callbacks_s": with_s,
        "without_s": without_s,
        "overhead_frac": with_s / without_s - 1,
        **proj,
        "projected_timesteps": study.budget(task),
        "over_limit": proj["projected_overhead_frac"] > study.overhead_limit,
        "peak_rss_mb": float(with_res["peak_rss_mb"]),
        "peak_rss_mb_without": float(without_res["peak_rss_mb"]),
        "projected_peak_rss_mb": project_peak_rss(
            float(with_res["peak_rss_mb"]), float(without_res["peak_rss_mb"]), steps, study.budget(task)
        ),
    }


def cmd_timing(study: Study, tasks: Sequence[str]) -> None:
    """Times the default arm, seed 0, with and without callbacks for each task and writes ``timing.csv``.

    Rows of tasks not in ``tasks`` are kept; the table follows the config's task order.
    """
    path = study.results / "timing.csv"
    # Each task takes minutes to hours; writing after every task keeps finished rows if a later one fails.
    for task in tasks:
        new = _time_task(study, task)
        prior = pd.read_csv(path).to_dict("records") if path.exists() else []
        by_task = {str(r["task"]): r for r in prior if r["task"] != task}
        by_task[task] = new
        rows = [by_task[t] for t in study.tasks if t in by_task]
        study.table(pd.DataFrame(rows), "timing")
