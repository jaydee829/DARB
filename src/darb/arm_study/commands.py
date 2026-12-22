"""Train and analyze commands of an arm-comparison study, over every task of the config."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from darb.analysis import aggregate_rows, arm_comparison_rows, load_eval_curves, seed_block_row
from darb.arm_study.config import DEFAULT_ARM, Study, check_run
from darb.experiment import run_job
from darb.plots import plot_df_vs_bound, plot_kc_error, plot_learning_curves, tracker_curves
from darb.runner import Job, Schedule, estimate_duration, run_queue
from darb.tracker_log import analytic_reference
from darb.tracking import MLFLOW_DIR, get_or_create_experiment
from darb.training import RUN_INFO


def _finished_run_jsons(study: Study) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((study.data / "runs").glob(f"*/*/*/{RUN_INFO}"))]


def cmd_train(
    study: Study, tasks: Sequence[str], seeds: Sequence[int], jobs: int | None, schedule_path: Path | None
) -> None:
    """Queues every (task, arm, seed) job that has no complete run yet and runs them within the schedule."""
    cfg = study.cfg
    finished = _finished_run_jsons(study)
    queue = []
    for task in tasks:
        for arm in cfg["arms"]:
            # A reused arm lives in another study's directory, which this study never writes.
            if arm in study.reused_arms:
                continue
            for seed in seeds:
                kwargs = study.job_kwargs(task, arm, seed)
                out = Path(kwargs["out_dir"])
                if (out / RUN_INFO).exists():
                    check_run(out, kwargs)
                    continue
                est = estimate_duration(task, kwargs["total_timesteps"], finished, study.step_cost_s(task))
                queue.append(Job(task, arm, seed, out, kwargs, est))
    # Without a schedule file the config's job count applies at all times.
    schedule = Schedule.from_yaml(schedule_path) if schedule_path else Schedule(default_jobs=int(cfg["jobs"]))
    stop = study.data / "STOP"
    study.data.mkdir(parents=True, exist_ok=True)
    # Creating the store here, before any job starts: job processes that each find no database race on MLflow's
    # schema migration and one fails ("duplicate column name").
    get_or_create_experiment(str(cfg["experiment"]), study.mlflow_root or MLFLOW_DIR)
    run_queue(
        queue,
        run_job,
        schedule,
        stop,
        jobs_override=jobs,
        torch_threads=int(cfg.get("torch_threads", 1)),
        poll_s=float(cfg.get("poll_s", 30)),
    )
    missing = [j for j in queue if not (j.out_dir / RUN_INFO).exists()]
    if missing:
        names = ", ".join(f"{j.task}/{j.arm}/seed{j.seed}" for j in missing)
        why = "STOP file present" if stop.exists() else "job failed; see the log above"
        raise SystemExit(f"[arm_study] incomplete runs ({why}): {names}")


def arm_run_dirs(study: Study, task: str) -> dict[str, list[Path]]:
    """Complete run dirs per arm, sorted by seed; every arm must hold the same seeds, so rows pair by position."""
    seeds_by_arm: dict[str, list[int]] = {}
    for arm in study.cfg["arms"]:
        found = (study.runs_root(arm) / task / arm).glob(f"seed*/{RUN_INFO}")
        seeds_by_arm[arm] = sorted(int(p.parent.name.removeprefix("seed")) for p in found)
    ref = seeds_by_arm[DEFAULT_ARM]
    if not ref:
        raise FileNotFoundError(
            f"no complete {DEFAULT_ARM} {task} runs under {study.runs_root(DEFAULT_ARM)}; run the train command first"
        )
    union = sorted(set().union(*seeds_by_arm.values()))
    for arm, seeds in seeds_by_arm.items():
        if seeds != union:
            missing = [s for s in union if s not in seeds]
            where = f" (reused from {study.reused.config_path})" if arm in study.reused_arms and study.reused else ""
            raise ValueError(
                f"{task}: arm {arm!r}{where} is missing seeds {missing} (it has {seeds}, the union over arms is "
                f"{union}); pairing needs the same seeds"
            )
    out = {}
    for arm in study.cfg["arms"]:
        out[arm] = [study.run_dir(task, arm, s) for s in ref]
        for seed, d in zip(ref, out[arm], strict=True):
            check_run(d, study.job_kwargs(task, arm, seed))
    return out


def _tracker_figures(study: Study, task: str, dirs: dict[str, list[Path]]) -> None:
    """Tracker replay figures from one arm's runs: the tracked dynamics depend on the policy, so arms are not pooled."""
    cfg = study.cfg
    ref = analytic_reference(study.analytic_csv, task)
    # Tracker rows are per env step, so the plot spacing in env steps divides by the env count.
    every = study.tracker_plot_every(task) // int(cfg["n_envs"])
    half_life = int(cfg["half_life"])
    tc = tracker_curves(
        [d / "tracker.npz" for d in dirs[cfg["tracker_plot_arm"]]],
        half_life,
        {c: v["range"] for c, v in ref.items()},
        every=every,
    )
    variant = str(cfg["tracker_plot_variant"])
    df_fig = plot_df_vs_bound(tc, {c: v["max_abs_df"] for c, v in ref.items()}, variant, task, half_life)
    study.figure(df_fig, f"{task}/df_vs_bound")
    kc_fig = plot_kc_error(tc, {c: v["k_c"] for c, v in ref.items()}, variant, task, half_life)
    study.figure(kc_fig, f"{task}/kc_error")


def cmd_analyze(study: Study, tasks: Sequence[str]) -> None:
    """Writes the comparison, seed-block and aggregate tables and the per-task figures for ``tasks``."""
    comparison: list[dict] = []
    blocks: list[dict] = []
    per_task: dict[str, tuple[np.ndarray, dict[str, np.ndarray], int]] = {}
    for task in tasks:
        dirs = arm_run_dirs(study, task)
        steps = None
        curves = {}
        for arm, run_dirs in dirs.items():
            arm_steps, curves[arm] = load_eval_curves(run_dirs)
            if steps is not None and not np.array_equal(arm_steps, steps):
                raise ValueError(f"{task}: arm {arm!r} was evaluated at different steps")
            steps = arm_steps
        assert steps is not None
        budget = int(steps[-1])
        if budget != study.budget(task):
            raise ValueError(f"{task}: final eval step {budget} differs from total_timesteps {study.budget(task)}")

        comparison += [{"task": task, **r} for r in arm_comparison_rows(curves, steps, budget, DEFAULT_ARM)]
        blocks += [
            {"task": task, **seed_block_row(curves, steps, budget, DEFAULT_ARM, arm, max_width=study.extra_block_width)}
            for arm in curves
            if arm != DEFAULT_ARM
        ]
        per_task[task] = (steps, curves, budget)
        study.figure(plot_learning_curves(steps, curves, task), f"{task}/learning_curves")
        _tracker_figures(study, task, dirs)

    study.table(pd.DataFrame(comparison), "comparison")
    study.table(pd.DataFrame(blocks), "seed_blocks")
    if len(per_task) > 1:
        agg = aggregate_rows(per_task, DEFAULT_ARM)
        if agg:
            study.table(pd.DataFrame(agg), "aggregate")
        else:
            print("[arm_study] no analyzed task has a normalization scale; aggregate.csv not written", flush=True)
