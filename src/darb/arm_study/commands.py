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
from darb.online import SCHEDULE_FILE, load_schedule
from darb.pairwise import TaskCurves, load_explained_variance, pairwise_rows, pooled_rows
from darb.plots import (
    plot_df_vs_bound,
    plot_kc_error,
    plot_learning_curves,
    plot_weight_trajectories,
    tracker_curves,
)
from darb.runner import Job, Schedule, estimate_duration, run_queue
from darb.tracker_log import analytic_reference
from darb.tracking import MLFLOW_DIR, get_or_create_experiment
from darb.training import RUN_INFO
from darb.weight_analysis import load_applied_weights, weight_ratio_rows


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


def _reused_from(study: Study, arm: str) -> str:
    """Names the study a reused arm's runs come from, for error messages; empty for this study's own arms."""
    return f" (reused from {study.reused.config_path})" if arm in study.reused_arms and study.reused else ""


def arm_run_dirs(study: Study, task: str) -> dict[str, list[Path]]:
    """Complete run dirs per arm, sorted by seed; every arm must hold the same seeds, so rows pair by position."""
    seeds_by_arm: dict[str, list[int]] = {}
    for arm in study.cfg["arms"]:
        found = (study.runs_root(arm) / task / arm).glob(f"seed*/{RUN_INFO}")
        seeds_by_arm[arm] = sorted(int(p.parent.name.removeprefix("seed")) for p in found)
    ref = seeds_by_arm[DEFAULT_ARM]
    if not ref:
        raise FileNotFoundError(
            f"no complete {DEFAULT_ARM} {task} runs under {study.runs_root(DEFAULT_ARM)}"
            f"{_reused_from(study, DEFAULT_ARM)}; train them first"
        )
    union = sorted(set().union(*seeds_by_arm.values()))
    for arm, seeds in seeds_by_arm.items():
        if seeds != union:
            missing = [s for s in union if s not in seeds]
            raise ValueError(
                f"{task}: arm {arm!r}{_reused_from(study, arm)} is missing seeds {missing} "
                f"(it has {seeds}, the union over arms is {union}); pairing needs the same seeds"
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


def _weight_outputs(study: Study, task: str, dirs: dict[str, list[Path]]) -> list[dict]:
    """Saves the task's weight-trajectory figure and returns the final weight-ratio rows of its online arms."""
    analytic = study.analytic_weights(task)
    steps, names = None, None
    applied: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for arm in filter(study.is_online, dirs):
        arm_steps, arm_names, applied[arm] = load_applied_weights(dirs[arm])
        if steps is None:
            steps, names = arm_steps, arm_names
        elif arm_names != names or not np.array_equal(arm_steps, steps):
            raise ValueError(f"{task}: arm {arm!r} was updated at different steps or has other dense components")
        rows += weight_ratio_rows(task, arm, applied[arm][:, -1], arm_names, analytic)
    if steps is None or names is None:
        return rows
    # The env's own weights, as recorded by the runs; every run of a task has the same ones.
    default = load_schedule(dirs[next(iter(applied))][0] / SCHEDULE_FILE).k_gym
    references = {"analytic": analytic, "default": dict(zip(names, default.tolist(), strict=True))}
    study.figure(plot_weight_trajectories(steps, applied, names, references, task), f"{task}/weight_trajectories")
    return rows


def cmd_analyze(study: Study, tasks: Sequence[str]) -> None:
    """Writes the comparison tables and per-task figures for ``tasks``.

    Always writes the comparison, seed-block and (for more than one task) aggregate tables. Configured
    ``comparisons`` add the pairwise tables, and online arms add the weight-ratio table and trajectory figures.
    """
    comparisons = study.comparisons
    stability_arms = {arm for c in comparisons if c.stability for arm in (c.arm, c.reference)}
    pairwise: list[dict] = []
    weights: list[dict] = []
    task_curves: dict[str, TaskCurves] = {}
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
        explained = {arm: load_explained_variance(dirs[arm]) for arm in dirs if arm in stability_arms}
        task_curves[task] = TaskCurves(steps, curves, budget, explained)
        for c in comparisons:
            pairwise += pairwise_rows(task, task_curves[task], c, DEFAULT_ARM)
        weights += _weight_outputs(study, task, dirs)

    study.table(pd.DataFrame(comparison), "comparison")
    study.table(pd.DataFrame(blocks), "seed_blocks")
    if pairwise:
        study.table(pd.DataFrame(pairwise), "pairwise")
    if weights:
        study.table(pd.DataFrame(weights), "weights")
    pooled_written = False
    if len(per_task) > 1:
        agg = aggregate_rows(per_task, DEFAULT_ARM)
        if agg:
            study.table(pd.DataFrame(agg), "aggregate")
            if comparisons:
                left_out = [t for t in study.tasks if t not in task_curves]
                pooled = [row for c in comparisons for row in pooled_rows(task_curves, c, DEFAULT_ARM, left_out)]
                study.table(pd.DataFrame(pooled), "pairwise_aggregate")
                pooled_written = True
        else:
            skipped = "aggregate.csv and pairwise_aggregate.csv" if comparisons else "aggregate.csv"
            print(f"[arm_study] no analyzed task has a normalization scale; {skipped} not written", flush=True)
    if not pooled_written:
        # An equivalence verdict from an earlier analysis must not sit beside tables it no longer matches.
        stale = study.results / "pairwise_aggregate.csv"
        stale.unlink(missing_ok=True)
        stale.with_name(stale.name + ".meta.json").unlink(missing_ok=True)
