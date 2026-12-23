"""Replay of alternative online weight rules on the tracker logs of stored runs, without training.

Every stored run logs each step's reward components, so the weights a rule would have set can be recomputed from the
log alone. Statistics come from ``IncrementalSummary`` (the ``exclude_sparse_events`` variant and the observed ranges),
updated after every rollout; the naive rule equals the live one of ``darb.online``.
"""

from __future__ import annotations

import math
import multiprocessing
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from darb.arm_study.config import DEFAULT_ARM, Study, check_run
from darb.online_rule import RunningStats, even_weights, smoothing_factor, target_weights
from darb.tracker_log import IncrementalSummary, TrackerLog, load_log
from darb.training import RUN_INFO, component_env, make_env

SCHEDULES = ("naive", "average_20k", "running_mean", "freeze_100k", "freeze_400k")
REPLAY_STATS = ("max", "p99", "decayed_max")
CHANGE_KINDS = ("consecutive", "action")
FREEZE_STEPS = {"freeze_100k": 100_000, "freeze_400k": 400_000}
AVERAGE_HALF_LIFE = 20_000
JUMP_AFTER = 40_960
# Within 10% means a factor of 1.1 either way, the tolerance of ``settle_step`` in log ratio.
SETTLE_TOLERANCE = math.log(1.1)
REPLAY_FILE = "weight_replay"


def build_notes(half_life: int) -> str:
    """Definitions of every column and value of ``weight_replay.csv``, for its sidecar.

    Args:
        half_life: The tracker half-life in steps, from the config, used by the decayed maximum.
    """
    return (
        "Each row replays one weight rule on the stored tracker logs of the default arm (the runs made with the "
        "environment's own weights), without training, and gives the weights the rule would have set. The rule "
        "recomputes the weights after every rollout from the whole log so far: the largest per-step change of each "
        "dense component divided by its observed range, converted to weights as in online DARB with equal "
        "priorities. Columns: "
        "task: the environment. "
        "change_kind: how a per-step change is measured; consecutive is the change of the component between two "
        "consecutive steps of an episode (the step after a reset is skipped), action is the difference between "
        "the component and its value for a zero action at the same step. "
        "statistic: how the changes are summarized into one number per component; max is the largest change, p99 "
        "its 99th percentile, decayed_max the largest change with older changes discounted by a half-life of "
        f"{half_life} steps. Steps on which any sparse term changes are excluded from the change statistic but "
        "still count toward the observed range. "
        "schedule: how the weights follow the targets of the rule above; naive uses each target as it is; "
        "average_20k moves the applied weights a fraction of the way to each target, with a half-life of 20,000 "
        "steps; running_mean is the cumulative mean of the even starting weights and every target so far; "
        "freeze_100k and freeze_400k follow naive until that step and then keep the first weights set at or after "
        "it. The first rollout stands in for the warm-up: the even starting weights of average_20k and "
        "running_mean come from its ranges. "
        "component: the dense reward component. "
        "n_seeds: the number of seeds replayed; every other column is the median over those seeds. "
        "final_weight: the applied weight of the component after the last update. "
        "final_ratio: that weight divided by the first dense component's weight; empty for the first component, "
        "whose ratio to itself is always 1. "
        "largest_jump_after_40960: over updates after step 40,960, the largest change between consecutive updates "
        "of the ratio to the first dense component, as exp(max |difference of log ratio|) - 1; empty for the first "
        "component, and a missing value for any other component is an error. "
        "settle_step: the step of the first update after the last one whose ratio differs by more than a factor of "
        "1.1 (either way) from the naive rule's final ratio for the same change kind and statistic; 0 if never "
        "outside; a seed outside at the end has not settled and counts as infinitely late in the median over "
        "seeds, which is NaN when that median is infinite; empty for the first component. "
        "n_settled: the number of seeds that settled; empty for the first component."
    )


def largest_jump(ratio: np.ndarray, steps: np.ndarray, after: int = JUMP_AFTER) -> float:
    """Largest relative change of ``ratio`` between consecutive updates, over updates later than ``after`` steps.

    Args:
        ratio: Weight ratio at each update, shape ``(U,)``.
        steps: Training step of each update, shape ``(U,)``.
        after: Only updates at a step above this count.

    Returns:
        ``exp(max |diff log ratio|) - 1``, or NaN when no update is later than ``after``.
    """
    later = np.flatnonzero(steps > after)
    later = later[later > 0]
    if not later.size:
        return float("nan")
    diff = np.abs(np.diff(np.log(ratio)))[later - 1]
    return float(np.expm1(diff.max()))


def settle_step(ratio: np.ndarray, reference: float, steps: np.ndarray) -> float:
    """Step after which ``ratio`` stays within ``SETTLE_TOLERANCE`` (in log) of ``reference``.

    Args:
        ratio: Weight ratio at each update, shape ``(U,)``.
        reference: The ratio to settle on.
        steps: Training step of each update, shape ``(U,)``.

    Returns:
        The step of the first update after the last one outside the tolerance; 0 if none is outside; NaN if the
        last update is outside.
    """
    outside = np.flatnonzero(np.abs(np.log(ratio) - math.log(reference)) > SETTLE_TOLERANCE)
    if not outside.size:
        return 0.0
    if outside[-1] == len(ratio) - 1:
        return float("nan")
    return float(steps[outside[-1] + 1])


def _stats_from(names: Sequence[str], lo: np.ndarray, hi: np.ndarray, df: np.ndarray) -> RunningStats:
    """A ``RunningStats`` holding the given extremes, so the live rule's own functions compute the weights."""
    stats = RunningStats(names, ["dense"] * len(names))
    stats.f_min, stats.f_max, stats.max_abs_df = lo, hi, df
    return stats


def _weights(stats: RunningStats, k_gym: Mapping[str, float], statistic: str, kind: str) -> np.ndarray:
    for name, value in zip(stats.dense, stats.max_abs_df, strict=True):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{kind} {statistic} of component {name!r} is {value}, so no weight can be set")
    target = target_weights(stats, k_gym)
    return np.array([target[n] for n in stats.dense])


def _schedule_weights(
    schedule: str, targets: np.ndarray, even: np.ndarray, steps: np.ndarray, factor: float
) -> np.ndarray:
    """Applied weights after each update, shape ``(U, n)``, for ``schedule`` given the naive targets."""
    if schedule == "naive":
        return targets
    if schedule == "running_mean":
        return (even + np.cumsum(targets, axis=0)) / (np.arange(len(targets)) + 2)[:, None]
    if schedule == "average_20k":
        applied, out = even, []
        for t in targets:
            applied = applied + factor * (t - applied)
            out.append(applied)
        return np.array(out)
    frozen = np.flatnonzero(steps >= FREEZE_STEPS[schedule])
    if not frozen.size:
        return targets
    return np.vstack([targets[: frozen[0]], np.repeat(targets[frozen[:1]], len(targets) - frozen[0], axis=0)])


def replay_run(log: TrackerLog, k_gym: Mapping[str, float], rollout_rows: int, half_life: int) -> pd.DataFrame:
    """Replays every rule on one run's log.

    Args:
        log: The run's tracker log.
        k_gym: Each dense component's environment default weight, which sizes the total reward ``K``.
        rollout_rows: Log rows (vectorized steps) per rollout.
        half_life: Half-life in pooled steps of the decayed maximum.

    Returns:
        One row per change kind, statistic, schedule and dense component with ``final_weight``, ``final_ratio``,
        ``largest_jump_after_40960`` and ``settle_step``; the ratio columns are NaN for the first dense component.

    Raises:
        ValueError: If the log is not a whole number of rollouts, or a statistic is zero or not finite at an
            update (the message names the change kind, statistic and component).
    """
    rows, n_envs = log.f.shape[:2]
    if rows % rollout_rows:
        raise ValueError(f"{rows} log rows are not a whole number of {rollout_rows}-row rollouts")
    dense = [n for n, k in zip(log.names, log.kinds, strict=True) if k == "dense"]
    summary = IncrementalSummary(log.names, log.kinds, half_life, None)
    n_updates = rows // rollout_rows
    steps = log.timestep0 + np.arange(1, n_updates + 1) * rollout_rows * n_envs
    lo, hi = np.zeros(len(dense)), np.zeros(len(dense))
    stat_keys = [(kind, stat) for kind in CHANGE_KINDS for stat in REPLAY_STATS]
    targets = {key: np.empty((n_updates, len(dense))) for key in stat_keys}
    even = np.empty(len(dense))
    for u in range(n_updates):
        out = summary.update(log, (u + 1) * rollout_rows, rollout_start=u * rollout_rows)
        hi = np.array([out[f"tracker/range/{n}"] for n in dense])
        for kind, stat in stat_keys:
            df = np.array([out[f"tracker/{kind}/exclude_sparse_events/{stat}/{n}"] for n in dense])
            stats = _stats_from(dense, lo, hi, df)
            if u == 0:
                even[:] = [even_weights(stats, k_gym)[n] for n in dense]
            targets[kind, stat][u] = _weights(stats, k_gym, stat, kind)
    factor = smoothing_factor(rollout_rows * n_envs, AVERAGE_HALF_LIFE)
    records = []
    for kind, stat in stat_keys:
        applied = {s: _schedule_weights(s, targets[kind, stat], even, steps, factor) for s in SCHEDULES}
        reference = applied["naive"][-1] / applied["naive"][-1, 0]
        for schedule in SCHEDULES:
            w = applied[schedule]
            for c, name in enumerate(dense):
                record = {
                    "change_kind": kind,
                    "statistic": stat,
                    "schedule": schedule,
                    "component": name,
                    "final_weight": w[-1, c],
                    "final_ratio": float("nan"),
                    "largest_jump_after_40960": float("nan"),
                    "settle_step": float("nan"),
                }
                if c:
                    ratio = w[:, c] / w[:, 0]
                    record["final_ratio"] = ratio[-1]
                    record["largest_jump_after_40960"] = largest_jump(ratio, steps, JUMP_AFTER)
                    record["settle_step"] = settle_step(ratio, reference[c], steps)
                records.append(record)
    return pd.DataFrame.from_records(records)


def default_weights(task: str, env_kwargs: Mapping[str, Any]) -> dict[str, float]:
    """The environment's own weight of each dense component of ``task``."""
    env = make_env(task, **env_kwargs)
    try:
        return {s.name: s.weight for s in component_env(env).specs if s.kind == "dense"}
    finally:
        env.close()


def _replay_file(
    task: str, seed: int, tracker: Path, k_gym: Mapping[str, float], rollout_rows: int, half_life: int
) -> pd.DataFrame:
    try:
        return replay_run(load_log(tracker), k_gym, rollout_rows, half_life)
    except ValueError as err:
        raise ValueError(f"{task} seed {seed}: {err}") from err


def _default_runs(study: Study, task: str) -> dict[int, Path]:
    """Finished default-arm run dirs of ``task`` by seed, each checked against the config."""
    found = (study.runs_root(DEFAULT_ARM) / task / DEFAULT_ARM).glob(f"seed*/{RUN_INFO}")
    seeds = sorted(int(p.parent.name.removeprefix("seed")) for p in found)
    if not seeds:
        raise FileNotFoundError(f"no complete {DEFAULT_ARM} {task} runs under {study.runs_root(DEFAULT_ARM)}")
    missing = [s for s in (int(x) for x in study.cfg["seeds"]) if s not in seeds]
    if missing:
        raise FileNotFoundError(
            f"{task}: no complete {DEFAULT_ARM} runs for configured seeds {missing} under "
            f"{study.runs_root(DEFAULT_ARM)}; the runs found have seeds {seeds}"
        )
    dirs = {s: study.run_dir(task, DEFAULT_ARM, s) for s in seeds}
    for seed, run_dir in dirs.items():
        check_run(run_dir, study.job_kwargs(task, DEFAULT_ARM, seed))
    return dirs


METRICS = ("final_weight", "final_ratio", "largest_jump_after_40960")


def summarize_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """Median over seeds of every metric per task, change kind, statistic, schedule and component.

    Args:
        table: Per-run ``replay_run`` rows with ``task``, ``seed`` and ``first`` (the row is the first dense
            component, whose ratio columns are empty by design) added.

    Returns:
        One row per cell with the medians, ``n_seeds`` and ``n_settled``. A seed that never settled counts as
        infinitely late in the ``settle_step`` median, which is NaN when that median is infinite.

    Raises:
        ValueError: If a metric is NaN where a value is expected.
    """
    expected = table.assign(
        final_ratio=table.final_ratio.where(~table["first"], 0.0),
        largest_jump_after_40960=table.largest_jump_after_40960.where(~table["first"], 0.0),
    )
    for metric in METRICS:
        bad = expected[expected[metric].isna()]
        if len(bad):
            where = bad[["task", "seed", "change_kind", "statistic", "schedule", "component"]].iloc[0].to_dict()
            raise ValueError(f"{metric} is NaN where a value is expected: {where}")
    keys = ["task", "change_kind", "statistic", "schedule", "component"]
    grouped = table.groupby(keys, sort=False)
    out = grouped[list(METRICS)].median()
    late = table.settle_step.where(table.settle_step.notna() | table["first"], np.inf).where(~table["first"])
    out["settle_step"] = late.groupby([table[k] for k in keys], sort=False).median().replace(np.inf, np.nan)
    out["n_seeds"] = grouped.seed.nunique()
    settled = table.settle_step.notna().groupby([table[k] for k in keys], sort=False).sum()
    out["n_settled"] = settled.where(~grouped["first"].first())
    return out.reset_index()


def cmd_replay(study: Study, tasks: Sequence[str]) -> None:
    """Replays every rule on the default arm's runs of ``tasks`` and writes ``results/weight_replay.csv``.

    Needs only the default arm's runs, so it can run before any online training. One worker process per run, at
    most ``jobs`` at once, because the percentile state of a long log is large.

    Args:
        study: The loaded study.
        tasks: Tasks to replay.

    Raises:
        FileNotFoundError: If a task has no finished default run.
    """
    runs = {task: _default_runs(study, task) for task in tasks}
    half_life = int(study.cfg["half_life"])
    n_envs = int(study.cfg["n_envs"])
    spawn = multiprocessing.get_context("spawn")
    frames = []
    with ProcessPoolExecutor(int(study.cfg["jobs"]), mp_context=spawn, max_tasks_per_child=1) as pool:
        futures = {}
        for task in tasks:
            k_gym = default_weights(task, dict(study.cfg["tasks"][task].get("env_kwargs") or {}))
            rollout_rows = study.rollout(task) // n_envs
            for seed, run_dir in runs[task].items():
                job = pool.submit(_replay_file, task, seed, run_dir / "tracker.npz", k_gym, rollout_rows, half_life)
                futures[job] = (task, seed)
        for job in as_completed(futures):
            task, seed = futures[job]
            result = job.result()
            frames.append(result.assign(task=task, seed=seed, first=result.component == result.component.iloc[0]))
            print(f"[replay] {task} seed {seed} done ({len(frames)}/{len(futures)})", flush=True)
    table = pd.concat(frames, ignore_index=True)
    out = summarize_seeds(table)
    order = {t: i for i, t in enumerate(tasks)}
    out = out.sort_values("task", key=lambda s: s.map(order), kind="stable")
    study.table(out, REPLAY_FILE, notes=build_notes(half_life))
