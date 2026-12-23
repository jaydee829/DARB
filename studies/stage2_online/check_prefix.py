"""Prefix check: do short runs reproduce the start of the stored baseline's seed-0 runs?

The online arms are paired with the stored default and analytic runs, so training code that changed since those
runs would silently break the pairing. This trains default and analytic, seed 0, for 81,920 steps on every task with
the baseline's settings (only the budget, output directories, experiment and MLflow store differ), then compares
their evaluation rows with the baseline's seed-0 files: every row at steps 0 and 40,960, and the first 5 episodes at
81,920 (the short run's last point is a final evaluation with more episodes). Rows are compared as text, so a
difference in the last digit counts. The prefix directory is deleted and all 8 runs retrained every time, so the
check always tests the current code. Nothing is written under studies/stage2_baseline/.

Usage, from the repo root:
    uv run python studies/stage2_online/check_prefix.py --schedule studies/stage2_baseline/schedule.yaml
Exits non-zero if any run is missing or differs.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from darb.arm_study import Study, load_study
from darb.experiment import run_job
from darb.runner import Job, Schedule, estimate_duration, run_queue
from darb.tracking import get_or_create_experiment

HERE = Path(__file__).resolve().parent
BASELINE_CONFIG = HERE.parent / "stage2_baseline/config.yaml"
ONLINE_CONFIG = HERE / "config.yaml"
PREFIX_DIR = HERE / "data" / "prefix"
EXPERIMENT = "stage2_online_prefix"
ARMS = ("default", "analytic")
SEED = 0
TOTAL_STEPS = 81_920
# Steps whose every row must match, and the step at which only the first rows must (see the module docstring).
FULL_STEPS = (0, 40_960)
FIRST_EPISODES = 5
COLUMNS = ("step", "episode", "seed", "return")


def _read_rows(path: Path) -> dict[int, list[tuple[str, ...]]]:
    """Rows of an ``eval.csv`` as text, grouped by step in file order."""
    by_step: dict[int, list[tuple[str, ...]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            by_step.setdefault(int(row["step"]), []).append(tuple(row[c] for c in COLUMNS))
    return by_step


def compare_eval(
    prefix: Path,
    baseline: Path,
    total_steps: int = TOTAL_STEPS,
    full_steps: Sequence[int] = FULL_STEPS,
    first_episodes: int = FIRST_EPISODES,
) -> list[str]:
    """Differences between a short run's ``eval.csv`` and the baseline's, as text.

    Args:
        prefix: ``eval.csv`` of the short run.
        baseline: ``eval.csv`` of the baseline run with the same task, arm and seed.
        total_steps: Last step of the short run.
        full_steps: Steps at which every row is compared.
        first_episodes: Rows compared at ``total_steps``, taken in file order.

    Returns:
        One message per step that differs; empty if the files agree.
    """
    got, want = _read_rows(prefix), _read_rows(baseline)
    diffs: list[str] = []
    for step, limit in [*((s, None) for s in full_steps), (total_steps, first_episodes)]:
        a, b = got.get(step, []), want.get(step, [])
        if limit is not None:
            a, b = a[:limit], b[:limit]
        if limit is not None and (len(a) < limit or len(b) < limit):
            diffs.append(f"step {step}: fewer than {limit} rows (short run {len(a)}, baseline {len(b)}); row missing")
            continue
        if len(a) != len(b) or not a:
            diffs.append(f"step {step}: row missing (short run has {len(a)} rows, baseline {len(b)})")
            continue
        for x, y in zip(a, b, strict=True):
            if x != y:
                diffs.append(f"step {step}, episode {x[1]}: short run {dict(zip(COLUMNS, x))} vs baseline {y}")
    return diffs


def prefix_kwargs(baseline: Study, out_root: Path, config_path: Path) -> list[dict[str, Any]]:
    """``run_job`` arguments of the short runs: the baseline's, with its budget, outputs and MLflow store replaced."""
    jobs = []
    for task in baseline.tasks:
        for arm in ARMS:
            kwargs = baseline.job_kwargs(task, arm, SEED)
            kwargs.update(
                total_timesteps=TOTAL_STEPS,
                out_dir=str(out_root / "runs" / task / arm / f"seed{SEED}"),
                experiment=EXPERIMENT,
                config_path=str(config_path),
                mlflow_root=str(out_root / "mlflow"),
            )
            jobs.append(kwargs)
    return jobs


def clear_prefix_dir(path: Path) -> None:
    """Deletes the prefix directory so stale runs cannot stand in for the current code.

    Raises:
        ValueError: If ``path`` is not the prefix directory; nothing else is ever deleted.
    """
    if path.resolve() != PREFIX_DIR.resolve():
        raise ValueError(f"refusing to delete {path}; only {PREFIX_DIR} may be cleared")
    # A failed deletion must stop the check, or stale runs could stand in for the current code.
    if path.exists():
        shutil.rmtree(path)


def _queue(baseline: Study, kwargs_list: Sequence[dict[str, Any]]) -> list[Job]:
    queue = []
    for kwargs in kwargs_list:
        task = kwargs["env_id"]
        est = estimate_duration(task, TOTAL_STEPS, [], baseline.step_cost_s(task))
        queue.append(Job(task, kwargs["arm"], kwargs["seed"], Path(kwargs["out_dir"]), kwargs, est))
    return queue


def main(argv: Sequence[str] | None = None) -> int:
    """Trains the short runs, compares them with the baseline, prints one line per run; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schedule", type=Path, help="schedule YAML; without it the baseline's jobs cap applies")
    parser.add_argument("--jobs", type=int, help="concurrency cap for this invocation (overrides the schedule)")
    args = parser.parse_args(argv)

    baseline = load_study(BASELINE_CONFIG)
    kwargs_list = prefix_kwargs(baseline, PREFIX_DIR, ONLINE_CONFIG)
    schedule = Schedule.from_yaml(args.schedule) if args.schedule else Schedule(default_jobs=int(baseline.cfg["jobs"]))
    clear_prefix_dir(PREFIX_DIR)
    queue = _queue(baseline, kwargs_list)
    PREFIX_DIR.mkdir(parents=True, exist_ok=True)
    # Created before any job starts: processes that each find no database race on MLflow's schema migration.
    get_or_create_experiment(EXPERIMENT, PREFIX_DIR / "mlflow")
    run_queue(
        queue,
        run_job,
        schedule,
        PREFIX_DIR / "STOP",
        jobs_override=args.jobs,
        torch_threads=int(baseline.cfg.get("torch_threads", 1)),
        poll_s=float(baseline.cfg.get("poll_s", 30)),
    )

    failed = False
    for kwargs in kwargs_list:
        name = f"{kwargs['env_id']}/{kwargs['arm']}/seed{kwargs['seed']}"
        short = Path(kwargs["out_dir"]) / "eval.csv"
        stored = baseline.run_dir(kwargs["env_id"], kwargs["arm"], kwargs["seed"]) / "eval.csv"
        missing = [str(p) for p in (short, stored) if not p.exists()]
        diffs = [f"missing file {p}" for p in missing] or compare_eval(short, stored)
        failed |= bool(diffs)
        print(f"{name}: {'OK' if not diffs else 'DIFFERS'}", flush=True)
        for d in diffs:
            print(f"    {d}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
