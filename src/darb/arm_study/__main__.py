"""Command line for arm-comparison studies.

Usage: ``uv run python -m darb.arm_study <command> --config studies/<name>/config.yaml``.

Commands: ``train`` (runner jobs, one MLflow run each), ``analyze`` (comparison tables and figures from the run
directories, never from MLflow), ``timing`` (tracker and evaluation overhead), ``budget`` (training budget from pilot
runs), ``replay`` (alternative weight rules on stored tracker logs; not part of ``all``) and ``all``, which runs
train, analyze and timing in that order.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

from darb.arm_study.budget import cmd_budget
from darb.arm_study.commands import cmd_analyze, cmd_train
from darb.arm_study.config import load_study
from darb.arm_study.replay import cmd_replay
from darb.arm_study.timing import cmd_timing
from darb.runner import parse_seeds


def main(argv: Sequence[str] | None = None) -> None:
    """Parses arguments and runs one command, or train, analyze and timing in order for ``all``."""
    parser = argparse.ArgumentParser(prog="darb.arm_study", description=__doc__)
    parser.add_argument("command", choices=["train", "analyze", "timing", "budget", "replay", "all"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tasks", help="comma-separated env ids (default: every task in the config)")
    parser.add_argument("--seeds", help="seed list for train, e.g. 0-4 or 0,3 (default: the config's seeds)")
    parser.add_argument("--jobs", type=int, help="concurrency cap for this invocation (overrides the schedule)")
    parser.add_argument("--schedule", type=Path, help="schedule YAML; without it the config's jobs cap always applies")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    study = load_study(args.config)
    requested = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else study.tasks
    # dict.fromkeys drops repeats, which would otherwise queue a task's jobs twice.
    tasks = list(dict.fromkeys(requested))
    unknown = [t for t in tasks if t not in study.tasks]
    if unknown:
        raise SystemExit(f"unknown task(s) {unknown}; the config has {study.tasks}")
    seeds = parse_seeds(args.seeds) if args.seeds else [int(s) for s in study.cfg["seeds"]]
    # Built here, after the module-level names are resolved, so tests can replace the command functions.
    commands = {
        "train": lambda: cmd_train(study, tasks, seeds, args.jobs, args.schedule),
        "analyze": lambda: cmd_analyze(study, tasks),
        "timing": lambda: cmd_timing(study, tasks),
        "budget": lambda: cmd_budget(study, tasks),
        "replay": lambda: cmd_replay(study, tasks),
    }
    for name in ["train", "analyze", "timing"] if args.command == "all" else [args.command]:
        print(f"[arm_study] {name}", flush=True)
        commands[name]()


if __name__ == "__main__":
    main()
