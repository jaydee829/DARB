"""Per-task training budget derived from how many steps the pilot runs needed to converge."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from darb.analysis import iqm, load_eval_curves, steps_to_convergence
from darb.arm_study.config import Study, check_run
from darb.training import RUN_INFO

# Float noise from dividing by the headroom must not push an exact multiple up a whole step.
_REL_TOL = 1e-9


def task_budget(convergence_iqm: Mapping[str, float], multiple: int, headroom: float, cap: int) -> tuple[int, bool]:
    """Budget so the slowest arm converges at ``headroom`` of it, rounded up to a multiple of ``multiple``.

    Returns:
        ``(budget, capped)``; ``capped`` is True when the rule asked for more than ``cap`` and ``cap`` is returned.
    """
    need = max(convergence_iqm.values()) / headroom
    n = max(1, math.ceil(need / multiple * (1 - _REL_TOL)))
    budget = n * multiple
    if budget > cap:
        return cap, True
    return budget, False


def cmd_budget(study: Study, tasks: Sequence[str]) -> None:
    """Writes ``results/budgets.csv``: one row per task from the pilot runs' steps to convergence.

    Raises:
        SystemExit: If any configured seed of any arm lacks a complete run, naming every missing one.
    """
    seeds = [int(s) for s in study.cfg["seeds"]]
    arms = list(study.cfg["arms"])
    missing = [
        f"{task}/{arm}/seed{seed}"
        for task in tasks
        for arm in arms
        for seed in seeds
        if not (study.run_dir(task, arm, seed) / RUN_INFO).exists()
    ]
    if missing:
        raise SystemExit(f"[budget] incomplete pilot runs: {', '.join(missing)}")

    rows = []
    for task in tasks:
        cap = study.budget(task)
        row: dict[str, object] = {"task": task}
        conv: dict[str, float] = {}
        step_costs = []
        for arm in arms:
            dirs = [study.run_dir(task, arm, s) for s in seeds]
            # A pilot made under other settings would freeze a budget that does not describe this config.
            for d, seed in zip(dirs, seeds, strict=True):
                check_run(d, study.job_kwargs(task, arm, seed))
            steps, curves = load_eval_curves(dirs)
            per_seed = [steps_to_convergence(steps, c, cap) for c in curves]
            conv[arm] = iqm(np.array([v for v, _ in per_seed]))
            row[f"{arm}_convergence_iqm"] = conv[arm]
            row[f"{arm}_n_improved"] = sum(ok for _, ok in per_seed)
            for d in dirs:
                info = json.loads((d / RUN_INFO).read_text())
                step_costs.append(info["wall_time_s"] / info["total_timesteps"])
        row["budget"], row["capped"] = task_budget(conv, int(study.cfg["eval_every"]), study.budget_headroom, cap)
        row["pilot_timesteps"] = cap
        row["step_cost_s_mean"] = float(np.mean(step_costs))
        row["step_cost_s_max"] = float(np.max(step_costs))
        rows.append(row)
    study.table(pd.DataFrame(rows), "budgets")
