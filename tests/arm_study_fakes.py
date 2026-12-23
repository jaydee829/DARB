"""Fabricated run directories for arm-study tests, so no test has to train."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from darb.arm_study import SETTINGS_KEYS, Study
from darb.callbacks import VALUE_DIAGNOSTICS
from darb.online import SCHEDULE_FILE, WeightSchedule, save_schedule
from darb.training import RUN_INFO

ROOT = Path(__file__).resolve().parents[1]
ANALYTIC_CSV = ROOT / "studies/analytic_gradients/results/analytic_bounds.csv"


def write_cfg(tmp_path: Path, **over: Any) -> Path:
    cfg: dict[str, Any] = {
        "experiment": "t",
        "analytic_csv": str(ANALYTIC_CSV),
        "arms": {"default": None, "analytic": "analytic_raw_weight"},
        "seeds": [0, 1],
        "n_envs": 4,
        "ppo_kwargs": {"n_steps": 1024},
        "eval_every": 8192,
        "eval_episodes": 2,
        "half_life": 10000,
        "jobs": 1,
        "step_cost_s": 0.001,
        "tracker_plot_arm": "default",
        "tracker_plot_variant": "all",
        "tasks": {"Hopper-v5": {"total_timesteps": 16384}, "Walker2d-v5": {"total_timesteps": 32768}},
    }
    cfg.update(over)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def fake_run(
    study: Study,
    task: str,
    arm: str,
    seed: int,
    returns: Sequence[float] | np.ndarray,
    wall_time_s: float = 1.0,
) -> None:
    """Writes a complete run dir: ``run.json`` matching the config and an ``eval.csv`` with one row per eval step.

    ``returns`` holds the mean return at steps ``0, eval_every, ..., budget``.
    """
    kwargs = study.job_kwargs(task, arm, seed)
    out = study.run_dir(task, arm, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / RUN_INFO).write_text(json.dumps({**{k: kwargs[k] for k in SETTINGS_KEYS}, "wall_time_s": wall_time_s}))
    step = int(study.cfg["eval_every"])
    steps = np.arange(len(returns)) * step
    assert steps[-1] == study.budget(task), "returns must cover steps 0..budget"
    pd.DataFrame({"step": steps, "episode": 0, "seed": 0, "return": np.asarray(returns, dtype=float)}).to_csv(
        out / "eval.csv", index=False
    )


def write_schedule(
    run_dir: Path, step: np.ndarray, names: Sequence[str], applied: np.ndarray, k_gym: Sequence[float] | None = None
) -> None:
    """Writes a weight schedule whose applied weights are ``applied``, shape ``(U, n)``; the statistics are zeros."""
    run_dir.mkdir(parents=True, exist_ok=True)
    zeros = np.zeros_like(applied)
    default = np.ones(len(names)) if k_gym is None else np.asarray(k_gym, dtype=float)
    schedule = WeightSchedule(list(names), default, step, zeros, zeros, zeros, applied, applied)
    save_schedule(schedule, run_dir / SCHEDULE_FILE)


def fake_online_outputs(
    study: Study, task: str, arm: str, seed: int, final: Sequence[float], explained_variance: float = 0.5
) -> None:
    """Adds an online run's extra files: forward and control weights moving from 1 to ``final``, and diagnostics."""
    step = np.arange(0, study.budget(task) + 1, study.rollout(task))
    share = (step / step[-1])[:, None]
    out = study.run_dir(task, arm, seed)
    write_schedule(out, step, ["forward", "ctrl"], 1 + share * (np.asarray(final) - 1), k_gym=[1.0, 0.001])
    pd.DataFrame({"step": step[1:], "explained_variance": explained_variance}).to_csv(
        out / VALUE_DIAGNOSTICS, index=False
    )
