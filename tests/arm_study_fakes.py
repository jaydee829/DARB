"""Fabricated run directories for arm-study tests, so no test has to train."""

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd

from darb.arm_study import SETTINGS_KEYS, Study
from darb.training import RUN_INFO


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
