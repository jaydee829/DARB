"""Applied online weights of finished runs: thinned trajectories and final ratios to the analytic weights (spec 4)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from darb.analysis import bootstrap_iqm
from darb.online import SCHEDULE_FILE, load_schedule


def load_applied_weights(run_dirs: Sequence[Path], max_points: int = 200) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Reads the applied weights of one arm's runs, thinned evenly for plotting.

    A run can have thousands of updates, and a bootstrap band resamples every point at once, so thinning happens here.

    Args:
        run_dirs: Run directories, one per seed.
        max_points: Largest number of updates kept; the first and last are always kept.

    Returns:
        ``(steps, names, applied)``: update steps ``(P,)``, dense component names, and weights ``(n_seeds, P, n)``.

    Raises:
        ValueError: If the runs differ in update steps or dense components.
    """
    schedules = [load_schedule(Path(d) / SCHEDULE_FILE) for d in run_dirs]
    first = schedules[0]
    for d, s in zip(run_dirs, schedules, strict=True):
        if s.names != first.names:
            raise ValueError(f"dense components differ in {d}: {s.names} vs {first.names}")
        if not np.array_equal(s.step, first.step):
            raise ValueError(f"weight update steps differ in {d}")
    n = len(first.step)
    keep = np.linspace(0, n - 1, min(n, max_points)).round().astype(int)
    return first.step[keep], first.names, np.stack([s.applied[keep] for s in schedules])


def weight_ratio_rows(
    task: str, arm: str, applied_final: np.ndarray, names: Sequence[str], analytic: Mapping[str, float]
) -> list[dict]:
    """Final relative weights of an online arm over the analytic ones, one row per dense component after the first.

    Each weight is divided by its run's first dense weight, because a common factor on all weights does not change
    the balance. 1 means the arm ended at the analytic balance.

    Args:
        task: Task name, copied to the rows.
        arm: Arm name, copied to the rows.
        applied_final: Applied weights at the end of training, shape ``(n_seeds, n)``.
        names: Dense component names, in column order.
        analytic: Analytic weight per dense component.

    Returns:
        Rows with the IQM over seeds and its 95% bootstrap interval.
    """
    rows = []
    for i, name in enumerate(names[1:], start=1):
        ratio = (applied_final[:, i] / applied_final[:, 0]) / (analytic[name] / analytic[names[0]])
        point, low, high = bootstrap_iqm(ratio)
        rows.append(
            {
                "task": task,
                "arm": arm,
                "component": name,
                "ratio_iqm": point,
                "ratio_low": low,
                "ratio_high": high,
                "n_seeds": len(ratio),
            }
        )
    return rows
