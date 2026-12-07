"""Schedule-aware job runner for the author's own machine.

Runs (task, arm, seed) training jobs, each in its own spawned process, inside a weekly schedule of windows. A job
starts only if it is expected to finish before a window needs the machine back (ADR-012). A STOP file blocks new
starts while running jobs finish. Local time throughout.
"""

from __future__ import annotations

import datetime as dt
import logging
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

log = logging.getLogger(__name__)

_DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


@dataclass(frozen=True)
class Window:
    """A weekly window with a concurrency cap.

    Attributes:
        days: Weekdays the window starts on (0 = Monday).
        start: Start time of day.
        end: End time of day. ``end <= start`` means the window crosses midnight into the next day.
        max_jobs: Concurrent-job cap; 0 means the machine is needed.
        low_priority: Whether jobs started in this window run at a raised nice value.
    """

    days: frozenset[int]
    start: dt.time
    end: dt.time
    max_jobs: int
    low_priority: bool = False

    @property
    def crosses_midnight(self) -> bool:
        return self.end <= self.start

    def contains(self, t: dt.datetime) -> bool:
        """Whether ``t`` falls inside this window (a crossing window belongs to the day it starts)."""
        tod, day = t.time(), t.weekday()
        if not self.crosses_midnight:
            return day in self.days and self.start <= tod < self.end
        return (day in self.days and tod >= self.start) or ((day - 1) % 7 in self.days and tod < self.end)


@dataclass
class Schedule:
    """Ordered windows plus the cap that applies outside all of them."""

    windows: list[Window] = field(default_factory=list)
    default_jobs: int = 1

    def cap(self, t: dt.datetime) -> tuple[int, bool]:
        """Returns ``(max_jobs, low_priority)`` from the first window containing ``t``, else the default."""
        for w in self.windows:
            if w.contains(t):
                return w.max_jobs, w.low_priority
        return self.default_jobs, False

    def boundaries(self, start: dt.datetime, end: dt.datetime) -> list[dt.datetime]:
        """Every window start or end in ``(start, end]``, sorted and de-duplicated."""
        out: set[dt.datetime] = set()
        # One day back so a crossing window that began yesterday still contributes its end.
        day = start.date() - dt.timedelta(days=1)
        while day <= end.date():
            for w in self.windows:
                if day.weekday() not in w.days:
                    continue
                w_start = dt.datetime.combine(day, w.start)
                w_end = dt.datetime.combine(day + dt.timedelta(days=1 if w.crosses_midnight else 0), w.end)
                out.update(b for b in (w_start, w_end) if start < b <= end)
            day += dt.timedelta(days=1)
        return sorted(out)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Schedule:
        """Loads ``default_jobs`` and ``windows: [{days, start, end, max_jobs, low_priority}]`` (times "HH:MM")."""
        raw = yaml.safe_load(Path(path).read_text())
        windows = [
            Window(
                days=frozenset(_DAYS[str(d).lower()[:3]] for d in w["days"]),
                start=dt.time.fromisoformat(str(w["start"])),
                end=dt.time.fromisoformat(str(w["end"])),
                max_jobs=int(w["max_jobs"]),
                low_priority=bool(w.get("low_priority", False)),
            )
            for w in raw.get("windows", [])
        ]
        return cls(windows=windows, default_jobs=int(raw["default_jobs"]))


def can_start(
    now: dt.datetime,
    duration_s: float,
    running_ends: Sequence[dt.datetime],
    schedule: Schedule,
    jobs_override: int | None = None,
    margin: float = 1.25,
) -> bool:
    """Whether a job of ``duration_s`` may start now without outstaying the schedule.

    Over ``[now, now + margin * duration]`` the cap must admit every job still running at each instant plus this one.
    A cap of 0 is never overridden: the machine is needed.

    Args:
        now: Current local time.
        duration_s: Estimated job duration in seconds.
        running_ends: Projected end of each running job (its start plus ``margin`` times its estimate). A job already
            past its projected end is evidence the estimate was low, so it counts over the whole interval.
        schedule: The weekly schedule.
        jobs_override: Replaces any non-zero cap for this invocation.
        margin: Safety factor on the duration estimate.
    """
    horizon = now + dt.timedelta(seconds=margin * duration_s)
    for t in [now, *schedule.boundaries(now, horizon)]:
        cap = schedule.cap(t)[0]
        effective = 0 if cap == 0 else (jobs_override or cap)
        running = sum(r > t or r <= now for r in running_ends)
        if effective < running + 1:
            return False
    return True


@dataclass(frozen=True)
class Job:
    """One (task, arm, seed) training job; ``kwargs`` go to the job function."""

    task: str
    arm: str
    seed: int
    out_dir: Path
    kwargs: dict[str, Any]
    est_duration_s: float


def estimate_duration(task: str, steps: int, finished_run_jsons: Sequence[dict], step_cost_s: float) -> float:
    """Longest wall time among finished runs of the same task and budget, else ``steps * step_cost_s``."""
    walls = [
        float(r["wall_time_s"])
        for r in finished_run_jsons
        if r.get("env_id") == task and r.get("total_timesteps") == steps
    ]
    return max(walls) if walls else steps * step_cost_s


def parse_seeds(spec: str) -> list[int]:
    """Parses ``"0-4"``, ``"0,3,5"`` or ``"5-9,12"`` into a list of seeds."""
    seeds: list[int] = []
    for part in spec.split(","):
        lo, sep, hi = part.strip().partition("-")
        seeds.extend(range(int(lo), int(hi) + 1) if sep else [int(lo)])
    return seeds


class _Handle(Protocol):
    @property
    def exitcode(self) -> int | None: ...

    def is_alive(self) -> bool: ...


def configure_child(low_priority: bool, torch_threads: int) -> None:
    """Sets the nice value and torch thread count for a job process."""
    import torch

    if low_priority:
        os.nice(10)
    torch.set_num_threads(torch_threads)


def _child_main(fn: Callable[..., Any], kwargs: dict[str, Any], low_priority: bool, torch_threads: int) -> None:
    configure_child(low_priority, torch_threads)
    fn(**kwargs)


def spawn_process(fn: Callable[..., Any], job: Job, low_priority: bool, torch_threads: int) -> _Handle:
    """Default launcher: one spawned process per job (no worker reuse, so nice and threads are per job)."""
    proc = multiprocessing.get_context("spawn").Process(
        target=_child_main, args=(fn, job.kwargs, low_priority, torch_threads)
    )
    proc.start()
    return proc


def run_queue(
    jobs: Sequence[Job],
    fn: Callable[..., Any],
    schedule: Schedule,
    stop_file: Path,
    jobs_override: int | None = None,
    torch_threads: int = 1,
    poll_s: float = 30.0,
    clock: Callable[[], dt.datetime] = dt.datetime.now,
    launch: Callable[[Callable[..., Any], Job, bool, int], _Handle] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    margin: float = 1.25,
) -> list[Job]:
    """Runs jobs within the schedule; returns those that finished successfully in this call.

    Complete jobs (``run.json`` in ``out_dir``) are skipped and stale ``<out_dir>.tmp`` dirs removed. Remaining jobs
    go longest first. No job starts while ``stop_file`` exists or while ``can_start`` is False; running jobs always
    finish. Returns once nothing is left, or the stop file is present and nothing is running. A failed job is logged
    and not retried in this call.

    Args:
        jobs: Jobs to run. ``fn(**job.kwargs)`` must write ``<out_dir>.tmp`` and rename it to ``out_dir`` on success.
        fn: Job function (module-level, for spawn pickling).
        schedule: Weekly schedule of windows.
        stop_file: Presence blocks new starts.
        jobs_override: Overrides any non-zero cap for this call.
        torch_threads: Torch threads per job process.
        poll_s: Seconds between checks while waiting.
        clock: Current local time (injectable for tests).
        launch: ``launch(fn, job, low_priority, torch_threads)`` returning a handle with ``is_alive()`` and
            ``exitcode``; defaults to a spawned process.
        sleep: Wait function (injectable for tests).
        margin: Safety factor on duration estimates; a started job's projected end is ``start + margin * est``.
    """
    launcher = launch or spawn_process
    pending: list[Job] = []
    for job in jobs:
        tmp = job.out_dir.with_name(job.out_dir.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        if not (job.out_dir / "run.json").exists():
            pending.append(job)
    pending.sort(key=lambda j: j.est_duration_s, reverse=True)

    running: list[tuple[Job, _Handle, dt.datetime]] = []
    finished: list[Job] = []
    waiting_for: str | None = None
    while True:
        for entry in [e for e in running if not e[1].is_alive()]:
            running.remove(entry)
            job, handle, _ = entry
            if handle.exitcode == 0:
                finished.append(job)
            else:
                log.error("job %s/%s/seed%d failed (exit %s)", job.task, job.arm, job.seed, handle.exitcode)

        stopping = stop_file.exists()
        if not running and (stopping or not pending):
            return finished

        if stopping:
            reason = f"stop file {stop_file} present; waiting for {len(running)} running job(s)"
        elif not pending:
            reason = f"queue empty; waiting for {len(running)} running job(s)"
        else:
            now = clock()
            ends = [end for _, _, end in running]
            started = None
            for job in pending:
                if can_start(now, job.est_duration_s, ends, schedule, jobs_override, margin):
                    started = job
                    break
            if started is not None:
                pending.remove(started)
                low = schedule.cap(now)[1]
                end = now + dt.timedelta(seconds=margin * started.est_duration_s)
                running.append((started, launcher(fn, started, low, torch_threads), end))
                log.info("started %s/%s/seed%d (projected end %s)", started.task, started.arm, started.seed, end)
                waiting_for = None
                continue
            cap = schedule.cap(now)[0]
            effective = 0 if cap == 0 else (jobs_override or cap)
            if effective < len(running) + 1:
                reason = f"concurrency cap {effective} reached ({len(running)} running)"
            else:
                reason = (
                    f"{len(pending)} pending job(s) would not finish before a coming window lowers the cap "
                    f"(shortest estimate {min(j.est_duration_s for j in pending):.0f} s, margin {margin})"
                )
        if reason != waiting_for:
            log.info("waiting: %s", reason)
            waiting_for = reason
        sleep(poll_s)
