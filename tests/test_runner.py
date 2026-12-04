import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from darb import runner
from darb.runner import Job, Schedule, Window, can_start, estimate_duration, parse_seeds, run_queue

T = dt.time
ALL = frozenset(range(7))
FRI = dt.datetime(2026, 12, 4)  # a Friday
MON = dt.datetime(2026, 12, 7)


def at(day: dt.datetime, hh: int, mm: int = 0) -> dt.datetime:
    return day.replace(hour=hh, minute=mm)


def test_cap_first_matching_window_and_default() -> None:
    s = Schedule([Window(ALL, T(8), T(18), 2), Window(ALL, T(0), T(23, 59), 5, True)], default_jobs=3)
    assert s.cap(at(MON, 9)) == (2, False)
    assert s.cap(at(MON, 20)) == (5, True)
    assert Schedule([], default_jobs=3).cap(at(MON, 9)) == (3, False)


def test_window_crossing_midnight() -> None:
    s = Schedule([Window(frozenset({4}), T(22), T(6), 6)], default_jobs=1)
    assert s.cap(at(FRI + dt.timedelta(days=1), 3))[0] == 6
    assert s.cap(at(FRI, 3))[0] == 1
    assert s.cap(at(FRI, 23))[0] == 6


def zero_from_eight() -> Schedule:
    return Schedule([Window(ALL, T(8), T(18), 0)], default_jobs=4)


def test_can_start_blocks_job_that_would_cross_into_zero_window() -> None:
    now = at(MON, 7)
    assert not can_start(now, 3600, [], zero_from_eight())
    assert can_start(now, 1800, [], zero_from_eight())


def day_night() -> Schedule:
    return Schedule([Window(ALL, T(8), T(20), 2), Window(ALL, T(20), T(8), 6)], default_jobs=1)


def test_can_start_allows_running_on_into_admitting_window() -> None:
    now = at(MON, 6)
    one = [at(MON, 7)]
    assert can_start(now, 4 * 3600, one, day_night())
    two = [at(MON, 9), at(MON, 10)]
    assert not can_start(now, 4 * 3600, two, day_night())


def test_overrunning_job_still_counts() -> None:
    s = Schedule([], default_jobs=1)
    now = at(MON, 12)
    assert not can_start(now, 60, [now], s)


def test_jobs_override_never_overrides_zero() -> None:
    now = at(MON, 7)
    assert not can_start(now, 3600, [], zero_from_eight(), jobs_override=8)
    assert can_start(at(MON, 9), 60, [at(MON, 9, 30)], Schedule([], 1), jobs_override=2)


def test_estimate_duration_prefers_finished_runs() -> None:
    runs = [
        {"env_id": "Hopper", "total_timesteps": 100, "wall_time_s": 5.0},
        {"env_id": "Hopper", "total_timesteps": 100, "wall_time_s": 9.0},
        {"env_id": "Ant", "total_timesteps": 100, "wall_time_s": 50.0},
        {"env_id": "Hopper", "total_timesteps": 200, "wall_time_s": 70.0},
    ]
    assert estimate_duration("Hopper", 100, runs, 0.1) == 9.0
    assert estimate_duration("Hopper", 300, runs, 0.1) == pytest.approx(30.0)


def test_parse_seeds() -> None:
    assert parse_seeds("0-4") == [0, 1, 2, 3, 4]
    assert parse_seeds("0,3,5") == [0, 3, 5]
    assert parse_seeds("5-9,12") == [5, 6, 7, 8, 9, 12]


class FakeClock:
    def __init__(self) -> None:
        self.t = at(MON, 12)

    def __call__(self) -> dt.datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += dt.timedelta(seconds=s)


class FakeHandle:
    def __init__(self, clock: FakeClock, run_s: float, exitcode: int = 0) -> None:
        self.clock, self.done_at, self.exitcode = clock, clock.t + dt.timedelta(seconds=run_s), exitcode

    def is_alive(self) -> bool:
        return self.clock.t < self.done_at


def make_job(tmp_path: Path, seed: int, dur: float = 10.0, arm: str = "a") -> Job:
    return Job("Hopper", arm, seed, tmp_path / f"{arm}_{seed}", {"seed": seed}, dur)


def test_run_queue_skips_complete_and_reruns_tmp(tmp_path: Path) -> None:
    done, stale = make_job(tmp_path, 0), make_job(tmp_path, 1)
    done.out_dir.mkdir()
    (done.out_dir / "run.json").write_text(json.dumps({}))
    tmp = stale.out_dir.with_name(stale.out_dir.name + ".tmp")
    tmp.mkdir()
    clock, launched = FakeClock(), []

    def launch(fn: Any, job: Job, low: bool, threads: int) -> FakeHandle:
        launched.append(job.seed)
        return FakeHandle(clock, job.est_duration_s)

    out = run_queue(
        [done, stale],
        print,
        Schedule([], 2),
        tmp_path / "STOP",
        poll_s=1,
        clock=clock,
        launch=launch,
        sleep=clock.sleep,
    )
    assert launched == [1] and [j.seed for j in out] == [1]
    assert not tmp.exists()


def test_stop_file_blocks_new_starts_lets_running_finish(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    clock, launched = FakeClock(), []

    def launch(fn: Any, job: Job, low: bool, threads: int) -> FakeHandle:
        launched.append(job.seed)
        stop.write_text("")
        return FakeHandle(clock, 30)

    jobs = [make_job(tmp_path, s) for s in range(3)]
    out = run_queue(jobs, print, Schedule([], 1), stop, poll_s=5, clock=clock, launch=launch, sleep=clock.sleep)
    assert len(launched) == 1 and len(out) == 1
    assert clock.t >= at(MON, 12) + dt.timedelta(seconds=30)


def test_run_queue_longest_first_and_failure_not_retried(tmp_path: Path) -> None:
    clock, launched = FakeClock(), []

    def launch(fn: Any, job: Job, low: bool, threads: int) -> FakeHandle:
        launched.append(job.seed)
        return FakeHandle(clock, 5, exitcode=1 if job.seed == 2 else 0)

    jobs = [make_job(tmp_path, 0, 10), make_job(tmp_path, 1, 99), make_job(tmp_path, 2, 50)]
    out = run_queue(
        jobs, print, Schedule([], 1), tmp_path / "STOP", poll_s=1, clock=clock, launch=launch, sleep=clock.sleep
    )
    assert launched == [1, 2, 0]
    assert sorted(j.seed for j in out) == [0, 1]


def test_configure_child_sets_nice_and_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[Any] = []
    monkeypatch.setattr(runner.os, "nice", lambda n: calls.append(("nice", n)))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(("threads", n)))
    runner.configure_child(True, 3)
    runner.configure_child(False, 1)
    assert calls == [("nice", 10), ("threads", 3), ("threads", 1)]


def test_schedule_from_yaml(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    p.write_text(
        "default_jobs: 2\nwindows:\n  - {days: [fri, sat], start: '22:00', end: '06:00', max_jobs: 6, low_priority: true}\n"
    )
    s = Schedule.from_yaml(p)
    assert s.default_jobs == 2 and s.windows[0].days == frozenset({4, 5}) and s.windows[0].low_priority


def two_then_one() -> Schedule:
    return Schedule([Window(ALL, T(11), T(23), 1)], default_jobs=2)


def test_run_queue_projects_running_end_with_margin(tmp_path: Path) -> None:
    # A (10 h) starts at 00:00. Its projected end is 12:30, not 10:00, so B (10 h) must not start at 01:00: at the
    # 11:00 drop to one job, A may still be running inside its own margin.
    a, b = make_job(tmp_path, 0, 10 * 3600, arm="a"), make_job(tmp_path, 1, 10 * 3600, arm="b")
    clock, starts = FakeClock(), []
    clock.t = at(MON, 0)

    def launch(fn: Any, job: Job, low: bool, threads: int) -> FakeHandle:
        starts.append((job.arm, clock.t))
        return FakeHandle(clock, 11 * 3600)

    run_queue(
        [a, b], print, two_then_one(), tmp_path / "STOP", poll_s=3600, clock=clock, launch=launch, sleep=clock.sleep
    )
    assert starts[0] == ("a", at(MON, 0))
    assert starts[1][1] >= at(MON, 11)


def test_can_start_margin_example() -> None:
    a_end = at(MON, 0) + dt.timedelta(hours=1.25 * 10)
    assert not can_start(at(MON, 1), 10 * 3600, [a_end], two_then_one())
    # Without the margin on A's end, B would have been admitted.
    assert can_start(at(MON, 1), 10 * 3600, [at(MON, 10)], two_then_one())


def test_overrunning_job_counts_over_whole_interval() -> None:
    # Cap 2 now, 1 from 11:00. A was projected to end at 09:00 but is still running at 10:00: assume it outlasts 11:00.
    now = at(MON, 10)
    assert not can_start(now, 2 * 3600, [at(MON, 9)], two_then_one())
    # A job that fits before 11:00 is fine: the cap is 2 until then.
    assert can_start(now, 1800, [at(MON, 9)], two_then_one())


def test_run_queue_logs_wait_reason_once_per_change(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    clock = FakeClock()

    def launch(fn: Any, job: Job, low: bool, threads: int) -> FakeHandle:
        return FakeHandle(clock, 50)

    jobs = [make_job(tmp_path, s) for s in range(2)]
    with caplog.at_level("INFO", logger="darb.runner"):
        run_queue(
            jobs, print, Schedule([], 1), tmp_path / "STOP", poll_s=1, clock=clock, launch=launch, sleep=clock.sleep
        )
    waits = [r.getMessage() for r in caplog.records if r.getMessage().startswith("waiting")]
    assert waits == [
        "waiting: concurrency cap 1 reached (1 running)",
        "waiting: queue empty; waiting for 1 running job(s)",
    ]
