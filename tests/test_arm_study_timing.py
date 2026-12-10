from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from arm_study_fakes import write_cfg

from darb.arm_study import load_study, timing
from darb.arm_study.timing import cmd_timing, project_overhead, project_peak_rss
from darb.callbacks import SUMMARY_TIMING

HOPPER, WALKER = "Hopper-v5", "Walker2d-v5"


def test_project_overhead_exact():
    rows = 2048 * np.array([1, 2, 3, 4], dtype=float)
    out = project_overhead(15.02048, 10.0, 32768, rows, 1e-6 * rows, 2048, 4, 65536)
    assert out["fit_slope_s_per_row"] == pytest.approx(1e-6, rel=1e-9)
    assert out["fit_intercept_s"] == pytest.approx(0.0, abs=1e-9)
    assert out["summary_s_total"] == pytest.approx(0.02048, rel=1e-9)
    assert out["projected_overhead_frac"] == pytest.approx(0.5036864, rel=1e-9)


def test_project_overhead_at_measured_length_matches_measured():
    rows = 1024 * np.arange(1, 6, dtype=float)
    out = project_overhead(13.7, 10.0, 5 * 1024 * 4, rows, 0.003 + 2e-6 * rows, 1024, 4, 5 * 1024 * 4)
    assert out["projected_overhead_frac"] == pytest.approx(13.7 / 10.0 - 1, rel=1e-9)


def test_timing_keeps_other_tasks_rows(tmp_path, monkeypatch):
    study = load_study(write_cfg(tmp_path))
    walker = {"task": WALKER, "arm": "default", "seed": 0, "total_timesteps": 1, "peak_rss_mb": 7.0}
    study.table(pd.DataFrame([walker]), "timing")

    def fake_child(fn_name: str, kwargs: dict[str, Any], out_json: Path) -> dict[str, Any]:
        run_dir = Path(kwargs["out_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        if fn_name == "run_job":
            rows = 1024 * np.arange(1, 5)
            pd.DataFrame({"rows": rows, "summary_s": 1e-6 * rows}).to_csv(run_dir / SUMMARY_TIMING, index=False)
            return {"run_dir": str(run_dir), "wall_time_s": 15.0, "peak_rss_mb": 900.0}
        return {"run_dir": str(run_dir), "wall_time_s": 10.0, "peak_rss_mb": 800.0}

    monkeypatch.setattr(timing, "_run_child", fake_child)
    cmd_timing(study, [HOPPER])
    df = pd.read_csv(study.results / "timing.csv")
    assert list(df.task) == [HOPPER, WALKER]
    assert df.iloc[1].peak_rss_mb == 7.0
    hop = df.iloc[0]
    assert hop.overhead_frac == pytest.approx(0.5)
    assert hop.peak_rss_mb == 900.0 and hop.peak_rss_mb_without == 800.0
    assert hop.projected_timesteps == study.budget(HOPPER)
    assert hop.projected_peak_rss_mb == pytest.approx(
        project_peak_rss(900.0, 800.0, hop.total_timesteps, hop.projected_timesteps)
    )
    assert bool(hop.over_limit) == (hop.projected_overhead_frac > study.overhead_limit)


def test_project_peak_rss_exact():
    assert project_peak_rss(900.0, 600.0, 983_040, 2_990_080) == pytest.approx(600 + 300 * 2_990_080 / 983_040)


def test_project_overhead_needs_two_samples():
    with pytest.raises(ValueError, match="at least 2"):
        project_overhead(15.0, 10.0, 32768, np.array([2048.0]), np.array([1e-3]), 2048, 4, 65536)


def _fake_child(fail_on: str | None = None):
    def fake_child(fn_name: str, kwargs: dict[str, Any], out_json: Path) -> dict[str, Any]:
        if fail_on and fail_on in str(kwargs["out_dir"]):
            raise RuntimeError("boom")
        run_dir = Path(kwargs["out_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        if fn_name == "run_job":
            rows = 1024 * np.arange(1, 5)
            pd.DataFrame({"rows": rows, "summary_s": 1e-6 * rows}).to_csv(run_dir / SUMMARY_TIMING, index=False)
            return {"run_dir": str(run_dir), "wall_time_s": 15.0, "peak_rss_mb": 900.0}
        return {"run_dir": str(run_dir), "wall_time_s": 10.0, "peak_rss_mb": 800.0}

    return fake_child


def test_timing_writes_after_each_task(tmp_path, monkeypatch):
    study = load_study(write_cfg(tmp_path))
    monkeypatch.setattr(timing, "_run_child", _fake_child(fail_on=f"timing/{WALKER}"))
    with pytest.raises(RuntimeError, match="boom"):
        cmd_timing(study, [HOPPER, WALKER])
    assert list(pd.read_csv(study.results / "timing.csv").task) == [HOPPER]
