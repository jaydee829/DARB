from datetime import datetime
from pathlib import Path

import pytest
import yaml

from darb.arm_study import load_study
from darb.runner import Schedule

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "studies/stage2_pilot"
BASELINE = ROOT / "studies/stage2_baseline"
TASKS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
BUDGET = 2_990_080


def test_pilot_config_values():
    study = load_study(PILOT / "config.yaml")
    assert study.tasks == TASKS
    assert study.cfg["seeds"] == [100, 101, 102]
    assert all(study.budget(t) == BUDGET for t in TASKS)
    assert all(study.timing_timesteps(t) == 983_040 for t in TASKS)
    assert all(study.rollout(t) == 8192 for t in TASKS)
    expected = {
        "eval_every": 40960,
        "eval_episodes": 5,
        "final_eval_episodes": 30,
        "half_life": 100000,
        "n_envs": 4,
        "ppo_kwargs": {},
        "budget_headroom": 0.8,
        "overhead_limit": 0.5,
        "extra_block_width": 0.25,
        "tracker_plot_every": 40960,
        "experiment": "stage2_pilot",
    }
    for key, value in expected.items():
        assert study.cfg[key] == value, key
    weights = study.job_kwargs("Ant-v5", "analytic", 100)["weights"]
    assert weights == pytest.approx({"forward": 0.5200178472, "ctrl": 0.5929500635, "contact": 0.1547656428})


def test_baseline_refuses_until_budgets_copied():
    with pytest.raises(ValueError, match="placeholder") as exc:
        load_study(BASELINE / "config.yaml")
    assert all(t in str(exc.value) for t in TASKS)


def test_baseline_shares_pilot_settings(tmp_path):
    cfg = yaml.safe_load((BASELINE / "config.yaml").read_text())
    for spec in cfg["tasks"].values():
        spec["total_timesteps"] = BUDGET
    cfg["analytic_csv"] = str((BASELINE / cfg["analytic_csv"]).resolve())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    baseline, pilot = load_study(path), load_study(PILOT / "config.yaml")
    assert baseline.cfg["seeds"] == list(range(15))
    assert baseline.cfg["experiment"] == "stage2_baseline"
    pilot_cfg = yaml.safe_load((PILOT / "config.yaml").read_text())
    pilot_cfg["analytic_csv"] = cfg["analytic_csv"]
    pilot_cfg["tasks"] = {t: {} for t in pilot_cfg["tasks"]}
    cfg_shared = {**cfg, "tasks": {t: {} for t in cfg["tasks"]}}
    skip = {"experiment", "seeds"}
    assert {k: v for k, v in pilot_cfg.items() if k not in skip} == {
        k: v for k, v in cfg_shared.items() if k not in skip
    }
    own = {"out_dir", "experiment", "config_path"}
    for task in TASKS:
        for arm in pilot.cfg["arms"]:
            a = {k: v for k, v in pilot.job_kwargs(task, arm, 100).items() if k not in own}
            b = {k: v for k, v in baseline.job_kwargs(task, arm, 100).items() if k not in own}
            assert a == b, (task, arm)


def test_schedules():
    pilot = Schedule.from_yaml(PILOT / "schedule.yaml")
    assert pilot == Schedule.from_yaml(BASELINE / "schedule.yaml")
    cases = [
        (datetime(2026, 12, 8, 10, 0), 1, (2, True)),
        (datetime(2026, 12, 11, 16, 59), 4, (2, True)),
        (datetime(2026, 12, 8, 17, 0), 1, (4, False)),
        (datetime(2026, 12, 7, 5, 59), 0, (4, False)),
        (datetime(2026, 12, 12, 10, 0), 5, (4, False)),
    ]
    for when, weekday, cap in cases:
        assert when.weekday() == weekday
        assert pilot.cap(when) == cap, when
