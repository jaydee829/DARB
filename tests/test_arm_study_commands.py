from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from arm_study_fakes import fake_run, write_cfg

from darb.arm_study import StaleRunError, Study, commands, load_study
from darb.arm_study.commands import arm_run_dirs, cmd_analyze, cmd_train

HOPPER, WALKER = "Hopper-v5", "Walker2d-v5"


def n_points(study: Study, task: str) -> int:
    return study.budget(task) // int(study.cfg["eval_every"]) + 1


def fill(study: Study, task: str, seeds: range, arms: dict[str, float]) -> None:
    """Fake runs whose return rises linearly; ``arms`` maps an arm to its final return."""
    for arm, top in arms.items():
        for seed in seeds:
            n = n_points(study, task)
            fake_run(study, task, arm, seed, [top * i / (n - 1) + 0.1 * seed for i in range(n)])


def test_arm_run_dirs_names_missing_seed(tmp_path):
    study = load_study(write_cfg(tmp_path))
    fill(study, WALKER, range(3), {"default": 1.0})
    for seed in (0, 2):
        fake_run(study, WALKER, "analytic", seed, [0.0, 1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match=r"Walker2d-v5.*analytic.*\[1\]"):
        arm_run_dirs(study, WALKER)


def test_cmd_train_queues_every_task_arm_seed(tmp_path, monkeypatch):
    cfg = yaml.safe_load(write_cfg(tmp_path).read_text())
    cfg["tasks"][HOPPER]["step_cost_s"] = 0.01
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    study = load_study(path)
    fake_run(study, HOPPER, "default", 0, [0.0, 1.0, 2.0], wall_time_s=123.0)
    captured: list[Any] = []
    monkeypatch.setattr(commands, "run_queue", lambda queue, *a, **k: captured.extend(queue))
    monkeypatch.setattr(commands, "get_or_create_experiment", lambda *a, **k: None)
    with pytest.raises(SystemExit, match=r"Walker2d-v5/analytic/seed1"):
        cmd_train(study, study.tasks, [0, 1], None, None)
    assert len(captured) == 7
    assert (HOPPER, "default", 0) not in {(j.task, j.arm, j.seed) for j in captured}
    for job in captured:
        # Hopper has a finished run of the same budget, so its wall time is the estimate for its jobs.
        expected = 123.0 if job.task == HOPPER else study.budget(WALKER) * study.step_cost_s(WALKER)
        assert job.est_duration_s == expected
    assert study.step_cost_s(HOPPER) == 0.01 and study.step_cost_s(WALKER) == 0.001


def test_comparison_and_seed_blocks_have_task_rows(tmp_path, monkeypatch):
    study = load_study(write_cfg(tmp_path))
    for task in study.tasks:
        fill(study, task, range(3), {"default": 1.0, "analytic": 2.0})
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    for name in ("comparison", "seed_blocks"):
        df = pd.read_csv(study.results / f"{name}.csv", comment="#")
        assert df.columns[0] == "task"
        assert df.task.tolist() == study.tasks
    agg = pd.read_csv(study.results / "aggregate.csv", comment="#")
    assert set(agg.metric) == {"auc", "final"}
    assert (study.results / HOPPER / "learning_curves.png").exists()

    (study.results / "aggregate.csv").unlink()
    cmd_analyze(study, [HOPPER])
    assert not (study.results / "aggregate.csv").exists()
    assert pd.read_csv(study.results / "comparison.csv", comment="#").task.tolist() == [HOPPER]


def _reuse_pair(tmp_path, seeds=range(2)):
    base_dir = tmp_path / "baseline"
    base_dir.mkdir()
    base = load_study(write_cfg(base_dir))
    sub = tmp_path / "online"
    sub.mkdir()
    arms = {"default": None, "analytic": "analytic_raw_weight", "online": {"online": {"smoothing_half_life": None}}}
    path = write_cfg(sub, arms=arms, reuse_runs={"config": "../baseline/config.yaml", "arms": ["default", "analytic"]})
    study = load_study(path)
    for task in study.tasks:
        fill(base, task, seeds, {"default": 1.0, "analytic": 2.0})
    return base, study


def test_train_skips_reused_arms(tmp_path, monkeypatch):
    base, study = _reuse_pair(tmp_path)
    captured: list[Any] = []
    monkeypatch.setattr(commands, "run_queue", lambda queue, *a, **k: captured.extend(queue))
    monkeypatch.setattr(commands, "get_or_create_experiment", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        cmd_train(study, study.tasks, [0, 1], None, None)
    assert {j.arm for j in captured} == {"online"}
    assert len(captured) == 4
    assert all(j.kwargs["online"]["smoothing_half_life"] is None and j.kwargs["weights"] == {} for j in captured)
    assert all(not Path(j.out_dir).is_relative_to(base.data) for j in captured)


def test_reused_arms_load_in_arm_run_dirs(tmp_path):
    base, study = _reuse_pair(tmp_path)
    for task in study.tasks:
        fill(study, task, range(2), {"online": 1.5})
        dirs = arm_run_dirs(study, task)
        assert dirs["default"] == [base.run_dir(task, "default", s) for s in range(2)]
        assert dirs["online"] == [study.run_dir(task, "online", s) for s in range(2)]


def test_reused_run_with_other_settings_is_stale(tmp_path):
    _base, study = _reuse_pair(tmp_path)
    for task in study.tasks:
        fill(study, task, range(2), {"online": 1.5})
    changed = yaml.safe_load(study.config_path.read_text())
    changed["eval_episodes"] = 5
    study.config_path.write_text(yaml.safe_dump(changed))
    with pytest.raises(StaleRunError, match="evaluation"):
        arm_run_dirs(load_study(study.config_path), HOPPER)


def test_missing_reused_seed_names_study_and_seed(tmp_path):
    _base, study = _reuse_pair(tmp_path, seeds=range(2))
    fill(study, HOPPER, range(3), {"online": 1.5})
    with pytest.raises(ValueError, match=r"Hopper-v5.*analytic.*baseline/config\.yaml.*\[2\]"):
        arm_run_dirs(study, HOPPER)
