from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from arm_study_fakes import fake_online_outputs, fake_run, write_cfg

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


def test_reused_default_without_runs_names_reused_config(tmp_path):
    _base, study = _reuse_pair(tmp_path, seeds=range(0))
    fill(study, HOPPER, range(2), {"online": 1.5})
    with pytest.raises(FileNotFoundError, match=r"default Hopper-v5.*baseline/config\.yaml"):
        arm_run_dirs(study, HOPPER)


def _written(study: Study) -> set[str]:
    files = (p for p in study.results.rglob("*") if p.is_file() and not p.name.endswith(".meta.json"))
    return {str(p.relative_to(study.results)) for p in files}


BASELINE_FILES = {
    "comparison.csv",
    "seed_blocks.csv",
    "aggregate.csv",
    f"{HOPPER}/learning_curves.png",
    f"{WALKER}/learning_curves.png",
}


def _online_study(tmp_path, tasks: dict[str, Any] | None = None) -> Study:
    """Four arms, two of them online, three seeds; every default run rises by 10, so 10 is the normalization scale."""
    arms = {
        "default": None,
        "analytic": "analytic_raw_weight",
        "online": {"online": {"smoothing_half_life": None}},
        "online_averaged": {"online": {"smoothing_half_life": 20000}},
    }
    comparisons = [
        {"arm": "online", "reference": "analytic", "equivalence_margin": 0.15},
        {"arm": "online_averaged", "reference": "online", "stability": True},
    ]
    over: dict[str, Any] = {"arms": arms, "comparisons": comparisons}
    if tasks:
        over["tasks"] = tasks
    study = load_study(write_cfg(tmp_path, **over))
    for task in study.tasks:
        fill(study, task, range(3), {"default": 10.0, "analytic": 12.0, "online": 12.0, "online_averaged": 11.0})
        raw = study.analytic_weights(task)
        for seed in range(3):
            fake_online_outputs(study, task, "online", seed, [raw["forward"], 2 * raw["ctrl"]], 0.4)
            fake_online_outputs(study, task, "online_averaged", seed, [raw["forward"], raw["ctrl"]], 0.7)
    return study


def test_analyze_writes_pairwise_and_weight_outputs(tmp_path, monkeypatch):
    study = _online_study(tmp_path)
    for seed in range(3):
        fake_run(study, WALKER, "online", seed, np.array([0.0, 10.0, 10.0, 10.0, -5.0]) + 0.1 * seed)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    assert _written(study) == BASELINE_FILES | {
        "pairwise.csv",
        "pairwise_aggregate.csv",
        "weights.csv",
        f"{HOPPER}/weight_trajectories.png",
        f"{WALKER}/weight_trajectories.png",
    }

    pairs = pd.read_csv(study.results / "pairwise.csv").set_index(["task", "arm", "measure"])
    fall = pairs.loc[(WALKER, "online_averaged", "largest_fall")]
    # Trailing means 0, 5, 20/3, 10, 5 fall by 5, half of the default arm's gain of 10.
    assert fall.reference_iqm == pytest.approx(0.5) and fall["diff"] == pytest.approx(-0.5)
    ev = pairs.loc[(HOPPER, "online_averaged", "explained_variance")]
    assert ev["diff"] == pytest.approx(0.3)
    assert (HOPPER, "online", "explained_variance") not in pairs.index

    pooled = pd.read_csv(study.results / "pairwise_aggregate.csv").set_index(["arm", "measure"])
    assert pooled.loc[("online", "norm_auc"), "equivalence_margin"] == 0.15
    assert pooled.loc[("online", "norm_auc"), "n_tasks"] == 2

    weights = pd.read_csv(study.results / "weights.csv").set_index(["task", "arm", "component"])
    assert len(weights) == 4
    assert weights.loc[(WALKER, "online", "ctrl"), "ratio_iqm"] == pytest.approx(2.0)
    assert weights.loc[(WALKER, "online_averaged", "ctrl"), "ratio_iqm"] == pytest.approx(1.0)


def test_analyze_one_task_writes_no_pooled_table(tmp_path, monkeypatch):
    study = _online_study(tmp_path)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, [HOPPER])
    assert (study.results / "pairwise.csv").exists()
    assert not (study.results / "pairwise_aggregate.csv").exists()


@pytest.mark.parametrize("tasks", [[HOPPER], None])
def test_analyze_deletes_stale_pooled_equivalence_table(tmp_path, monkeypatch, tasks):
    study = _online_study(tmp_path)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    pooled = study.results / "pairwise_aggregate.csv"
    assert pooled.exists() and pooled.with_name(pooled.name + ".meta.json").exists()
    if tasks is None:
        # No normalization scale anywhere: the other way the pooled table is skipped.
        for task in study.tasks:
            fill(study, task, range(3), dict.fromkeys(study.cfg["arms"], -1.0))
    cmd_analyze(study, tasks or study.tasks)
    assert not pooled.exists()
    assert not pooled.with_name(pooled.name + ".meta.json").exists()
    assert (study.results / "pairwise.csv").exists()


def test_analyze_without_any_scale_skips_pooled_tables(tmp_path, monkeypatch, capsys):
    study = _online_study(tmp_path)
    for task in study.tasks:
        fill(study, task, range(3), dict.fromkeys(study.cfg["arms"], -1.0))
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    assert "pairwise_aggregate.csv not written" in capsys.readouterr().out
    written = _written(study)
    assert "pairwise.csv" in written
    assert not {"aggregate.csv", "pairwise_aggregate.csv"} & written


def test_analyze_rejects_online_arms_with_different_update_steps(tmp_path, monkeypatch):
    study = _online_study(tmp_path)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    monkeypatch.setattr(Study, "rollout", lambda self, task: 2048)
    for seed in range(3):
        fake_online_outputs(study, HOPPER, "online_averaged", seed, [1.0, 1.0])
    with pytest.raises(ValueError, match="Hopper-v5.*online_averaged.*updated"):
        cmd_analyze(study, [HOPPER])


def test_analyze_without_online_arms_writes_same_files_as_before(tmp_path, monkeypatch):
    study = load_study(write_cfg(tmp_path))
    for task in study.tasks:
        fill(study, task, range(3), {"default": 1.0, "analytic": 2.0})
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    assert _written(study) == BASELINE_FILES


ANT = "Ant-v5"


def _three_task_study(tmp_path) -> Study:
    tasks = {
        HOPPER: {"total_timesteps": 16384},
        WALKER: {"total_timesteps": 32768},
        ANT: {"total_timesteps": 16384},
    }
    return _online_study(tmp_path, tasks)


def _verdict(study: Study) -> pd.Series:
    pooled = pd.read_csv(study.results / "pairwise_aggregate.csv", keep_default_na=False).set_index(["arm", "measure"])
    return pooled.loc[("online", "norm_auc")]


def test_analyze_full_pool_gives_a_verdict(tmp_path, monkeypatch):
    study = _three_task_study(tmp_path)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    row = _verdict(study)
    assert row.equivalent in ("True", "False") and row.unanalyzed_tasks == "" and row.excluded_tasks == ""


def test_analyze_with_tasks_flag_leaves_no_verdict_and_names_the_rest(tmp_path, monkeypatch):
    study = _three_task_study(tmp_path)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, [HOPPER, WALKER])
    row = _verdict(study)
    assert row.equivalent == "" and row.unanalyzed_tasks == ANT and row.n_tasks == 2
    assert row.diff_low_90 != "" and row.diff_high_90 != ""


def test_analyze_with_a_task_without_scale_leaves_no_verdict_and_names_it(tmp_path, monkeypatch):
    study = _three_task_study(tmp_path)
    fill(study, ANT, range(3), dict.fromkeys(study.cfg["arms"], -1.0))
    raw = study.analytic_weights(ANT)
    for seed in range(3):
        fake_online_outputs(study, ANT, "online", seed, [raw["forward"], 2 * raw["ctrl"]], 0.4)
        fake_online_outputs(study, ANT, "online_averaged", seed, [raw["forward"], raw["ctrl"]], 0.7)
    monkeypatch.setattr(commands, "_tracker_figures", lambda *a, **k: None)
    cmd_analyze(study, study.tasks)
    row = _verdict(study)
    assert row.equivalent == "" and row.excluded_tasks == ANT and row.unanalyzed_tasks == ""
