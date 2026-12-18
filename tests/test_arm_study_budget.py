import json

import pandas as pd
import pytest
from arm_study_fakes import fake_run, write_cfg

from darb.arm_study import StaleRunError, load_study
from darb.arm_study.budget import cmd_budget, task_budget
from darb.training import RUN_INFO

HOPPER = "Hopper-v5"


def test_task_budget_rounds_up_to_multiple():
    assert task_budget({"default": 1_000_000, "analytic": 600_000}, 40960, 0.8, 2_990_080) == (1_269_760, False)


def test_task_budget_exact_multiple_not_bumped():
    assert task_budget({"default": 98_304}, 40960, 0.8, 2_990_080) == (122_880, False)


def test_task_budget_capped():
    assert task_budget({"default": 2_800_000}, 40960, 0.8, 2_990_080) == (2_990_080, True)


def test_task_budget_at_least_one_multiple():
    assert task_budget({"default": 0.0}, 40960, 0.8, 2_990_080) == (40_960, False)


def test_task_budget_just_above_multiple_rounds_up():
    assert task_budget({"default": 98_305}, 40960, 0.8, 2_990_080) == (163_840, False)


def _study(tmp_path):
    tasks = {HOPPER: {"total_timesteps": 163_840}}
    return load_study(write_cfg(tmp_path, eval_every=40960, seeds=[100, 101, 102], tasks=tasks))


# The rolling mean peaks at the third eval point (step 81,920), so every seed converges there.
STEP_CURVE = [0.0, 9.0, 20.0, 0.0, 0.0]


def test_cmd_budget_refuses_missing_seed(tmp_path):
    study = _study(tmp_path)
    for arm in study.cfg["arms"]:
        for seed in (100, 101, 102):
            if (arm, seed) != ("analytic", 101):
                fake_run(study, HOPPER, arm, seed, STEP_CURVE)
    with pytest.raises(SystemExit, match=r"Hopper-v5/analytic/seed101"):
        cmd_budget(study, [HOPPER])
    assert not (study.results / "budgets.csv").exists()


def test_cmd_budget_writes_row(tmp_path):
    study = _study(tmp_path)
    for arm in study.cfg["arms"]:
        for seed in (100, 101, 102):
            fake_run(study, HOPPER, arm, seed, STEP_CURVE, wall_time_s=2.0)
    cmd_budget(study, [HOPPER])
    row = pd.read_csv(study.results / "budgets.csv").iloc[0]
    assert row["default_convergence_iqm"] == 81_920
    assert row["budget"] == 122_880
    assert not row["capped"]
    assert row["default_n_improved"] == 3
    assert row["pilot_timesteps"] == 163_840
    assert row["step_cost_s_mean"] == pytest.approx(2.0 / 163_840)
    assert row["step_cost_s_max"] == pytest.approx(2.0 / 163_840)


def test_cmd_budget_refuses_stale_run(tmp_path):
    study = _study(tmp_path)
    for arm in study.cfg["arms"]:
        for seed in (100, 101, 102):
            fake_run(study, HOPPER, arm, seed, STEP_CURVE)
    info = study.run_dir(HOPPER, "default", 100) / RUN_INFO
    info.write_text(json.dumps({**json.loads(info.read_text()), "total_timesteps": 1}))
    with pytest.raises(StaleRunError):
        cmd_budget(study, [HOPPER])
    assert not (study.results / "budgets.csv").exists()


def test_cmd_budget_counts_never_improved_seed_at_pilot_length(tmp_path):
    study = _study(tmp_path)
    for arm in study.cfg["arms"]:
        for seed in (100, 101, 102):
            flat = [5.0, 4.0, 3.0, 2.0, 1.0]
            fake_run(study, HOPPER, arm, seed, flat if (arm, seed) == ("default", 102) else STEP_CURVE)
    cmd_budget(study, [HOPPER])
    row = pd.read_csv(study.results / "budgets.csv").iloc[0]
    assert row["default_n_improved"] == 2
    assert row["analytic_n_improved"] == 3
    # The unimproved seed counts at the pilot length (163,840), pulling the 3-seed IQM above 81,920.
    assert row["default_convergence_iqm"] > 81_920


def test_cmd_budget_step_cost_mean_and_max(tmp_path):
    study = _study(tmp_path)
    for arm in study.cfg["arms"]:
        for seed in (100, 101, 102):
            slow = (arm, seed) == ("analytic", 102)
            fake_run(study, HOPPER, arm, seed, STEP_CURVE, wall_time_s=8.0 if slow else 2.0)
    cmd_budget(study, [HOPPER])
    row = pd.read_csv(study.results / "budgets.csv").iloc[0]
    assert row["step_cost_s_max"] == pytest.approx(8.0 / 163_840)
    assert row["step_cost_s_mean"] == pytest.approx((5 * 2.0 + 8.0) / 6 / 163_840)
