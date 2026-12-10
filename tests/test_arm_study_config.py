import json

import pytest
from arm_study_fakes import write_cfg

from darb.arm_study import SETTINGS_KEYS, StaleRunError, check_run, load_study


def test_job_kwargs_per_task(tmp_path):
    study = load_study(write_cfg(tmp_path))
    assert study.tasks == ["Hopper-v5", "Walker2d-v5"]
    kw = study.job_kwargs("Walker2d-v5", "analytic", 3)
    assert kw["env_id"] == "Walker2d-v5"
    assert kw["total_timesteps"] == 32768
    assert kw["seed"] == 3
    assert kw["weights"]["forward"] == pytest.approx(0.9948170679)
    assert kw["weights"]["ctrl"] == pytest.approx(0.3018145622)
    assert kw["out_dir"].endswith("runs/Walker2d-v5/analytic/seed3")
    assert kw["env_kwargs"] == {}
    assert study.job_kwargs("Walker2d-v5", "default", 0)["weights"] is None


def test_placeholder_budget_refused(tmp_path):
    tasks = {"Hopper-v5": {"total_timesteps": 16384}, "Ant-v5": {"total_timesteps": None}}
    tasks["Walker2d-v5"] = {"total_timesteps": None}
    with pytest.raises(ValueError, match="placeholder") as exc:
        load_study(write_cfg(tmp_path, tasks=tasks))
    assert "Ant-v5" in str(exc.value) and "Walker2d-v5" in str(exc.value)
    assert not (tmp_path / "data").exists()


def test_budget_must_be_eval_multiple(tmp_path):
    load_study(write_cfg(tmp_path, tasks={"Hopper-v5": {"total_timesteps": 16384}}))
    with pytest.raises(ValueError, match="Hopper-v5"):
        load_study(write_cfg(tmp_path, tasks={"Hopper-v5": {"total_timesteps": 12288}}))
    with pytest.raises(ValueError, match="eval_every"):
        load_study(write_cfg(tmp_path, eval_every=6144, tasks={"Hopper-v5": {"total_timesteps": 12288}}))


def test_tracker_plot_every_must_be_whole_rollouts(tmp_path):
    assert load_study(write_cfg(tmp_path, tracker_plot_every=8192)).tracker_plot_every("Hopper-v5") == 8192
    for bad in (0, -8192, 10000):
        with pytest.raises(ValueError, match="tracker_plot_every"):
            load_study(write_cfg(tmp_path, tracker_plot_every=bad))
    study = load_study(write_cfg(tmp_path))
    assert study.rollout("Hopper-v5") == 4096
    assert study.tracker_plot_every("Hopper-v5") == study.rollout("Hopper-v5")


def test_old_single_task_keys_rejected(tmp_path):
    with pytest.raises(ValueError, match="env_id") as exc:
        load_study(write_cfg(tmp_path, env_id="Hopper-v5"))
    assert "tasks" in str(exc.value)


def test_unknown_task_in_analytic_csv(tmp_path):
    study = load_study(write_cfg(tmp_path, tasks={"Nope-v0": {"total_timesteps": 16384}}))
    with pytest.raises(ValueError, match="Nope-v0"):
        study.arm_weights("Nope-v0", "analytic")


def test_per_task_overrides_and_defaults(tmp_path):
    tasks = {
        "Hopper-v5": {"total_timesteps": 16384, "step_cost_s": 0.5, "timing_timesteps": 4096},
        "Walker2d-v5": {"total_timesteps": 8192},
    }
    study = load_study(write_cfg(tmp_path, tasks=tasks, timing_timesteps=2048))
    assert study.step_cost_s("Hopper-v5") == 0.5
    assert study.step_cost_s("Walker2d-v5") == 0.001
    assert study.timing_timesteps("Hopper-v5") == 4096
    assert study.timing_timesteps("Walker2d-v5") == 2048
    assert load_study(write_cfg(tmp_path)).timing_timesteps("Walker2d-v5") == 32768


def test_settings_store_analytic_csv_relative_to_repo_root(tmp_path):
    study = load_study(write_cfg(tmp_path))
    kwargs = study.job_kwargs("Hopper-v5", "default", 0)
    rel = kwargs["tracker"]["analytic_csv"]
    assert rel == "studies/analytic_gradients/results/analytic_bounds.csv"
    # The stored relative path matches wherever the checkout lives; an absolute one from elsewhere does not.
    stored = {k: kwargs[k] for k in SETTINGS_KEYS}
    (tmp_path / "run.json").write_text(json.dumps(stored))
    check_run(tmp_path, kwargs)
    stored["tracker"] = {**stored["tracker"], "analytic_csv": "/old/checkout/" + rel}
    (tmp_path / "run.json").write_text(json.dumps(stored))
    with pytest.raises(StaleRunError, match="tracker"):
        check_run(tmp_path, kwargs)


def test_stale_run_detected_per_task(tmp_path):
    old = load_study(write_cfg(tmp_path))
    kw = old.job_kwargs("Hopper-v5", "default", 0)
    (tmp_path / "run.json").write_text(json.dumps({k: kw[k] for k in SETTINGS_KEYS}))
    other = load_study(
        write_cfg(tmp_path, tasks={"Hopper-v5": {"total_timesteps": 16384}, "Walker2d-v5": {"total_timesteps": 40960}})
    )
    check_run(tmp_path, other.job_kwargs("Hopper-v5", "default", 0))
    changed = load_study(
        write_cfg(tmp_path, tasks={"Hopper-v5": {"total_timesteps": 24576}, "Walker2d-v5": {"total_timesteps": 32768}})
    )
    with pytest.raises(StaleRunError, match="total_timesteps"):
        check_run(tmp_path, changed.job_kwargs("Hopper-v5", "default", 0))


def test_task_ppo_kwargs_override_study_level(tmp_path):
    tasks = {
        "Hopper-v5": {"total_timesteps": 16384},
        "Walker2d-v5": {"total_timesteps": 32768, "ppo_kwargs": {"n_steps": 512, "gamma": 0.98}},
    }
    study = load_study(write_cfg(tmp_path, tasks=tasks, ppo_kwargs={"n_steps": 1024, "batch_size": 32}))
    assert study.ppo_kwargs("Hopper-v5") == {"n_steps": 1024, "batch_size": 32}
    assert study.ppo_kwargs("Walker2d-v5") == {"n_steps": 512, "batch_size": 32, "gamma": 0.98}
    assert study.job_kwargs("Walker2d-v5", "default", 0)["ppo_kwargs"] == study.ppo_kwargs("Walker2d-v5")
    assert study.rollout("Hopper-v5") == 4096
    assert study.rollout("Walker2d-v5") == 2048
    # The plot spacing defaults to each task's own rollout.
    assert study.tracker_plot_every("Walker2d-v5") == 2048


def test_eval_every_checked_against_each_task_rollout(tmp_path):
    tasks = {"Hopper-v5": {"total_timesteps": 16384, "ppo_kwargs": {"n_steps": 3000}}}
    with pytest.raises(ValueError, match="Hopper-v5: eval_every"):
        load_study(write_cfg(tmp_path, tasks=tasks))
    tasks = {"Hopper-v5": {"total_timesteps": 16384, "ppo_kwargs": {"n_steps": 512}}}
    with pytest.raises(ValueError, match="Hopper-v5: tracker_plot_every"):
        load_study(write_cfg(tmp_path, tasks=tasks, tracker_plot_every=1024))
