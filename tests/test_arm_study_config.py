import json

import pytest
from arm_study_fakes import write_cfg

from darb.arm_study import SETTINGS_KEYS, StaleRunError, check_run, load_study
from darb.pairwise import Comparison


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


ONLINE_ARMS = {
    "default": None,
    "online": {"online": {"smoothing_half_life": None}},
    "online_averaged": {"online": {"smoothing_half_life": 20000}},
}


def test_online_arm_job_kwargs(tmp_path):
    study = load_study(write_cfg(tmp_path, arms=ONLINE_ARMS))
    assert study.is_online("online") and not study.is_online("default")
    kw = study.job_kwargs("Hopper-v5", "online_averaged", 2)
    assert kw["weights"] == {}
    assert kw["online"]["smoothing_half_life"] == 20000
    assert kw["online"]["warmup_steps"] == 2048
    assert (study.online_settings("online") or {})["smoothing_half_life"] is None
    assert study.online_settings("default") is None
    assert study.job_kwargs("Hopper-v5", "default", 0)["online"] is None
    assert "online" in SETTINGS_KEYS


def test_online_arm_unknown_key_rejected(tmp_path):
    arms = {"default": None, "online": {"online": {"half_life": 5}}}
    with pytest.raises(ValueError, match="half_life"):
        load_study(write_cfg(tmp_path, arms=arms))


def test_inline_weights_mapping_is_not_online(tmp_path):
    study = load_study(write_cfg(tmp_path, arms={"default": None, "even": {"forward": 1.0, "ctrl": 2.0}}))
    assert not study.is_online("even")
    assert study.arm_weights("Hopper-v5", "even") == {"forward": 1.0, "ctrl": 2.0}


def _baseline(tmp_path):
    base = tmp_path / "baseline"
    base.mkdir()
    return load_study(write_cfg(base))


def _reusing(tmp_path, reuse=None, arms=None):
    sub = tmp_path / "online"
    sub.mkdir()
    if reuse is None:
        reuse = {"config": "../baseline/config.yaml", "arms": ["default", "analytic"]}
    arms = arms or {**ONLINE_ARMS, "analytic": "analytic_raw_weight"}
    return load_study(write_cfg(sub, arms=arms, reuse_runs=reuse))


def test_reused_arm_reads_other_study(tmp_path):
    base = _baseline(tmp_path)
    study = _reusing(tmp_path)
    assert study.reused_arms == ["default", "analytic"]
    assert study.runs_root("default") == base.data / "runs"
    assert study.runs_root("online") == study.data / "runs"
    assert study.run_dir("Hopper-v5", "analytic", 1) == base.run_dir("Hopper-v5", "analytic", 1)
    assert study.job_kwargs("Hopper-v5", "default", 0)["out_dir"] == str(base.run_dir("Hopper-v5", "default", 0))


@pytest.mark.parametrize(
    "reuse",
    [
        {"config": "../baseline/config.yaml", "arms": ["nope"]},
        {"config": "../baseline/config.yaml", "arms": ["online"]},
    ],
)
def test_bad_reuse_rejected(tmp_path, reuse):
    base = tmp_path / "baseline"
    base.mkdir()
    write_cfg(base, arms={**ONLINE_ARMS, "analytic": "analytic_raw_weight"})
    with pytest.raises(ValueError, match="reuse_runs"):
        _reusing(tmp_path, reuse)


def test_old_run_json_without_online_key_is_not_stale(tmp_path):
    study = load_study(write_cfg(tmp_path))
    kw = study.job_kwargs("Hopper-v5", "default", 0)
    out = tmp_path / "run"
    out.mkdir()
    stored = {k: kw[k] for k in SETTINGS_KEYS if k != "online"}
    (out / "run.json").write_text(json.dumps(stored))
    check_run(out, kw)
    kw_online = {**kw, "online": {"smoothing_half_life": None}}
    with pytest.raises(StaleRunError, match="online"):
        check_run(out, kw_online)


@pytest.mark.parametrize("missing", ["config", "arms"])
def test_reuse_runs_without_required_key_rejected(tmp_path, missing):
    _baseline(tmp_path)
    reuse = {"config": "../baseline/config.yaml", "arms": ["default"]}
    del reuse[missing]
    with pytest.raises(ValueError, match=f"reuse_runs.*{missing}"):
        _reusing(tmp_path, reuse)


@pytest.mark.parametrize(
    "reuse",
    [{}, {"config": "../baseline/config.yaml", "arms": None}, {"config": "../baseline/config.yaml", "arms": []}],
)
def test_empty_reuse_runs_rejected(tmp_path, reuse):
    # An empty mapping or a null arm list is a typo, not "reuse nothing"; only an absent or null reuse_runs means that.
    _baseline(tmp_path)
    with pytest.raises(ValueError, match="reuse_runs"):
        _reusing(tmp_path, reuse)


def test_absent_or_null_reuse_runs_means_none(tmp_path):
    assert load_study(write_cfg(tmp_path)).reused is None
    assert load_study(write_cfg(tmp_path, reuse_runs=None)).reused is None


def test_reusing_a_study_that_reuses_runs_rejected(tmp_path):
    # The two studies name each other, so loading one before checking it would never end.
    base = tmp_path / "baseline"
    base.mkdir()
    write_cfg(base, reuse_runs={"config": "../online/config.yaml", "arms": ["default"]})
    with pytest.raises(ValueError, match=r"reuse_runs.*baseline/config\.yaml"):
        _reusing(tmp_path)


def test_comparisons_loaded(tmp_path):
    comparisons = [
        {"arm": "online", "reference": "default", "equivalence_margin": 0.15},
        {"arm": "online_averaged", "reference": "online", "stability": True},
    ]
    study = load_study(write_cfg(tmp_path, arms=ONLINE_ARMS, comparisons=comparisons))
    assert study.comparisons == [
        Comparison("online", "default", equivalence_margin=0.15),
        Comparison("online_averaged", "online", stability=True),
    ]
    assert load_study(write_cfg(tmp_path)).comparisons == []


def test_comparison_with_unknown_arm_rejected(tmp_path):
    for bad in ({"arm": "nope", "reference": "default"}, {"arm": "online", "reference": "nope"}):
        with pytest.raises(ValueError, match="comparisons.*nope"):
            load_study(write_cfg(tmp_path, arms=ONLINE_ARMS, comparisons=[bad]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"margin": 0.15}, "margin"),
        ({"reference": None}, "reference"),
        ({"reference": "online"}, "itself"),
        ({"equivalence_margin": 0}, "equivalence_margin"),
        ({"equivalence_margin": -0.15}, "equivalence_margin"),
        ({"equivalence_margin": float("nan")}, "equivalence_margin"),
        ({"equivalence_margin": float("inf")}, "equivalence_margin"),
        ({"equivalence_margin": "0.15"}, "equivalence_margin"),
        ({"stability": True}, "stability"),
    ],
)
def test_bad_comparison_rejected(tmp_path, change, message):
    comparison = {"arm": "online", "reference": "default", **change}
    comparison = {k: v for k, v in comparison.items() if v is not None}
    with pytest.raises(ValueError, match=f"comparisons.*{message}"):
        load_study(write_cfg(tmp_path, arms=ONLINE_ARMS, comparisons=[comparison]))
