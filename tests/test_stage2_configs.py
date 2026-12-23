import csv
import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from darb.arm_study import SETTINGS_KEYS, check_run, load_study
from darb.runner import Schedule

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "studies/stage2_pilot"
BASELINE = ROOT / "studies/stage2_baseline"
ONLINE = ROOT / "studies/stage2_online"
SMOKE = ROOT / "studies/stage2_online_smoke"
TASKS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
BUDGET = 2_990_080


def test_pilot_config_values():
    study = load_study(PILOT / "config.yaml")
    assert study.tasks == TASKS
    assert study.cfg["seeds"] == [100, 101, 102]
    assert all(study.budget(t) == BUDGET for t in TASKS)
    assert all(study.timing_timesteps(t) == 983_040 for t in TASKS)
    assert [study.rollout(t) for t in TASKS] == [2048, 512, 512, 2048]
    expected = {
        "eval_every": 40960,
        "eval_episodes": 5,
        "final_eval_episodes": 30,
        "half_life": 100000,
        "n_envs": 1,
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


def test_baseline_budgets_match_pilot_budgets_csv():
    """Budgets are copied by hand, so pin them to the pilot's budget output (and to whole eval intervals)."""
    study = load_study(BASELINE / "config.yaml")
    with (PILOT / "results/budgets.csv").open() as f:
        pilot_budgets = {row["task"]: int(row["budget"]) for row in csv.DictReader(f)}
    assert set(pilot_budgets) == set(TASKS)
    for task in TASKS:
        steps = study.cfg["tasks"][task]["total_timesteps"]
        assert steps == pilot_budgets[task], task
        assert steps % study.cfg["eval_every"] == 0, task
        assert steps % study.rollout(task) == 0, task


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


# RL Zoo ppo.yml at eec15dc22e (docs/hyperparameters.md); Hopper and Ant use the untuned mujoco-defaults entry.
_ZOO_POLICY = {
    "log_std_init": -2,
    "ortho_init": False,
    "activation_fn": "ReLU",
    "net_arch": {"pi": [256, 256], "vf": [256, 256]},
}
ZOO_PPO = {
    "Hopper-v5": {},
    "Walker2d-v5": {
        "batch_size": 32, "n_steps": 512, "gamma": 0.99, "learning_rate": 5.05041e-05, "ent_coef": 0.000585045,
        "clip_range": 0.1, "n_epochs": 20, "gae_lambda": 0.95, "max_grad_norm": 1, "vf_coef": 0.871923,
    },
    "HalfCheetah-v5": {
        "batch_size": 64, "n_steps": 512, "gamma": 0.98, "learning_rate": 2.0633e-05, "ent_coef": 0.000401762,
        "clip_range": 0.1, "n_epochs": 20, "gae_lambda": 0.92, "max_grad_norm": 0.8, "vf_coef": 0.58096,
        "policy_kwargs": _ZOO_POLICY,
    },
    "Ant-v5": {},
}  # fmt: skip


@pytest.mark.parametrize(
    "config", ["stage2_zoo_check", "stage2_pilot", "stage2_baseline", "stage2_online", "stage2_online_smoke"]
)
def test_ppo_settings_match_documented_provenance(config, tmp_path):
    path = ROOT / "studies" / config / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    if any(spec["total_timesteps"] is None for spec in cfg["tasks"].values()):  # baseline budgets are placeholders
        for spec in cfg["tasks"].values():
            spec["total_timesteps"] = BUDGET
        cfg["analytic_csv"] = str((path.parent / cfg["analytic_csv"]).resolve())
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    study = load_study(path)
    assert study.tasks == TASKS
    assert study.cfg["n_envs"] == 1
    for task in TASKS:
        assert study.ppo_kwargs(task) == ZOO_PPO[task], task
        kw = study.job_kwargs(task, "default", 0)
        assert kw["env_kwargs"] == ({"include_cfrc_ext_in_observation": False} if task == "Ant-v5" else {}), task


# Fields that legitimately differ between an online-study job and the baseline's job for the same task.
_OWN = {"out_dir", "experiment", "config_path", "arm", "weights", "online"}
ARMS = ["default", "analytic", "online", "online_averaged"]


def _shared(kwargs: dict) -> dict:
    return {k: v for k, v in kwargs.items() if k not in _OWN}


def test_online_shares_baseline_settings(tmp_path):
    baseline, online = load_study(BASELINE / "config.yaml"), load_study(ONLINE / "config.yaml")
    assert list(online.cfg["arms"]) == ARMS
    assert online.cfg["experiment"] == "stage2_online"
    assert online.cfg["seeds"] == list(range(15))
    assert online.reused_arms == ["default", "analytic"]
    assert online.reused is not None and online.reused.config_path == baseline.config_path
    assert online.tasks == baseline.tasks
    for task in TASKS:
        expected = _shared(baseline.job_kwargs(task, "default", 0))
        for arm in ARMS:
            assert _shared(online.job_kwargs(task, arm, 0)) == expected, (task, arm)
        # Reused arms are the baseline's runs, so their settings must pass check_run against baseline-shaped run.json.
        for arm in online.reused_arms:
            for seed in (0, 14):
                run_dir = tmp_path / task / arm / f"seed{seed}"
                run_dir.mkdir(parents=True)
                base = baseline.job_kwargs(task, arm, seed)
                stored = {k: base[k] for k in SETTINGS_KEYS if k != "online"}
                (run_dir / "run.json").write_text(json.dumps(stored))
                check_run(run_dir, online.job_kwargs(task, arm, seed))
                assert online.job_kwargs(task, arm, seed)["out_dir"] == base["out_dir"]
        assert online.job_kwargs(task, "online", 0)["out_dir"].startswith(str(ONLINE / "data"))


def test_online_comparisons_pinned():
    study = load_study(ONLINE / "config.yaml")
    assert [(c.arm, c.reference, c.equivalence_margin, c.stability) for c in study.comparisons] == [
        ("online", "analytic", 0.15, False),
        ("online_averaged", "online", None, True),
        ("online_averaged", "analytic", None, False),
    ]
    plain, averaged = study.online_settings("online"), study.online_settings("online_averaged")
    assert plain is not None and averaged is not None
    assert plain["smoothing_half_life"] is None
    assert averaged["smoothing_half_life"] == 20_000
    for settings in (plain, averaged):
        assert (settings["warmup_steps"], settings["warmup_seed_base"]) == (2048, 2_000_000)
    assert study.online_settings("default") is None and study.online_settings("analytic") is None


def test_online_smoke_budget():
    study, online = load_study(SMOKE / "config.yaml"), load_study(ONLINE / "config.yaml")
    assert study.cfg["experiment"] == "stage2_online_smoke"
    assert study.cfg["seeds"] == [100, 101]
    assert study.reused is None and study.reused_arms == []
    assert list(study.cfg["arms"]) == ARMS
    assert study.comparisons == online.comparisons
    assert study.data != online.data
    for task in TASKS:
        assert study.budget(task) == 81_920
        assert study.budget(task) % study.rollout(task) == 0
        shared = {k: v for k, v in _shared(study.job_kwargs(task, "default", 100)).items() if k != "total_timesteps"}
        full = _shared(online.job_kwargs(task, "default", 100))
        assert shared == {k: v for k, v in full.items() if k != "total_timesteps"}
        for arm in ARMS:
            assert study.job_kwargs(task, arm, 100)["out_dir"].startswith(str(SMOKE / "data"))


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_online_configs_copy_the_baseline_except_allowed_keys():
    """Every raw key outside the allowed ones (torch_threads, half_life, tracker settings, ...) matches the baseline."""
    baseline = _raw(BASELINE / "config.yaml")
    online, smoke = _raw(ONLINE / "config.yaml"), _raw(SMOKE / "config.yaml")
    own = {"experiment", "arms", "reuse_runs", "comparisons"}
    assert {k: v for k, v in online.items() if k not in own} == {k: v for k, v in baseline.items() if k not in own}
    assert online["comparisons"] == smoke["comparisons"] and online["arms"] == smoke["arms"]

    def strip(cfg: dict) -> dict:
        tasks = {
            t: {k: v for k, v in (spec or {}).items() if k != "total_timesteps"} for t, spec in cfg["tasks"].items()
        }
        return {k: v for k, v in cfg.items() if k not in own | {"seeds", "tasks"}} | {"tasks": tasks}

    assert strip(smoke) == strip(online)
    assert "torch_threads" in smoke and smoke["torch_threads"] == baseline["torch_threads"]
