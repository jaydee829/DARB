import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

RUN = Path(__file__).resolve().parents[1] / "studies" / "env_selection" / "run.py"
TABLES = ["gradient_stats", "weights", "kc_spread", "arm_weights", "yardstick", "yardstick_summary"]


def tiny_config(tmp_path: Path) -> Path:
    cfg = {
        "data_dir": str(tmp_path / "data"),
        "results_dir": str(tmp_path / "results"),
        "jobs": 1,
        "torch_threads": 1,
        "families": {"mujoco": {"package": "gymnasium", "tasks": {"Hopper-v5": {}}}},
        "probe_seeds": [0],
        "probe_steps": 1000,
        "train_seeds": [0],
        "train_timesteps": 2048,
        "n_envs": 1,
        "stats": ["max", "p99", "p95", "decayed_max"],
        "arm_stat": "max",
        "arm_variant": "exclude_sparse_event_steps",
        "half_life": 10000,
        "bootstrap_resamples": 50,
        "bootstrap_seed": 0,
        "eval_episodes": 1,
        "eval_seed": 1000,
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.slow
def test_study_runner_smoke(tmp_path):
    cfg = tiny_config(tmp_path)
    subprocess.run([sys.executable, str(RUN), "all", "--config", str(cfg)], check=True)
    results = tmp_path / "results"
    for name in TABLES:
        assert (results / f"{name}.csv").is_file(), name
        assert (results / f"{name}.csv.meta.json").is_file(), name
    arms = pd.read_csv(results / "yardstick.csv")
    assert set(arms["arm"]) == {"default", "equal", "darb"}
    assert list((results / "figures").glob("*.png"))
    both = pd.read_csv(results / "kc_spread.csv")
    assert set(both["variant"]) == {"all_steps", "exclude_sparse_event_steps"}
    assert set(pd.read_csv(results / "arm_weights.csv").query("arm == 'darb'")["variant"]) == {
        "exclude_sparse_event_steps"
    }
    weights = pd.read_csv(results / "weights.csv").set_index("component")
    assert set(weights.loc["ctrl", "range_source"]) == {"analytic"}
    assert set(weights.loc["forward", "range_source"]) == {"observed"}

    before = {n: (results / f"{n}.csv").read_bytes() for n in ("weights", "kc_spread", "arm_weights")}
    subprocess.run([sys.executable, str(RUN), "weights", "--config", str(cfg)], check=True)
    assert {n: (results / f"{n}.csv").read_bytes() for n in before} == before
