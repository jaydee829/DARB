"""Gate: the warm-up leaves every dense term of every planned study run with a usable range (spec 4)."""

from pathlib import Path

import numpy as np
import pytest

from darb.arm_study import load_study
from darb.online import OnlineConfig, run_warmup
from darb.online_rule import even_weights
from darb.training import build_model

pytestmark = pytest.mark.slow

ONLINE = Path(__file__).resolve().parents[1] / "studies/stage2_online/config.yaml"
EXTRA_SEEDS = range(15, 20)
EXTRA_TASKS = ("Walker2d-v5", "Ant-v5")


def _planned_seeds(study, task):
    return [*study.cfg["seeds"], *(EXTRA_SEEDS if task in EXTRA_TASKS else [])]


@pytest.mark.parametrize("task", ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"])
def test_warmup_even_weights_finite_for_every_study_run(task, capsys):
    study = load_study(ONLINE)
    config = OnlineConfig()
    smallest = np.inf
    seeds = _planned_seeds(study, task)
    for seed in seeds:
        kwargs = study.job_kwargs(task, "online", seed)
        model = build_model(task, {}, seed, kwargs["n_envs"], kwargs["env_kwargs"], kwargs["ppo_kwargs"])
        stats = run_warmup(model, task, kwargs["env_kwargs"], config, seed)
        env = model.get_env()
        assert env is not None
        specs = env.get_attr("specs", 0)[0]
        k_gym = {s.name: s.weight for s in specs if s.kind == "dense"}
        weights = even_weights(stats, k_gym)
        values = np.array(list(weights.values()))
        assert np.all(np.isfinite(values)) and np.all(values > 0), (task, seed, weights)
        smallest = min(smallest, float((stats.f_max - stats.f_min).min()))
        env.close()
    with capsys.disabled():
        print(f"\n[warm-up gate] {task}: {len(seeds)} seeds, smallest dense range {smallest:.6g}")
