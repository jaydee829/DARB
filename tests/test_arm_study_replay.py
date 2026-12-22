import json

import numpy as np
import pandas as pd
import pytest
from arm_study_fakes import fake_run, write_cfg

from darb.arm_study import load_study, replay
from darb.arm_study.replay import (
    FREEZE_STEPS,
    SCHEDULES,
    cmd_replay,
    largest_jump,
    replay_run,
    settle_step,
    summarize_seeds,
)
from darb.online_rule import RunningStats, even_weights, smoothing_factor, step_towards, target_weights
from darb.provenance import write_meta
from darb.tracker_log import TrackerLog, save_log

K_GYM = {"forward": 1.0, "ctrl": 0.01}
ROLLOUT = 64
N_ROLLOUTS = 12
# Long enough (2 envs x 64 rows x 330 rollouts) to pass the step threshold of the jump measure.
LONG = 330


def synthetic_log(seed: int = 0, n_envs: int = 2, rollouts: int = N_ROLLOUTS) -> TrackerLog:
    rng = np.random.default_rng(seed)
    t = ROLLOUT * rollouts
    f = np.stack(
        [
            np.cumsum(rng.normal(0, 1.0, (t, n_envs)), axis=0) * 0.1,
            rng.normal(0, 0.05, (t, n_envs)),
            (rng.random((t, n_envs)) < 0.1).astype(float),
        ],
        axis=-1,
    ).astype(np.float32)
    ended = rng.random((t, n_envs)) < 0.03
    f0 = (f * 0.9 + rng.normal(0, 0.01, f.shape)).astype(np.float32)
    return TrackerLog(
        ["forward", "ctrl", "survive"], ["dense", "dense", "sparse"], f, f0, ended, np.zeros_like(ended), 0.01, 0
    )


def live_rule_targets(log: TrackerLog) -> list[dict[str, float]]:
    """What ``OnlineWeights`` would have set after each rollout, from ``RunningStats`` on the same rows."""
    stats = RunningStats(log.names, log.kinds)
    out = []
    for lo in range(0, len(log.f), ROLLOUT):
        for row in range(lo, lo + ROLLOUT):
            done = log.terminated[row] | log.truncated[row]
            stats.push(log.f[row], done)
        out.append(target_weights(stats, K_GYM))
    return out


def final_weights(table: pd.DataFrame, kind: str, stat: str, schedule: str) -> dict[str, float]:
    rows = table[(table.change_kind == kind) & (table.statistic == stat) & (table.schedule == schedule)]
    return dict(zip(rows.component, rows.final_weight, strict=True))


def test_naive_max_matches_target_weights():
    log = synthetic_log()
    table = replay_run(log, K_GYM, ROLLOUT, half_life=500)
    expected = live_rule_targets(log)[-1]
    got = final_weights(table, "consecutive", "max", "naive")
    assert got == expected


def test_schedules_rebuilt_from_targets():
    log = synthetic_log()
    rows = replay_run(log, K_GYM, ROLLOUT, half_life=500)
    targets = live_rule_targets(log)
    even = even_weights(_stats_after(log, ROLLOUT), K_GYM)
    factor = smoothing_factor(ROLLOUT * log.f.shape[1], 20_000)
    applied = even
    for t in targets:
        applied = step_towards(applied, t, factor)
    assert final_weights(rows, "consecutive", "max", "average_20k") == pytest.approx(applied, rel=1e-12)


def _stats_after(log: TrackerLog, rows: int) -> RunningStats:
    stats = RunningStats(log.names, log.kinds)
    for row in range(rows):
        stats.push(log.f[row], log.terminated[row] | log.truncated[row])
    return stats


def test_running_mean_includes_even_start():
    log = synthetic_log()
    table = replay_run(log, K_GYM, ROLLOUT, half_life=500)
    targets = live_rule_targets(log)
    even = even_weights(_stats_after(log, ROLLOUT), K_GYM)
    expected = {n: (even[n] + sum(t[n] for t in targets)) / (len(targets) + 1) for n in even}
    assert final_weights(table, "consecutive", "max", "running_mean") == pytest.approx(expected, rel=1e-12)


def test_freeze_keeps_first_weights_after_step(monkeypatch):
    log = synthetic_log()
    n_envs = log.f.shape[1]
    # The update after rollout k takes effect at step k * ROLLOUT * n_envs; freeze at the fourth one.
    monkeypatch.setitem(FREEZE_STEPS, "freeze_100k", 4 * ROLLOUT * n_envs)
    table = replay_run(log, K_GYM, ROLLOUT, half_life=500)
    frozen = live_rule_targets(log)[3]
    assert final_weights(table, "consecutive", "max", "freeze_100k") == pytest.approx(frozen, rel=1e-12)
    # A freeze beyond the end of the run never engages, so it equals the naive rule.
    assert final_weights(table, "consecutive", "max", "freeze_400k") == pytest.approx(
        final_weights(table, "consecutive", "max", "naive"), rel=1e-12
    )


def test_rows_cover_every_cell_and_ratios_start_after_first_component():
    table = replay_run(synthetic_log(), K_GYM, ROLLOUT, half_life=500)
    assert set(table.schedule) == set(SCHEDULES)
    assert set(table.change_kind) == {"consecutive", "action"}
    assert set(table.statistic) == {"max", "p99", "decayed_max"}
    assert len(table) == 2 * 3 * len(SCHEDULES) * 2
    first = table[table.component == "forward"]
    assert first.final_ratio.isna().all() and first.final_weight.notna().all()
    naive = table[(table.schedule == "naive") & (table.component == "ctrl")]
    # The last update is the reference itself, so the naive rule always settles by then.
    assert naive.settle_step.notna().all()
    ctrl = table[table.component == "ctrl"]
    by = {(r.change_kind, r.statistic, r.schedule): r.final_ratio for r in ctrl.itertuples()}
    w = final_weights(table, "consecutive", "p99", "naive")
    assert by["consecutive", "p99", "naive"] == pytest.approx(w["ctrl"] / w["forward"])


def test_settle_step_definition():
    steps = np.array([100, 200, 300, 400, 500])
    ref = 2.0
    # Outside by more than 10% in log ratio at 100 and 300, inside from 400 on.
    assert settle_step(np.array([3.0, 2.0, 1.0, 2.1, 1.95]), ref, steps) == 400
    assert settle_step(np.array([2.0, 2.05, 1.95, 2.1, 2.0]), ref, steps) == 0
    assert np.isnan(settle_step(np.array([2.0, 2.0, 2.0, 2.0, 3.0]), ref, steps))


def test_settle_tolerance_is_a_factor_of_1_1():
    steps = np.array([100, 200])
    outside = np.array([1.10 * (1 + 1e-6), 1.0])
    inside = np.array([1.0999, 1.0])
    assert settle_step(outside, 1.0, steps) == 200
    assert settle_step(inside, 1.0, steps) == 0
    assert settle_step(1 / outside, 1.0, steps) == 200


def test_largest_jump_uses_updates_after_threshold():
    steps = np.array([10, 20, 40_000, 50_000, 60_000])
    ratio = np.array([1.0, 100.0, 100.0, 110.0, 110.0])
    # The 1 -> 100 jump happens before the threshold; only 100 -> 110 counts.
    assert largest_jump(ratio, steps, after=40_960) == pytest.approx(0.1)
    assert np.isnan(largest_jump(ratio, steps, after=60_000))


def test_zero_statistic_names_statistic_and_component():
    log = synthetic_log()
    log.f[:, :, 1] = 0.0
    log.f[0, 0, 1] = 1.0
    with pytest.raises(ValueError, match=r"ctrl"):
        replay_run(log, K_GYM, ROLLOUT, half_life=500)


def test_partial_rollout_rejected():
    with pytest.raises(ValueError, match="whole number"):
        replay_run(synthetic_log(), K_GYM, ROLLOUT + 1, half_life=500)


def _study_with_logs(tmp_path, seeds=(0, 1), tasks=("Hopper-v5",), config_seeds=(0, 1)):
    study = load_study(write_cfg(tmp_path, n_envs=2, ppo_kwargs={"n_steps": ROLLOUT}, seeds=list(config_seeds)))
    for task in tasks:
        for seed in seeds:
            fake_run(study, task, "default", seed, [0.0] * (study.budget(task) // 8192 + 1))
            save_log(synthetic_log(seed, rollouts=LONG), study.run_dir(task, "default", seed) / "tracker.npz")
    return study


def seed_table(settle: list[float]) -> pd.DataFrame:
    """One cell (two components) per seed, with the given settle steps for the second component."""
    frames = []
    for seed, value in enumerate(settle):
        frames.append(
            pd.DataFrame(
                {
                    "change_kind": "consecutive",
                    "statistic": "max",
                    "schedule": "naive",
                    "component": ["forward", "ctrl"],
                    "final_weight": [1.0, 0.2],
                    "final_ratio": [np.nan, 0.2],
                    "largest_jump_after_40960": [np.nan, 0.1],
                    "settle_step": [np.nan, value],
                    "task": "Hopper-v5",
                    "seed": seed,
                    "first": [True, False],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_unsettled_seed_counts_as_infinitely_late():
    out = summarize_seeds(seed_table([100.0, 300.0, np.nan]))
    ctrl = out[out.component == "ctrl"].iloc[0]
    assert ctrl.settle_step == 300.0 and ctrl.n_settled == 2 and ctrl.n_seeds == 3
    out = summarize_seeds(seed_table([100.0, np.nan, np.nan]))
    ctrl = out[out.component == "ctrl"].iloc[0]
    assert np.isnan(ctrl.settle_step) and ctrl.n_settled == 1
    first = out[out.component == "forward"].iloc[0]
    assert np.isnan(first.final_ratio) and np.isnan(first.settle_step) and np.isnan(first.n_settled)


def test_unexpected_nan_raises():
    table = seed_table([100.0, 200.0])
    table.loc[(table.seed == 1) & (table.component == "ctrl"), "final_ratio"] = np.nan
    with pytest.raises(ValueError, match="final_ratio"):
        summarize_seeds(table)


def test_cmd_replay_writes_medians_and_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "default_weights", lambda task, env_kwargs: K_GYM)
    study = _study_with_logs(tmp_path)
    cmd_replay(study, ["Hopper-v5"])
    out = pd.read_csv(study.results / "weight_replay.csv")
    assert set(out.n_seeds) == {2}
    row = out[
        (out.change_kind == "consecutive")
        & (out.statistic == "max")
        & (out.schedule == "naive")
        & (out.component == "ctrl")
    ].iloc[0]
    per_seed = [
        final_weights(
            replay_run(synthetic_log(s, rollouts=LONG), K_GYM, ROLLOUT, 10000), "consecutive", "max", "naive"
        )["ctrl"]
        for s in (0, 1)
    ]
    assert row.final_weight == pytest.approx(np.median(per_seed), rel=1e-8)
    notes = json.loads((study.results / "weight_replay.csv.meta.json").read_text())["notes"]
    values = {c: set(out[c].unique()) for c in ("change_kind", "statistic", "schedule")}
    words = [*out.columns, *(v for vs in values.values() for v in vs), "first rollout", "infinitely late", "10000"]
    assert [w for w in words if str(w) not in notes] == []


def test_cmd_replay_names_missing_configured_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "default_weights", lambda task, env_kwargs: K_GYM)
    study = _study_with_logs(tmp_path, seeds=(0, 2), config_seeds=(0, 1, 2))
    with pytest.raises(FileNotFoundError, match=r"Hopper-v5.*\[1\].*" + str(study.runs_root("default"))):
        cmd_replay(study, ["Hopper-v5"])


def test_cmd_replay_uses_seeds_beyond_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "default_weights", lambda task, env_kwargs: K_GYM)
    study = _study_with_logs(tmp_path, seeds=(0, 1, 2), config_seeds=(0, 1))
    cmd_replay(study, ["Hopper-v5"])
    assert set(pd.read_csv(study.results / "weight_replay.csv").n_seeds) == {3}


def test_cmd_replay_needs_only_default_runs_and_a_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "default_weights", lambda task, env_kwargs: K_GYM)
    study = _study_with_logs(tmp_path, tasks=("Hopper-v5",))
    with pytest.raises(FileNotFoundError, match="Walker2d-v5"):
        cmd_replay(study, ["Hopper-v5", "Walker2d-v5"])


def test_write_meta_unchanged_without_notes(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    out = tmp_path / "t.csv"
    out.write_text("x\n1\n")
    meta = json.loads(write_meta(out, cfg).read_text())
    assert "notes" not in meta
    meta = json.loads(write_meta(out, cfg, notes="hello").read_text())
    assert meta["notes"] == "hello"
