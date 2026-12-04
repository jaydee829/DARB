"""Fast tests of the analytic-gradient study runner (synthetic bounds, no real grids)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from darb.analytic.bounds import TermBound

RUN = Path(__file__).resolve().parents[1] / "studies" / "analytic_gradients" / "run.py"


def _module():
    spec = importlib.util.spec_from_file_location("analytic_gradients_run", RUN)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


run = _module()


def tb(name: str, lo: float, hi: float, df: float) -> TermBound:
    return TermBound(name, lo, hi, df, ("closed form", "assumption"), ("grid max",), "dynamics", 'line1\nline2, "q"')


BOUNDS = {"forward": tb("forward", -10, 10, 2.0), "ctrl": tb("ctrl", -3, 0, 3.0)}
K_GYM = {"forward": 1.0, "ctrl": 1e-3}


def test_analytic_weights_use_per_step_df():
    rows = run.analytic_arm("T", BOUNDS, K_GYM)
    w = {r["component"]: r["w"] for r in rows}
    assert w == pytest.approx({"forward": 0.1, "ctrl": 1.0})  # max_abs_df / span, no 1/dt


def test_analytic_arm_K_matches_default_scale():
    rows = run.analytic_arm("T", BOUNDS, K_GYM)
    assert rows[0]["K"] == pytest.approx(1.0 * 20 + 1e-3 * 3)
    assert sum(r["raw_weight"] * (r["range_max"] - r["range_min"]) for r in rows) == pytest.approx(rows[0]["K"])
    assert sum(r["k"] for r in rows) == pytest.approx(rows[0]["K"])


def test_labels_serialized_with_semicolons():
    row = run.analytic_arm("T", BOUNDS, K_GYM)[0]
    assert row["range_labels"] == "closed form;assumption"
    assert row["df_labels"] == "grid max"


def test_survive_excluded_and_contact_only_when_env_has_it(monkeypatch):
    calls = []

    def fake(name):
        def f(u, *a):
            calls.append(name)
            return tb(name, -1, 1, 0.5)

        return f

    monkeypatch.setattr(run, "ctrl_bound", fake("ctrl"))
    monkeypatch.setattr(run, "forward_bound", fake("forward"))
    monkeypatch.setattr(run, "contact_bound", fake("contact"))
    hopper, k_gym = run.task_bounds("Hopper-v5", run.GridSpec(9, 9, 0.5))
    assert set(hopper) == {"forward", "ctrl"} and "survive" not in k_gym
    assert "contact" not in calls


def test_probe_values_filtered_and_seed_meaned(tmp_path):
    rows = []
    for policy, variant, kind, seed, mx, rg in [
        ("trained", "exclude_sparse_event_steps", "dense", 0, 1.0, 4.0),
        ("trained", "exclude_sparse_event_steps", "dense", 1, 3.0, 6.0),
        ("random", "exclude_sparse_event_steps", "dense", 0, 99.0, 99.0),
        ("trained", "all_steps", "dense", 0, 99.0, 99.0),
        ("trained", "exclude_sparse_event_steps", "sparse", 0, 99.0, 99.0),
    ]:
        rows.append({"task": "T", "policy": policy, "variant": variant, "seed": seed, "component": "forward",
                     "kind": kind, "max": mx, "observed_range": rg})  # fmt: skip
    p = tmp_path / "g.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    got = run.probe_values(p)
    assert got == {("T", "forward"): (2.0, 5.0)}


def test_tightness_rows_recompute_k_c_per_source_and_flag_reorder(capsys):
    bounds = {"forward": tb("forward", -10, 10, 2.0), "ctrl": tb("ctrl", -3, 0, 3.0)}
    num = {"forward": {"max_abs_df": 1.0, "range_min": -5.0, "range_max": 5.0},
           "ctrl": {"max_abs_df": 0.3, "range_min": -3.0, "range_max": 0.0}}  # fmt: skip
    # probe makes forward the harder-to-move term, flipping the k_c order relative to the bound and numerics
    probe = {("T", "forward"): (9.0, 10.0), ("T", "ctrl"): (0.3, 3.0)}
    df = run.tightness_rows("T", bounds, K_GYM, num, probe)
    assert set(df["source"]) == {"bound", "numerical", "probe"}
    b = df[df.source == "bound"].set_index("component")
    assert b.loc["forward", "ratio_df_vs_bound"] == 1.0
    assert b.loc["ctrl", "w"] == pytest.approx(1.0)
    assert df[df.source == "bound"]["k_c"].sum() == pytest.approx(1.0)
    p = df[df.source == "probe"].set_index("component")
    assert np.isnan(p.loc["forward", "range_min"]) and p.loc["forward", "span"] == pytest.approx(10.0)
    assert p.loc["forward", "ratio_df_vs_bound"] == pytest.approx(4.5)
    assert run.reorder_warning("T", df) is not None
    assert "REORDER" in run.reorder_warning("T", df)


def test_tightness_rows_report_raw_weight_per_source():
    num = {"forward": {"max_abs_df": 1.0, "range_min": -5.0, "range_max": 5.0},
           "ctrl": {"max_abs_df": 0.3, "range_min": -3.0, "range_max": 0.0}}  # fmt: skip
    probe = {("T", "forward"): (9.0, 4.0), ("T", "ctrl"): (0.3, 2.5)}
    df = run.tightness_rows("T", BOUNDS, K_GYM, num, probe)
    assert "K" not in df
    assert "k" not in df
    for source, g in df.groupby("source"):
        g = g.set_index("component")
        big_k = sum(K_GYM[c] * g.loc[c, "span"] for c in K_GYM)
        assert list(g["raw_weight"]) == pytest.approx(list(big_k * g["k_c"] / g["span"])), source
    # The bound rows reproduce the analytic arm exactly, so the two tables cannot drift apart.
    arm = {r["component"]: r for r in run.analytic_arm("T", BOUNDS, K_GYM)}
    b = df[df.source == "bound"].set_index("component")
    for c, r in arm.items():
        assert b.loc[c, "raw_weight"] == pytest.approx(r["raw_weight"])


def test_dense_swing_rows():
    raw = {"forward": 0.9993, "ctrl": 0.1917}
    spans = {"bound": {"forward": 5.0, "ctrl": 3.0}, "numerical": {"forward": 2.0, "ctrl": 1.0}}
    df = run.dense_swing_rows("T", raw, K_GYM, spans)
    assert list(df.columns) == ["task", "source", "default_swing", "analytic_swing", "ratio"]
    b = df.set_index("source").loc["bound"]
    assert b.default_swing == pytest.approx(5.003)
    assert b.analytic_swing == pytest.approx(0.9993 * 5 + 0.1917 * 3)
    assert b.ratio == pytest.approx(b.default_swing / b.analytic_swing)
    assert list(df.source) == ["bound", "numerical"]


def test_no_reorder_when_orders_agree():
    bounds = {"forward": tb("forward", -10, 10, 2.0), "ctrl": tb("ctrl", -3, 0, 3.0)}
    num = {"forward": {"max_abs_df": 1.0, "range_min": -5.0, "range_max": 5.0},
           "ctrl": {"max_abs_df": 2.0, "range_min": -3.0, "range_max": 0.0}}  # fmt: skip
    probe = {("T", "forward"): (1.0, 10.0), ("T", "ctrl"): (2.0, 3.0)}
    assert run.reorder_warning("T", run.tightness_rows("T", bounds, K_GYM, num, probe)) is None


def test_bounds_command_writes_csv_and_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "task_bounds", lambda task, grid: (BOUNDS, K_GYM))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"tasks": ["Hopper-v5"], "grid": {"start": 9, "cap": 65, "rel_tol": 0.01},
                                   "tightness": {"n_states": 5, "seed": 0}, "probe_stats": "p.csv",
                                   "results_dir": str(tmp_path / "results")}))  # fmt: skip
    run.main(["bounds", "--config", str(cfg)])
    out = tmp_path / "results" / "analytic_bounds.csv"
    df = pd.read_csv(out)
    assert list(df.component) == ["forward", "ctrl"]
    assert df.notes.iloc[0] == 'line1\nline2, "q"'
    assert list(out.parent.glob("*.meta.json"))
