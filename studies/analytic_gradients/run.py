"""Analytic-gradient study: analytic-arm DARB gains and a tightness comparison (stage 2, spec 1).

Usage: ``uv run python studies/analytic_gradients/run.py <command> --config studies/analytic_gradients/config.yaml``.

Commands: ``bounds`` (writes ``analytic_bounds.csv``), ``tightness`` (writes ``tightness.csv``), ``all``. Relative
config paths resolve against the repo root. Stage-1 probe values appear only in ``tightness.csv`` (ADR-010).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

from darb.adapters.mujoco import mujoco_components
from darb.analytic.bounds import GridSpec, TermBound, contact_bound, ctrl_bound, forward_bound
from darb.analytic.model import unwrapped
from darb.analytic.tightness import numerical_estimates
from darb.balancing import calculate_c_gain, calculate_gain, calculate_weights
from darb.provenance import DEFAULT_PACKAGES, write_table
from darb.study import darb_arm_weights

REPO = Path(__file__).resolve().parents[2]
PROBE_POLICY = "trained"
PROBE_VARIANT = "exclude_sparse_event_steps"
SOURCES = ("bound", "numerical", "probe")


def analytic_arm(task: str, bounds: Mapping[str, TermBound], k_gym: Mapping[str, float]) -> list[dict[str, Any]]:
    """DARB gains from analytic bounds, one row per dense component.

    ``max_abs_df`` is per env step and goes in with ``del_t=1.0``; the time step is already inside it.

    Args:
        task: Env id, copied into each row.
        bounds: Bound per dense component.
        k_gym: The env's default weight per dense component.

    Returns:
        Rows with the ``analytic_bounds.csv`` columns.
    """
    f_space = {c: (b.range_min, b.range_max) for c, b in bounds.items()}
    w = calculate_weights(f_space, {c: b.max_abs_df for c, b in bounds.items()}, del_t=1.0)
    k_c = calculate_c_gain(w)
    spans = {c: b.span for c, b in bounds.items()}
    big_k = sum(k_gym[c] * spans[c] for c in bounds)
    k = calculate_gain(big_k, k_c)
    raw = darb_arm_weights(k_gym, k_c, spans, label=task)
    return [
        {
            "task": task,
            "component": c,
            "range_min": b.range_min,
            "range_max": b.range_max,
            "range_kind": b.range_kind,
            "range_labels": ";".join(b.range_labels),
            "max_abs_df": b.max_abs_df,
            "df_labels": ";".join(b.df_labels),
            "w": w[c],
            "k_c": k_c[c],
            "K": big_k,
            "k": k[c],
            "raw_weight": raw[c],
            "k_gym": k_gym[c],
            "notes": b.notes,
        }
        for c, b in bounds.items()
    ]


def task_bounds(task: str, grid: GridSpec) -> tuple[dict[str, TermBound], dict[str, float]]:
    """Analytic bounds and default weights of a task's dense components (survive is sparse and excluded)."""
    probe_env = gym.make(task)
    dense = {s.name: s.weight for s in mujoco_components(probe_env) if s.kind == "dense"}
    probe_env.close()
    u = unwrapped(task)
    builders = {
        "forward": lambda: forward_bound(u, grid),
        "ctrl": lambda: ctrl_bound(u),
        "contact": lambda: contact_bound(u, grid),
    }
    bounds = {c: builders[c]() for c in dense}
    u.close()
    return bounds, dense


def probe_values(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    """Seed-mean ``max`` and ``observed_range`` per (task, dense component) from the stage-1 probe.

    Uses the trained policy and the ``exclude_sparse_event_steps`` variant, matching the stage-1 DARB arm.
    """
    df = pd.read_csv(path)
    df = df[(df.policy == PROBE_POLICY) & (df.variant == PROBE_VARIANT) & (df.kind == "dense")]
    g = df.groupby(["task", "component"])[["max", "observed_range"]].mean()
    return {k: (float(r["max"]), float(r["observed_range"])) for k, r in g.iterrows()}


def _source_rows(
    task: str, source: str, terms: Mapping[str, tuple[float, float, float, float]], k_gym: Mapping[str, float]
) -> list[dict]:
    """Rows for one source; ``terms`` maps component -> (range_min, range_max, span, max_abs_df).

    ``raw_weight`` uses the analytic arm's helpers on this source's spans, so the bound rows match
    ``analytic_bounds.csv`` and the other rows show the weights each set of values would give. ``K`` and ``k`` are
    left out: the gym-default K is a sum of weighted spans and says little about tightness (see ``dense_swing_rows``).
    """
    w = calculate_weights({c: (0.0, t[2]) for c, t in terms.items()}, {c: t[3] for c, t in terms.items()}, del_t=1.0)
    k_c = calculate_c_gain(w)
    spans = {c: t[2] for c, t in terms.items()}
    raw = darb_arm_weights(k_gym, k_c, spans, label=f"{task} {source}")
    return [
        {
            "task": task,
            "component": c,
            "source": source,
            "range_min": t[0],
            "range_max": t[1],
            "span": t[2],
            "max_abs_df": t[3],
            "w": w[c],
            "k_c": k_c[c],
            "raw_weight": raw[c],
        }
        for c, t in terms.items()
    ]


def tightness_rows(
    task: str,
    bounds: Mapping[str, TermBound],
    k_gym: Mapping[str, float],
    numerical: Mapping[str, Mapping[str, float]],
    probe: Mapping[tuple[str, str], tuple[float, float]],
) -> pd.DataFrame:
    """Compares bound, numerical and probe values per component, recomputing w, k_c and raw weight per source.

    The probe reports a span but no range ends, so its ``range_min`` and ``range_max`` are NaN.
    """
    comps = list(bounds)
    nan = float("nan")
    srcs = {
        "bound": {c: (b.range_min, b.range_max, b.span, b.max_abs_df) for c, b in bounds.items()},
        "numerical": {
            c: (
                numerical[c]["range_min"],
                numerical[c]["range_max"],
                numerical[c]["range_max"] - numerical[c]["range_min"],
                numerical[c]["max_abs_df"],
            )
            for c in comps
        },
        "probe": {c: (nan, nan, probe[(task, c)][1], probe[(task, c)][0]) for c in comps},
    }
    rows = [r for s, terms in srcs.items() for r in _source_rows(task, s, terms, k_gym)]
    df = pd.DataFrame(rows)
    bound = df[df.source == "bound"].set_index("component")
    df["ratio_df_vs_bound"] = df.apply(lambda r: r.max_abs_df / bound.loc[r.component, "max_abs_df"], axis=1)
    df["ratio_span_vs_bound"] = df.apply(lambda r: r.span / bound.loc[r.component, "span"], axis=1)
    return df


def dense_swing_rows(
    task: str,
    analytic_raw: Mapping[str, float],
    k_gym: Mapping[str, float],
    spans_by_source: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Total dense reward swing under the env's default weights versus the analytic arm's weights.

    The swing is ``sum_c weight_c * span_c``, with the spans taken from each source. The analytic raw weights are
    the same for every source (they come from the bound), so a source's span only changes what they are applied to.
    ``ratio = default_swing / analytic_swing`` is the factor by which the analytic weights would need scaling to
    match the default swing.

    Args:
        task: Env id, copied into each row.
        analytic_raw: Analytic arm raw weight per dense component.
        k_gym: The env's default weight per dense component.
        spans_by_source: Span per component, keyed by source.

    Returns:
        One row per source with columns ``task, source, default_swing, analytic_swing, ratio``.
    """
    rows = []
    for source, spans in spans_by_source.items():
        default = sum(k_gym[c] * spans[c] for c in analytic_raw)
        analytic = sum(analytic_raw[c] * spans[c] for c in analytic_raw)
        rows.append(
            {
                "task": task,
                "source": source,
                "default_swing": default,
                "analytic_swing": analytic,
                "ratio": default / analytic,
            }
        )
    return pd.DataFrame(rows)


def reorder_warning(task: str, df: pd.DataFrame) -> str | None:
    """A ``REORDER`` message if the bound's k_c ordering differs from both the numerical and probe orderings."""
    order = {s: tuple(np.argsort(df[df.source == s].set_index("component")["k_c"].to_numpy(), kind="stable"))
             for s in SOURCES}  # fmt: skip
    if order["bound"] != order["numerical"] and order["bound"] != order["probe"]:
        return f"REORDER {task}: bound k_c ordering differs from both numerical and probe orderings"
    return None


class Study:
    """A loaded config: tasks, grid and tightness settings, and output locations."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path.resolve()
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.tasks: list[str] = list(self.cfg["tasks"])
        self.grid = GridSpec(**self.cfg["grid"])
        self.results = self._path(self.cfg["results_dir"])
        self.probe_stats = self._path(self.cfg["probe_stats"])

    @staticmethod
    def _path(p: str) -> Path:
        # Repo-relative so the committed config does not depend on the caller's cwd; absolute paths pass through.
        return REPO / p

    def table(self, df: pd.DataFrame, name: str) -> None:
        write_table(df, self.results / f"{name}.csv", self.config_path, list(DEFAULT_PACKAGES))


def cmd_bounds(study: Study) -> dict[str, tuple[dict[str, TermBound], dict[str, float]]]:
    """Writes ``analytic_bounds.csv`` and returns the bounds per task."""
    per_task = {t: task_bounds(t, study.grid) for t in study.tasks}
    rows = [r for t, (b, k) in per_task.items() for r in analytic_arm(t, b, k)]
    study.table(pd.DataFrame(rows), "analytic_bounds")
    return per_task


def cmd_tightness(study: Study, per_task: Mapping[str, tuple[dict[str, TermBound], dict[str, float]]]) -> None:
    """Writes ``tightness.csv`` and ``dense_swing.csv`` and prints a ``REORDER`` warning to stderr where k_c ordering changes."""
    probe = probe_values(study.probe_stats)
    t_cfg = study.cfg["tightness"]
    frames = []
    swings = []
    for task, (bounds, k_gym) in per_task.items():
        num = numerical_estimates(task, t_cfg["n_states"], t_cfg["seed"])
        df = tightness_rows(task, bounds, k_gym, num, probe)
        warn = reorder_warning(task, df)
        if warn:
            print(warn, file=sys.stderr)
        frames.append(df)
        analytic_raw = df[df.source == "bound"].set_index("component")["raw_weight"].to_dict()
        spans = {s: df[df.source == s].set_index("component")["span"].to_dict() for s in SOURCES}
        swings.append(dense_swing_rows(task, analytic_raw, k_gym, spans))
    study.table(pd.concat(frames, ignore_index=True), "tightness")
    study.table(pd.concat(swings, ignore_index=True), "dense_swing")


def main(argv: Sequence[str] | None = None) -> None:
    """Parses arguments and runs ``bounds``, ``tightness`` or both."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["bounds", "tightness", "all"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args(argv)
    study = Study(args.config)
    per_task = None
    if args.command in ("bounds", "all"):
        per_task = cmd_bounds(study)
    if args.command in ("tightness", "all"):
        # Bounds are recomputed when only `tightness` is asked for, so the comparison never reads a stale CSV.
        cmd_tightness(study, per_task or {t: task_bounds(t, study.grid) for t in study.tasks})


if __name__ == "__main__":
    main()
