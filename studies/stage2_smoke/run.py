"""Stage-2 smoke study: the spec-2 pipeline end to end on Hopper (two arms x two seeds, smoke budget).

Usage: ``uv run python studies/stage2_smoke/run.py <command> --config studies/stage2_smoke/config.yaml``.

Commands: ``train`` (runner jobs, one MLflow run each), ``analyze`` (comparison table and figures from the run
directories, never from MLflow), ``timing`` (tracker and evaluation overhead), and ``all`` in that order. Spec 3's
baseline study follows the same layout with more tasks, seeds and steps.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import torch
import yaml
from matplotlib.figure import Figure

from darb.analysis import arm_comparison_rows, load_eval_curves
from darb.experiment import run_job
from darb.plots import (
    plot_consecutive_vs_action,
    plot_gradient_match,
    plot_learning_curves,
    plot_shadow_kc,
    tracker_curves,
)
from darb.provenance import REPO_ROOT, write_meta, write_table
from darb.runner import Job, Schedule, estimate_duration, parse_seeds, run_queue
from darb.tracker_log import KINDS, VARIANTS, analytic_reference
from darb.tracking import MLFLOW_DIR, get_or_create_experiment
from darb.training import RUN_INFO, train_ppo

DEFAULT_ARM = "default"
# Arm value meaning "the spec-1 analytic DARB weights": the dense raw_weight rows of analytic_csv for the task.
ANALYTIC_WEIGHTS = "analytic_raw_weight"
# run.json fields that must match the config for an existing run to be reused.
SETTINGS_KEYS = (
    "env_id",
    "arm",
    "weights",
    "seed",
    "total_timesteps",
    "n_envs",
    "ppo_kwargs",
    "env_kwargs",
    "tracker",
    "evaluation",
)


class StaleRunError(RuntimeError):
    """An existing run directory was made with settings that differ from the current config."""


@dataclass
class Study:
    """A loaded config with resolved paths."""

    cfg: dict[str, Any]
    config_path: Path
    data: Path
    results: Path
    analytic_csv: Path
    mlflow_root: Path | None

    @property
    def env_id(self) -> str:
        return str(self.cfg["env_id"])

    def run_dir(self, arm: str, seed: int) -> Path:
        return self.data / "runs" / self.env_id / arm / f"seed{seed}"

    def arm_weights(self, arm: str) -> dict[str, float] | None:
        """Training weights of ``arm``: None (env default), an inline mapping, or the analytic raw weights."""
        spec = self.cfg["arms"][arm]
        if spec is None:
            return None
        if spec == ANALYTIC_WEIGHTS:
            df = pd.read_csv(self.analytic_csv)
            rows = df[df.task == self.env_id]
            if rows.empty:
                raise ValueError(f"no {self.env_id} rows in {self.analytic_csv}")
            return {str(c): float(w) for c, w in zip(rows.component, rows.raw_weight, strict=True)}
        return {str(c): float(w) for c, w in dict(spec).items()}

    def job_kwargs(self, arm: str, seed: int) -> dict[str, Any]:
        """``run_job`` arguments for one (arm, seed); the tracker and eval reuse the training env kwargs."""
        cfg = self.cfg
        # Repo-relative, so run.json settings still match after the checkout moves.
        tracker = {"half_life": int(cfg["half_life"]), "analytic_csv": _repo_relative(self.analytic_csv)}
        evaluation = {"eval_every": int(cfg["eval_every"]), "eval_episodes": int(cfg["eval_episodes"])}
        for key in ("final_eval_episodes", "eval_seed_base"):
            if cfg.get(key) is not None:
                evaluation[key] = int(cfg[key])
        return {
            "env_id": self.env_id,
            "arm": arm,
            "weights": self.arm_weights(arm),
            "seed": seed,
            "total_timesteps": int(cfg["total_timesteps"]),
            "out_dir": str(self.run_dir(arm, seed)),
            "experiment": str(cfg["experiment"]),
            "n_envs": int(cfg["n_envs"]),
            "ppo_kwargs": dict(cfg.get("ppo_kwargs") or {}),
            "env_kwargs": dict(cfg.get("env_kwargs") or {}),
            "tracker": tracker,
            "evaluation": evaluation,
            "config_path": str(self.config_path),
            "mlflow_root": str(self.mlflow_root) if self.mlflow_root is not None else None,
        }

    def table(self, df: pd.DataFrame, name: str) -> None:
        write_table(df, self.results / f"{name}.csv", self.config_path)

    def figure(self, fig: Figure, name: str) -> None:
        out = self.results / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight", metadata={"Software": None})
        write_meta(out, self.config_path)


def load_study(config_path: Path) -> Study:
    """Reads the config; relative paths resolve against the config file's directory."""
    config_path = config_path.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    base = config_path.parent
    root = cfg.get("mlflow_root")
    if DEFAULT_ARM not in cfg["arms"]:
        raise ValueError(f"arms must include {DEFAULT_ARM!r}, the comparison baseline")
    if cfg["tracker_plot_variant"] not in VARIANTS:
        raise ValueError(f"tracker_plot_variant {cfg['tracker_plot_variant']!r} must be one of {list(VARIANTS)}")
    if cfg["tracker_plot_arm"] not in cfg["arms"]:
        raise ValueError(f"tracker_plot_arm {cfg['tracker_plot_arm']!r} is not an arm")
    return Study(
        cfg=cfg,
        config_path=config_path,
        data=base / cfg.get("data_dir", "data"),
        results=base / cfg.get("results_dir", "results"),
        analytic_csv=base / cfg["analytic_csv"],
        mlflow_root=base / root if root is not None else None,
    )


def _repo_relative(path: Path) -> str:
    """``path`` relative to the repo root, or absolute if it lies outside the checkout."""
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _norm(d: Any) -> Any:
    """JSON round trip, so stored and freshly built settings compare equal."""
    return json.loads(json.dumps(d, sort_keys=True))


def check_run(run_dir: Path, kwargs: dict[str, Any]) -> None:
    """Raises ``StaleRunError`` if the complete run in ``run_dir`` was made with other settings than ``kwargs``."""
    stored = json.loads((run_dir / RUN_INFO).read_text())
    diff = sorted(k for k in SETTINGS_KEYS if _norm(stored.get(k)) != _norm(kwargs[k]))
    if diff:
        raise StaleRunError(
            f"{run_dir} was made with different settings (differs in {diff}); delete or move it, or use a fresh "
            "data_dir"
        )


def _finished_run_jsons(study: Study) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((study.data / "runs").glob(f"*/*/*/{RUN_INFO}"))]


def cmd_train(study: Study, seeds: Sequence[int], jobs: int | None, schedule_path: Path | None) -> None:
    """Queues every (arm, seed) job that has no complete run yet and runs them within the schedule."""
    cfg = study.cfg
    finished = _finished_run_jsons(study)
    queue = []
    for arm in cfg["arms"]:
        for seed in seeds:
            kwargs = study.job_kwargs(arm, seed)
            out = Path(kwargs["out_dir"])
            if (out / RUN_INFO).exists():
                check_run(out, kwargs)
            est = estimate_duration(study.env_id, kwargs["total_timesteps"], finished, float(cfg["step_cost_s"]))
            queue.append(Job(study.env_id, arm, seed, out, kwargs, est))
    # Without a schedule file the config's job count applies at all times.
    schedule = Schedule.from_yaml(schedule_path) if schedule_path else Schedule(default_jobs=int(cfg["jobs"]))
    stop = study.data / "STOP"
    study.data.mkdir(parents=True, exist_ok=True)
    # Creating the store here, before any job starts: job processes that each find no database race on MLflow's
    # schema migration and one fails ("duplicate column name").
    get_or_create_experiment(str(cfg["experiment"]), study.mlflow_root or MLFLOW_DIR)
    run_queue(
        queue,
        run_job,
        schedule,
        stop,
        jobs_override=jobs,
        torch_threads=int(cfg.get("torch_threads", 1)),
        poll_s=float(cfg.get("poll_s", 30)),
    )
    missing = [j for j in queue if not (j.out_dir / RUN_INFO).exists()]
    if missing:
        names = ", ".join(f"{j.arm}/seed{j.seed}" for j in missing)
        why = "STOP file present" if stop.exists() else "job failed; see the log above"
        raise SystemExit(f"[run.py] incomplete runs ({why}): {names}")


def _arm_run_dirs(study: Study) -> dict[str, list[Path]]:
    """Complete run dirs per arm, sorted by seed; every arm must hold the same seeds, so rows pair by position."""
    seeds_by_arm: dict[str, list[int]] = {}
    for arm in study.cfg["arms"]:
        found = (study.data / "runs" / study.env_id / arm).glob(f"seed*/{RUN_INFO}")
        seeds_by_arm[arm] = sorted(int(p.parent.name.removeprefix("seed")) for p in found)
    ref = seeds_by_arm[DEFAULT_ARM]
    if not ref:
        raise FileNotFoundError(f"no complete {DEFAULT_ARM} runs under {study.data}; run the train command first")
    for arm, seeds in seeds_by_arm.items():
        if seeds != ref:
            raise ValueError(f"arm {arm!r} has seeds {seeds}, {DEFAULT_ARM!r} has {ref}; pairing needs the same seeds")
    out = {}
    for arm in study.cfg["arms"]:
        out[arm] = [study.run_dir(arm, s) for s in ref]
        for seed, d in zip(ref, out[arm], strict=True):
            check_run(d, study.job_kwargs(arm, seed))
    return out


def cmd_analyze(study: Study) -> None:
    """Writes the arm comparison table and the learning-curve and tracker figures."""
    cfg = study.cfg
    dirs = _arm_run_dirs(study)
    steps = None
    curves = {}
    for arm, run_dirs in dirs.items():
        arm_steps, curves[arm] = load_eval_curves(run_dirs)
        if steps is not None and not (len(arm_steps) == len(steps) and (arm_steps == steps).all()):
            raise ValueError(f"arm {arm!r} was evaluated at different steps")
        steps = arm_steps
    assert steps is not None
    budget = int(steps[-1])
    if budget != int(cfg["total_timesteps"]):
        raise ValueError(f"final eval step {budget} differs from total_timesteps {cfg['total_timesteps']}")

    rows = arm_comparison_rows(curves, steps, budget, DEFAULT_ARM)
    study.table(pd.DataFrame([{"task": study.env_id, **r} for r in rows]), "comparison")
    study.figure(plot_learning_curves(steps, curves, study.env_id), "learning_curves")

    # The tracker figures use one arm's runs: the tracked dynamics depend on the policy, so arms are not pooled.
    ref = analytic_reference(study.analytic_csv, study.env_id)
    rollout_rows = int((cfg.get("ppo_kwargs") or {}).get("n_steps", 2048))
    tc = tracker_curves(
        [d / "tracker.npz" for d in dirs[cfg["tracker_plot_arm"]]],
        int(cfg["half_life"]),
        {c: v["range"] for c, v in ref.items()},
        every=rollout_rows,
    )
    variant = str(cfg["tracker_plot_variant"])
    for kind in KINDS:
        study.figure(plot_shadow_kc(tc, {c: v["k_c"] for c, v in ref.items()}, kind, variant), f"shadow_kc_{kind}")
    study.figure(plot_gradient_match(tc, {c: v["max_abs_df"] for c, v in ref.items()}, variant), "gradient_match")
    study.figure(plot_consecutive_vs_action(tc, variant), "consecutive_vs_action")


def cmd_timing(study: Study) -> None:
    """Trains seed 0 of the default arm with and without the callbacks and writes ``timing.csv``.

    The with-callbacks run is a full ``run_job`` (tracker, evaluation, MLflow logging) into a throwaway store under
    ``data/timing``, so the measured overhead is what a study run pays. Both runs execute in this process, alone.
    """
    kwargs = study.job_kwargs(DEFAULT_ARM, 0)
    timing_dir = study.data / "timing"
    if timing_dir.exists():
        shutil.rmtree(timing_dir)
    torch.set_num_threads(int(study.cfg.get("torch_threads", 1)))
    timing_kwargs: dict[str, Any] = {
        **kwargs,
        "out_dir": str(timing_dir / "with_callbacks"),
        "experiment": f"{kwargs['experiment']}_timing",
        "mlflow_root": str(timing_dir / "mlflow"),
    }
    with_dir = Path(run_job(**timing_kwargs))
    without_dir = train_ppo(
        kwargs["env_id"],
        kwargs["weights"],
        kwargs["seed"],
        kwargs["total_timesteps"],
        timing_dir / "without",
        n_envs=kwargs["n_envs"],
        env_kwargs=kwargs["env_kwargs"],
        ppo_kwargs=kwargs["ppo_kwargs"],
    )
    with_s = json.loads((with_dir / RUN_INFO).read_text())["wall_time_s"]
    without_s = json.loads((without_dir / RUN_INFO).read_text())["wall_time_s"]
    row = {
        "task": study.env_id,
        "arm": DEFAULT_ARM,
        "seed": 0,
        "total_timesteps": kwargs["total_timesteps"],
        "n_envs": kwargs["n_envs"],
        "with_callbacks_s": with_s,
        "without_s": without_s,
        "overhead_frac": with_s / without_s - 1,
    }
    study.table(pd.DataFrame([row]), "timing")


def main(argv: Sequence[str] | None = None) -> None:
    """Parses arguments and runs one command, or all of them in order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "analyze", "timing", "all"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--seeds", help="seed list for train, e.g. 0-4 or 0,3 (default: the config's seeds)")
    parser.add_argument("--jobs", type=int, help="concurrency cap for this invocation (overrides the schedule)")
    parser.add_argument("--schedule", type=Path, help="schedule YAML; without it the config's jobs cap always applies")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    study = load_study(args.config)
    seeds = parse_seeds(args.seeds) if args.seeds else [int(s) for s in study.cfg["seeds"]]
    commands = {
        "train": lambda: cmd_train(study, seeds, args.jobs, args.schedule),
        "analyze": lambda: cmd_analyze(study),
        "timing": lambda: cmd_timing(study),
    }
    for name in commands if args.command == "all" else [args.command]:
        print(f"[run.py] {name}", flush=True)
        commands[name]()


if __name__ == "__main__":
    main()
