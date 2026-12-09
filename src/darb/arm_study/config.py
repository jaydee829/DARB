"""Study config for arm comparisons over several tasks: schema validation, paths and per-job settings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from matplotlib.figure import Figure

from darb.experiment import rollout_size
from darb.provenance import REPO_ROOT, write_meta, write_table
from darb.tracker_log import VARIANTS
from darb.training import RUN_INFO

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
_SINGLE_TASK_KEYS = ("env_id", "total_timesteps", "env_kwargs")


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
    def tasks(self) -> list[str]:
        """Task env ids in config order."""
        return list(self.cfg["tasks"])

    def budget(self, task: str) -> int:
        """Training env steps of ``task``."""
        return int(self.cfg["tasks"][task]["total_timesteps"])

    def ppo_kwargs(self, task: str) -> dict[str, Any]:
        """PPO settings of ``task``: the study-level ``ppo_kwargs`` with the task's own keys taking precedence.

        The merge is one level deep: a task's ``policy_kwargs`` replaces the study-level one whole.
        """
        return _task_ppo_kwargs(self.cfg, task)

    def rollout(self, task: str) -> int:
        """Env steps PPO collects per rollout of ``task``, summed over the vectorized envs."""
        return rollout_size(int(self.cfg["n_envs"]), self.ppo_kwargs(task))

    def tracker_plot_every(self, task: str) -> int:
        """Row spacing of ``task``'s tracker figures, in env steps; defaults to one rollout."""
        return int(self.cfg.get("tracker_plot_every") or self.rollout(task))

    @property
    def budget_headroom(self) -> float:
        return float(self.cfg.get("budget_headroom", 0.8))

    @property
    def overhead_limit(self) -> float:
        return float(self.cfg.get("overhead_limit", 0.5))

    @property
    def extra_block_width(self) -> float:
        return float(self.cfg.get("extra_block_width", 0.25))

    def step_cost_s(self, task: str) -> float:
        """Seconds per env step used to schedule ``task`` before any run has been timed."""
        return float(self.cfg["tasks"][task].get("step_cost_s", self.cfg["step_cost_s"]))

    def timing_timesteps(self, task: str) -> int:
        """Training length of the timing runs for ``task``: the task's, else the study's, else its budget."""
        value = self.cfg["tasks"][task].get("timing_timesteps", self.cfg.get("timing_timesteps"))
        return int(value) if value is not None else self.budget(task)

    def run_dir(self, task: str, arm: str, seed: int) -> Path:
        return self.data / "runs" / task / arm / f"seed{seed}"

    def arm_weights(self, task: str, arm: str) -> dict[str, float] | None:
        """Training weights of ``arm``: None (env default), an inline mapping, or the analytic raw weights."""
        spec = self.cfg["arms"][arm]
        if spec is None:
            return None
        if spec == ANALYTIC_WEIGHTS:
            df = pd.read_csv(self.analytic_csv)
            rows = df[df.task == task]
            if rows.empty:
                raise ValueError(f"no {task} rows in {self.analytic_csv}")
            return {str(c): float(w) for c, w in zip(rows.component, rows.raw_weight, strict=True)}
        return {str(c): float(w) for c, w in dict(spec).items()}

    def job_kwargs(self, task: str, arm: str, seed: int) -> dict[str, Any]:
        """``run_job`` arguments for one (task, arm, seed); the tracker and eval reuse the training env kwargs."""
        cfg = self.cfg
        # Repo-relative, so run.json settings still match after the checkout moves.
        tracker = {"half_life": int(cfg["half_life"]), "analytic_csv": _repo_relative(self.analytic_csv)}
        evaluation = {"eval_every": int(cfg["eval_every"]), "eval_episodes": int(cfg["eval_episodes"])}
        for key in ("final_eval_episodes", "eval_seed_base"):
            if cfg.get(key) is not None:
                evaluation[key] = int(cfg[key])
        return {
            "env_id": task,
            "arm": arm,
            "weights": self.arm_weights(task, arm),
            "seed": seed,
            "total_timesteps": self.budget(task),
            "out_dir": str(self.run_dir(task, arm, seed)),
            "experiment": str(cfg["experiment"]),
            "n_envs": int(cfg["n_envs"]),
            "ppo_kwargs": self.ppo_kwargs(task),
            "env_kwargs": dict(cfg["tasks"][task].get("env_kwargs") or {}),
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


def _validate(cfg: dict[str, Any]) -> None:
    old = [k for k in _SINGLE_TASK_KEYS if k in cfg]
    if old:
        raise ValueError(f"top-level {old} are single-task keys; move them under a `tasks` mapping keyed by env id")
    if not cfg.get("tasks"):
        raise ValueError("tasks must map at least one env id to its settings")
    if DEFAULT_ARM not in cfg["arms"]:
        raise ValueError(f"arms must include {DEFAULT_ARM!r}, the comparison baseline")
    if cfg["tracker_plot_variant"] not in VARIANTS:
        raise ValueError(f"tracker_plot_variant {cfg['tracker_plot_variant']!r} must be one of {list(VARIANTS)}")
    if cfg["tracker_plot_arm"] not in cfg["arms"]:
        raise ValueError(f"tracker_plot_arm {cfg['tracker_plot_arm']!r} is not an arm")

    placeholders = [t for t, spec in cfg["tasks"].items() if (spec or {}).get("total_timesteps") is None]
    if placeholders:
        raise ValueError(f"placeholder total_timesteps (null) for {placeholders}; set a budget before loading")

    eval_every = int(cfg["eval_every"])
    plot_every = cfg.get("tracker_plot_every")
    for task, spec in cfg["tasks"].items():
        rollout = rollout_size(int(cfg["n_envs"]), _task_ppo_kwargs(cfg, task))
        # Evaluation and tracker rows are taken at rollout boundaries, so off-multiples would silently shift.
        if eval_every <= 0 or eval_every % rollout:
            raise ValueError(
                f"{task}: eval_every {eval_every} must be a positive multiple of the rollout ({rollout} steps)"
            )
        if plot_every is not None and (int(plot_every) <= 0 or int(plot_every) % rollout):
            raise ValueError(
                f"{task}: tracker_plot_every {plot_every} must be a positive multiple of the rollout ({rollout})"
            )
        budget = int(spec["total_timesteps"])
        if budget <= 0 or budget % eval_every:
            raise ValueError(f"{task}: total_timesteps {budget} must be a positive multiple of eval_every {eval_every}")


def _task_ppo_kwargs(cfg: dict[str, Any], task: str) -> dict[str, Any]:
    return {**(cfg.get("ppo_kwargs") or {}), **(cfg["tasks"][task].get("ppo_kwargs") or {})}


def load_study(config_path: Path) -> Study:
    """Reads and validates the config; relative paths resolve against the config file's directory."""
    config_path = config_path.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    _validate(cfg)
    base = config_path.parent
    root = cfg.get("mlflow_root")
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
