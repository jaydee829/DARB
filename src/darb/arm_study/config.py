"""Study config for arm comparisons over several tasks: schema validation, paths and per-job settings."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from matplotlib.figure import Figure

from darb.experiment import rollout_size
from darb.online import OnlineConfig
from darb.pairwise import Comparison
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
    "online",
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
    reused: Study | None = None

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

    def is_online(self, arm: str) -> bool:
        """Whether ``arm`` sets its weights online: a mapping whose only key is ``online``."""
        return _is_online_spec(self.cfg["arms"][arm])

    def online_settings(self, arm: str) -> dict[str, Any] | None:
        """Every ``OnlineConfig`` field of an online ``arm`` with defaults filled in, or None for other arms."""
        if not self.is_online(arm):
            return None
        return asdict(OnlineConfig(**(self.cfg["arms"][arm]["online"] or {})))

    @property
    def reused_arms(self) -> list[str]:
        """Arms whose runs are read from another study and never trained here."""
        return [str(a) for a in (self.cfg.get("reuse_runs") or {}).get("arms", [])]

    @property
    def comparisons(self) -> list[Comparison]:
        """The configured pairwise comparisons, in config order."""
        return [Comparison(**c) for c in self.cfg.get("comparisons") or []]

    def runs_root(self, arm: str) -> Path:
        """Directory holding ``<task>/<arm>/seed<n>``: this study's, or the reused study's for a reused arm."""
        if arm in self.reused_arms:
            assert self.reused is not None
            return self.reused.data / "runs"
        return self.data / "runs"

    def run_dir(self, task: str, arm: str, seed: int) -> Path:
        return self.runs_root(arm) / task / arm / f"seed{seed}"

    def arm_weights(self, task: str, arm: str) -> dict[str, float] | None:
        """Training weights of ``arm``: None (env default), an inline mapping, or the analytic raw weights."""
        spec = self.cfg["arms"][arm]
        if spec is None:
            return None
        if _is_online_spec(spec):
            return {}
        if spec == ANALYTIC_WEIGHTS:
            return self.analytic_weights(task)
        return {str(c): float(w) for c, w in dict(spec).items()}

    def analytic_weights(self, task: str) -> dict[str, float]:
        """The spec-1 analytic DARB weight of each dense component of ``task``."""
        df = pd.read_csv(self.analytic_csv)
        rows = df[df.task == task]
        if rows.empty:
            raise ValueError(f"no {task} rows in {self.analytic_csv}")
        return {str(c): float(w) for c, w in zip(rows.component, rows.raw_weight, strict=True)}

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
            "online": self.online_settings(arm),
            "config_path": str(self.config_path),
            "mlflow_root": str(self.mlflow_root) if self.mlflow_root is not None else None,
        }

    def table(self, df: pd.DataFrame, name: str, notes: str | None = None) -> None:
        write_table(df, self.results / f"{name}.csv", self.config_path, notes=notes)

    def figure(self, fig: Figure, name: str) -> None:
        out = self.results / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight", metadata={"Software": None})
        write_meta(out, self.config_path)


def _is_online_spec(spec: Any) -> bool:
    return isinstance(spec, dict) and list(spec) == ["online"]


def _validate_comparisons(cfg: dict[str, Any]) -> None:
    allowed = {f.name for f in fields(Comparison)}
    for given in cfg.get("comparisons") or []:
        unknown = sorted(set(given) - allowed)
        if unknown:
            raise ValueError(f"comparisons: unknown settings {unknown} in {given}; allowed are {sorted(allowed)}")
        missing = [k for k in ("arm", "reference") if k not in given]
        if missing:
            raise ValueError(f"comparisons: {given} is missing {missing}")
        comparison = Comparison(**given)
        pair = (comparison.arm, comparison.reference)
        for arm in pair:
            if arm not in cfg["arms"]:
                raise ValueError(f"comparisons: {arm!r} is not an arm")
        # An arm against itself would always be reported as equivalent.
        if comparison.arm == comparison.reference:
            raise ValueError(f"comparisons: {comparison.arm!r} is compared with itself")
        margin = comparison.equivalence_margin
        # NaN and infinity would make every interval look equivalent or none, and a string would fail late.
        if margin is not None and (
            isinstance(margin, bool) or not isinstance(margin, int | float) or not math.isfinite(margin) or margin <= 0
        ):
            raise ValueError(
                f"comparisons: equivalence_margin must be a finite positive number, got {margin!r} in {given}"
            )
        # Only online runs save the value diagnostics the stability measures need.
        if comparison.stability and not all(_is_online_spec(cfg["arms"][arm]) for arm in pair):
            raise ValueError(f"comparisons: stability needs two online arms, got {pair}")


def _validate(cfg: dict[str, Any]) -> None:
    old = [k for k in _SINGLE_TASK_KEYS if k in cfg]
    if old:
        raise ValueError(f"top-level {old} are single-task keys; move them under a `tasks` mapping keyed by env id")
    if not cfg.get("tasks"):
        raise ValueError("tasks must map at least one env id to its settings")
    if DEFAULT_ARM not in cfg["arms"]:
        raise ValueError(f"arms must include {DEFAULT_ARM!r}, the comparison baseline")
    for arm, spec in cfg["arms"].items():
        if _is_online_spec(spec):
            given = spec["online"] or {}
            unknown = sorted(set(given) - {f.name for f in fields(OnlineConfig)})
            if unknown:
                raise ValueError(f"arm {arm!r}: unknown online settings {unknown}")
            OnlineConfig(**given)
    _validate_comparisons(cfg)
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
    reused = _load_reused(cfg, base)
    return Study(
        cfg=cfg,
        config_path=config_path,
        data=base / cfg.get("data_dir", "data"),
        results=base / cfg.get("results_dir", "results"),
        analytic_csv=base / cfg["analytic_csv"],
        mlflow_root=base / root if root is not None else None,
        reused=reused,
    )


def _load_reused(cfg: dict[str, Any], base: Path) -> Study | None:
    """Loads the study named by ``reuse_runs`` and checks that each reused arm is a finished, non-online arm there."""
    reuse = cfg.get("reuse_runs")
    # Only an absent or null entry means "reuse nothing"; an empty one is a typo that would silently retrain.
    if reuse is None:
        return None
    if not isinstance(reuse, dict):
        raise ValueError(f"reuse_runs must be a mapping with `config` and `arms`, got {reuse!r}")  # noqa: TRY004
    missing = [k for k in ("config", "arms") if reuse.get(k) is None]
    if missing:
        raise ValueError(f"reuse_runs needs `config` and `arms`; missing {missing}")
    other_path = (base / reuse["config"]).resolve()
    # Checked before loading that study, because two studies that reuse each other would load forever.
    if yaml.safe_load(other_path.read_text()).get("reuse_runs"):
        raise ValueError(f"reuse_runs: {other_path} itself reuses runs; name the study that trained them")
    other = load_study(other_path)
    for arm in reuse["arms"]:
        if arm not in cfg["arms"]:
            raise ValueError(f"reuse_runs: arm {arm!r} must also be listed in this study's arms")
        if arm not in other.cfg["arms"]:
            raise ValueError(f"reuse_runs: {other.config_path} has no arm {arm!r}")
        if other.is_online(arm):
            raise ValueError(f"reuse_runs: arm {arm!r} is an online arm in {other.config_path}; only baselines reuse")
    return other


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
