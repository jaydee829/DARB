"""Env-selection study runner (spec Phase B: P2 probes, P3 weights, P4 reweighting sensitivity).

Usage: ``uv run python studies/env_selection/run.py <command> --config studies/env_selection/config.yaml``.

Commands run in this order under ``all``: ``probe-random``, ``train-default``, ``probe-trained``, ``weights``,
``train-arms``, ``evaluate``, ``figures``. Each is idempotent: probes and runs under ``data_dir`` are reused only
if the settings they were made with (stored beside them) match the current config, otherwise the command stops
with ``StaleArtifactError``. Evaluations are recomputed when their settings change. Tables and figures are always
rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from darb.probes.gradient import (
    ProbeData,
    collect,
    drop_sparse_event_steps,
    gradient_stats,
    load,
    observed_range,
    running_max,
    save,
)
from darb.provenance import DEFAULT_PACKAGES, write_meta, write_table
from darb.study import darb_arm_weights, equal_arm_weights, range_sensitivity_rows, seed_mean_darb, weight_rows
from darb.training import component_env, evaluate_yardstick, load_policy, make_env, train_ppo

ARMS = ("default", "equal", "darb")
# Whether a dense term's |Δf| on steps where a sparse term changes value (a crash, a fall) counts toward its max
# gradient. A theory choice, so it is reported both ways and the DARB arm needs an explicit `arm_variant`.
VARIANTS = ("all_steps", "exclude_sparse_event_steps")
POLICIES = ("random", "trained")
# Fixed categorical order (one hue per arm / policy, never cycled).
COLORS = ("#257de0", "#f47230", "#00b894")


class StaleArtifactError(RuntimeError):
    """An existing probe or run was made with settings that differ from the current config."""


class ArmVariantNotChosenError(RuntimeError):
    """The DARB arm was requested but the config does not say which gradient variant to use."""


@dataclass
class Study:
    """A loaded config with resolved paths."""

    cfg: dict[str, Any]
    config_path: Path
    data: Path
    results: Path
    tasks: dict[str, dict[str, Any]]

    def param(self, task: str, key: str) -> Any:
        """A per-task override if present, else the top-level value."""
        return self.tasks[task].get(key, self.cfg.get(key))

    def arm_variant(self) -> str:
        """The configured DARB-arm variant.

        Raises:
            ArmVariantNotChosenError: If ``arm_variant`` is unset.
            ValueError: If it is not one of ``VARIANTS``.
        """
        v = self.cfg.get("arm_variant")
        if v is None:
            raise ArmVariantNotChosenError(
                f"config key `arm_variant` is unset. The DARB arm depends on a theory choice that is reserved for "
                f"you: whether dense |Δf| on steps where a sparse term fires (highway collisions, MuJoCo falls) "
                f"counts toward max|Δf|. Set `arm_variant` in {self.config_path} to one of {list(VARIANTS)}; "
                "weights.csv and kc_spread.csv report both."
            )
        if v not in VARIANTS:
            raise ValueError(f"arm_variant {v!r} must be one of {list(VARIANTS)}")
        return str(v)

    def env_kwargs(self, task: str) -> dict[str, Any]:
        return dict(self.tasks[task].get("env_kwargs") or {})

    def probe_path(self, task: str, policy: str, seed: int) -> Path:
        return self.data / "probes" / task / f"{policy}_seed{seed}.npz"

    def run_dir(self, task: str, arm: str, seed: int) -> Path:
        return self.data / "runs" / task / arm / f"seed{seed}"

    def packages(self) -> list[str]:
        fams = [f.get("package") for f in self.cfg["families"].values()]
        return list(dict.fromkeys([*DEFAULT_PACKAGES, *(p for p in fams if p)]))

    def config_sha256(self) -> str:
        return hashlib.sha256(self.config_path.read_bytes()).hexdigest()

    def table(self, df: pd.DataFrame, name: str) -> None:
        write_table(df, self.results / f"{name}.csv", self.config_path, self.packages())


def load_study(config_path: Path) -> Study:
    """Reads the config; relative paths resolve against the config file's directory.

    Raises:
        ValueError: If a task's probe seeds are not a multiple of its train seeds. Trained probes cycle over the
            training policies and the bootstrap resamples policies, so every policy needs the same probe count.
    """
    config_path = config_path.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    base = config_path.parent
    tasks = {tid: dict(t or {}) for fam in cfg["families"].values() for tid, t in fam["tasks"].items()}
    study = Study(cfg, config_path, base / cfg.get("data_dir", "data"), base / cfg.get("results_dir", "results"), tasks)
    for task in tasks:
        n_probe, n_train = len(cfg["probe_seeds"]), len(study.param(task, "train_seeds"))
        if n_probe % n_train:
            raise ValueError(f"{task}: {n_probe} probe seeds is not a multiple of {n_train} train seeds")
    return study


# ---- settings fingerprints -----------------------------------------------------------------------------------


def _norm(d: Any) -> Any:
    """JSON round trip, so stored and freshly built settings compare equal."""
    return json.loads(json.dumps(d, sort_keys=True))


def settings_path(probe: Path) -> Path:
    """The settings sidecar stored beside a probe file."""
    return probe.with_name(probe.name + ".settings.json")


def run_settings(
    study: Study, task: str, arm: str, seed: int, weights: dict | None, variant: str | None = None
) -> dict[str, Any]:
    """Everything a training run's result depends on (the DARB arm's weights and variant included)."""
    return _norm(
        {
            "task": task,
            "arm": arm,
            "seed": seed,
            "weights": weights,
            "arm_variant": variant,
            "steps": int(study.param(task, "train_timesteps")),
            "n_envs": int(study.param(task, "n_envs")),
            "env_kwargs": study.env_kwargs(task),
            "ppo_kwargs": dict(study.param(task, "ppo_kwargs") or {}),
        }
    )


def policy_seed(study: Study, task: str, i: int) -> int:
    """Training seed of the default-arm policy behind trained probe number ``i``."""
    train_seeds = study.param(task, "train_seeds")
    return train_seeds[i % len(train_seeds)]


def probe_settings(study: Study, task: str, policy: str, i: int) -> dict[str, Any]:
    """Everything a probe trace depends on; trained probes include their policy run's settings."""
    d: dict[str, Any] = {
        "task": task,
        "policy": policy,
        "seed": study.cfg["probe_seeds"][i],
        "n_steps": int(study.param(task, "probe_steps")),
        "env_kwargs": study.env_kwargs(task),
    }
    if policy == "trained":
        d["deterministic"] = False
        d["source_run"] = run_settings(study, task, "default", policy_seed(study, task, i), None)
    return _norm(d)


def _check(what: Path, stored: dict[str, Any] | None, expected: dict[str, Any]) -> None:
    if stored is None:
        raise StaleArtifactError(
            f"{what} has no settings record, so it cannot be checked against the config; delete or move it, or use "
            "a fresh data_dir"
        )
    if stored != expected:
        keys = sorted(k for k in set(stored) | set(expected) if stored.get(k) != expected.get(k))
        raise StaleArtifactError(
            f"{what} was made with different settings (differs in {keys}: stored "
            f"{ {k: stored.get(k) for k in keys} }, config gives { {k: expected.get(k) for k in keys} }); delete or "
            "move it, or use a fresh data_dir"
        )


def _stored_run_settings(run: Path) -> dict[str, Any] | None:
    f = run / "run.json"
    return json.loads(f.read_text()).get("settings") if f.exists() else None


def check_run(run: Path, expected: dict[str, Any]) -> None:
    """Raises ``StaleArtifactError`` unless ``run`` holds a finished run made with ``expected`` settings."""
    if not (run / "model.zip").exists():
        raise FileNotFoundError(f"{run} missing; run the training command first")
    _check(run, _stored_run_settings(run), expected)


def check_probe(path: Path, expected: dict[str, Any]) -> None:
    """Raises ``StaleArtifactError`` unless the probe at ``path`` was made with ``expected`` settings."""
    sp = settings_path(path)
    _check(path, json.loads(sp.read_text()) if sp.exists() else None, expected)


# ---- job execution -------------------------------------------------------------------------------------------


def _init_worker(threads: int) -> None:
    torch.set_num_threads(threads)


def longest_first(jobs: Sequence[dict[str, Any]], cost: Callable[[dict[str, Any]], float]) -> list[dict[str, Any]]:
    """Orders jobs by descending estimated cost, so the long ones (highway) don't start last and set the wall time."""
    return sorted(jobs, key=cost, reverse=True)


def _job_cost(study: Study, task: str, steps: int) -> float:
    return steps * float(study.param(task, "step_cost_s") or 1.0)


def run_jobs(fn: Callable[..., Any], jobs: Sequence[dict[str, Any]], study: Study) -> list[Any]:
    """Runs ``fn(**job)`` for each job, in a spawn process pool when ``jobs`` > 1 in the config."""
    n = int(study.cfg.get("jobs", 1))
    threads = int(study.cfg.get("torch_threads", 1))
    if n <= 1 or len(jobs) <= 1:
        _init_worker(threads)
        return [fn(**j) for j in jobs]
    with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_init_worker, initargs=(threads,)) as ex:
        futures = [ex.submit(fn, **j) for j in jobs]
        return [f.result() for f in futures]


def _probe_job(
    task: str, env_kwargs: dict, seed: int, n_steps: int, out: str, policy_run: str | None, settings: dict
) -> str:
    env = make_env(task, **env_kwargs)
    # Trained probes sample from the policy: that is the action distribution training explores.
    policy = load_policy(Path(policy_run), deterministic=False, seed=seed) if policy_run else None
    data = collect(component_env(env), n_steps, seed, policy)
    final = Path(out)
    tmp = final.with_suffix(".tmp.npz")
    save(data, tmp)
    # Settings first: a probe file is only ever visible together with its record.
    settings_path(final).write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    tmp.rename(final)
    return out


def _train_job(
    task: str,
    weights: dict | None,
    seed: int,
    steps: int,
    out: str,
    n_envs: int,
    env_kwargs: dict,
    ppo_kwargs: dict,
    metadata: dict,
) -> str:
    final = Path(out)
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    train_ppo(
        task,
        weights,
        seed,
        steps,
        tmp,
        n_envs=n_envs,
        env_kwargs=env_kwargs,
        ppo_kwargs=ppo_kwargs,
        metadata=metadata,
    )
    tmp.rename(final)
    return out


def _eval_job(run_dir: str, task: str, n_episodes: int, seed: int, settings: dict) -> dict[str, Any]:
    y: dict[str, Any] = dict(evaluate_yardstick(Path(run_dir), task, n_episodes, seed))
    y["settings"] = settings
    (Path(run_dir) / "yardstick.json").write_text(json.dumps(y, indent=2, sort_keys=True) + "\n")
    return y


# ---- commands ------------------------------------------------------------------------------------------------


def _probe(study: Study, policy: str) -> None:
    jobs = []
    for task in study.tasks:
        for i, seed in enumerate(study.cfg["probe_seeds"]):
            out = study.probe_path(task, policy, seed)
            expected = probe_settings(study, task, policy, i)
            policy_run = None
            if policy == "trained":
                run = study.run_dir(task, "default", policy_seed(study, task, i))
                check_run(run, expected["source_run"])
                policy_run = str(run)
            if out.exists():
                check_probe(out, expected)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            jobs.append(
                {
                    "task": task,
                    "env_kwargs": study.env_kwargs(task),
                    "seed": seed,
                    "n_steps": expected["n_steps"],
                    "out": str(out),
                    "policy_run": policy_run,
                    "settings": expected,
                }
            )
    run_jobs(_probe_job, longest_first(jobs, lambda j: _job_cost(study, j["task"], j["n_steps"])), study)


def cmd_probe_random(study: Study) -> None:
    _probe(study, "random")


def cmd_probe_trained(study: Study) -> None:
    _probe(study, "trained")


def _train(study: Study, arms: Sequence[str]) -> None:
    variant = study.arm_variant() if "darb" in arms else None
    jobs = []
    for task in study.tasks:
        weights = arm_weights(study, task, variant) if any(a != "default" for a in arms) else {"default": None}
        for arm in arms:
            for seed in study.param(task, "train_seeds"):
                out = study.run_dir(task, arm, seed)
                expected = run_settings(study, task, arm, seed, weights[arm], variant if arm == "darb" else None)
                if out.exists():
                    check_run(out, expected)
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                jobs.append(
                    {
                        "task": task,
                        "weights": weights[arm],
                        "seed": seed,
                        "steps": expected["steps"],
                        "out": str(out),
                        "n_envs": expected["n_envs"],
                        "env_kwargs": expected["env_kwargs"],
                        "ppo_kwargs": expected["ppo_kwargs"],
                        "metadata": {"settings": expected, "config_sha256": study.config_sha256()},
                    }
                )
    run_jobs(_train_job, longest_first(jobs, lambda j: _job_cost(study, j["task"], j["steps"])), study)


def cmd_train_default(study: Study) -> None:
    _train(study, ["default"])


def cmd_train_arms(study: Study) -> None:
    _train(study, ["equal", "darb"])


def _specs(study: Study, task: str) -> list:
    return component_env(make_env(task, **study.env_kwargs(task))).specs


def _bounds(specs: Sequence[Any]) -> dict[str, tuple[float, float]]:
    return {s.name: s.bounds for s in specs if s.bounds is not None}


def _load_probes(study: Study, task: str, policy: str) -> list:
    """Loads a task's probes, refusing any made with settings other than the config's."""
    probes = []
    for i, seed in enumerate(study.cfg["probe_seeds"]):
        path = study.probe_path(task, policy, seed)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run probe-{policy} first")
        check_probe(path, probe_settings(study, task, policy, i))
        probes.append(load(path))
    return probes


def _groups(study: Study, task: str, policy: str) -> list[int] | None:
    """Bootstrap units: trained probes of one policy are resampled together; random probes are independent."""
    if policy != "trained":
        return None
    return [policy_seed(study, task, i) for i in range(len(study.cfg["probe_seeds"]))]


def variant_probes(probes: Sequence[ProbeData], specs: Sequence[Any], variant: str) -> list[ProbeData]:
    """Applies a gradient variant to probe traces (see ``VARIANTS``)."""
    if variant == "all_steps":
        return list(probes)
    sparse = [s.name for s in specs if s.kind == "sparse"]
    return [drop_sparse_event_steps(p, sparse) for p in probes]


def arm_weights(study: Study, task: str, variant: str | None) -> dict[str, dict[str, float] | None]:
    """P4 dense weights per arm. Default is None (env reward untouched); DARB uses trained-policy statistics.

    Args:
        study: The loaded config.
        task: Task id.
        variant: Gradient variant for the DARB arm; the arm is omitted when None.

    Raises:
        ValueError: If the DARB arm would be degenerate (a zero or non-finite weight).
    """
    specs = _specs(study, task)
    dense = [s for s in specs if s.kind == "dense"]
    k_gym = {s.name: s.weight for s in dense}
    arms: dict[str, dict[str, float] | None] = {"default": None, "equal": equal_arm_weights(list(k_gym))}
    if variant is None:
        return arms
    stat = study.cfg["arm_stat"]
    probes = variant_probes(_load_probes(study, task, "trained"), specs, variant)
    agg = seed_mean_darb(probes, list(k_gym), stat, int(study.param(task, "half_life")), _bounds(dense))
    arms["darb"] = darb_arm_weights(k_gym, agg["k_c"], agg["range"], label=f"{task}/{stat}/{variant} (trained probes)")
    return arms


def cmd_weights(study: Study) -> None:
    grad_rows, rows, spreads, sens_rows, arm_rows = [], [], [], [], []
    chosen = study.cfg.get("arm_variant")
    if chosen is not None:
        study.arm_variant()  # validates the value
    for task in study.tasks:
        specs = _specs(study, task)
        k_gym = {s.name: s.weight for s in specs if s.kind == "dense"}
        half_life = int(study.param(task, "half_life"))
        for policy in POLICIES:
            raw_probes = _load_probes(study, task, policy)
            for variant in VARIANTS:
                probes = variant_probes(raw_probes, specs, variant)
                for seed, p in zip(study.cfg["probe_seeds"], probes, strict=True):
                    for s in specs:
                        j = p.names.index(s.name)
                        st = gradient_stats(p.abs_df[:, j], half_life) if np.any(np.isfinite(p.abs_df[:, j])) else {}
                        grad_rows.append(
                            {
                                "task": task,
                                "policy": policy,
                                "variant": variant,
                                "seed": seed,
                                "component": s.name,
                                "kind": s.kind,
                                **st,
                                "observed_range": observed_range(p.f[:, j]),
                                "bound_min": s.bounds[0] if s.bounds else None,
                                "bound_max": s.bounds[1] if s.bounds else None,
                                "steps": len(p.f),
                            }
                        )
                for stat in study.cfg["stats"]:
                    comp_rows, spread = weight_rows(
                        probes,
                        k_gym,
                        stat,
                        half_life,
                        int(study.cfg["bootstrap_resamples"]),
                        int(study.cfg["bootstrap_seed"]),
                        bounds=_bounds(specs),
                        groups=_groups(study, task, policy),
                    )
                    head = {"task": task, "policy": policy, "variant": variant, "stat": stat}
                    rows += [{**head, **r} for r in comp_rows]
                    unit = "policy" if policy == "trained" else "seed"
                    spreads.append({**head, **spread, "bootstrap_unit": unit})
                    sens = range_sensitivity_rows(probes, k_gym, stat, half_life, _bounds(specs))
                    sens_rows += [{**head, **r} for r in sens]
    # Written before the arms are built: a degenerate DARB arm raises, and the flags in these tables are how
    # the degeneracy is diagnosed.
    study.table(pd.DataFrame(grad_rows), "gradient_stats")
    study.table(pd.DataFrame(rows), "weights")
    study.table(pd.DataFrame(spreads), "kc_spread")
    study.table(pd.DataFrame(sens_rows), "range_sensitivity")
    for task in study.tasks:
        specs = _specs(study, task)
        for arm, w in arm_weights(study, task, chosen).items():
            for s in specs:
                weight = s.weight if (w is None or s.kind != "dense") else w[s.name]
                arm_rows.append(
                    {
                        "task": task,
                        "arm": arm,
                        "variant": chosen if arm == "darb" else None,
                        "component": s.name,
                        "kind": s.kind,
                        "weight": weight,
                    }
                )
    study.table(pd.DataFrame(arm_rows), "arm_weights")


def cmd_evaluate(study: Study) -> None:
    jobs, cached = [], {}
    eval_seed = int(study.cfg["eval_seed"])
    variant = study.arm_variant()
    for task in study.tasks:
        n_ep = int(study.param(task, "eval_episodes"))
        weights = arm_weights(study, task, variant)
        for arm in ARMS:
            for seed in study.param(task, "train_seeds"):
                run = study.run_dir(task, arm, seed)
                rs = run_settings(study, task, arm, seed, weights[arm], variant if arm == "darb" else None)
                check_run(run, rs)
                settings = _norm({"run": rs, "n_episodes": n_ep, "seed": eval_seed})
                f = run / "yardstick.json"
                if f.exists():
                    y = json.loads(f.read_text())
                    # Evaluations are cheap and nothing downstream reuses them, so stale ones are recomputed.
                    if y.get("settings") == settings:
                        cached[(task, arm, seed)] = y
                        continue
                jobs.append(
                    (
                        (task, arm, seed),
                        {
                            "run_dir": str(run),
                            "task": task,
                            "n_episodes": n_ep,
                            "seed": eval_seed,
                            "settings": settings,
                        },
                    )
                )
    jobs.sort(key=lambda kj: _job_cost(study, kj[1]["task"], kj[1]["n_episodes"]), reverse=True)
    for key, y in zip([k for k, _ in jobs], run_jobs(_eval_job, [j for _, j in jobs], study), strict=True):
        cached[key] = y
    rows = [
        {"task": t, "arm": a, "seed": s, "mean": y["mean"], "std": y["std"], "n_episodes": int(y["n_episodes"])}
        for (t, a, s), y in sorted(cached.items(), key=lambda kv: (kv[0][0], ARMS.index(kv[0][1]), kv[0][2]))
    ]
    df = pd.DataFrame(rows)
    study.table(df, "yardstick")
    summary = (
        df.groupby(["task", "arm"], sort=False)["mean"]
        .agg(n_seeds="count", mean_return="mean", std_across_seeds=lambda x: float(np.std(x)))
        .reset_index()
    )
    study.table(summary, "yardstick_summary")


def _save_fig(study: Study, fig: Any, name: str) -> None:
    out = study.results / "figures" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_meta(out, study.config_path, study.packages())


def _axes(n: int) -> tuple[Any, np.ndarray]:
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.8), squeeze=False)
    return fig, axes[0]


def cmd_figures(study: Study) -> None:
    tasks = list(study.tasks)
    seed0 = study.cfg["probe_seeds"][0]

    # P2 convergence: running max of |df| per dense component, as a fraction of its final value.
    fig, axes = _axes(len(tasks))
    for ax, task in zip(axes, tasks, strict=True):
        dense = [s.name for s in _specs(study, task) if s.kind == "dense"]
        for pi, policy in enumerate(POLICIES):
            p = load(study.probe_path(task, policy, seed0))
            for c, ls in zip(dense, ("-", "--", ":"), strict=False):
                rm = running_max(p.abs_df[:, p.names.index(c)])
                final = np.nanmax(rm) if np.any(np.isfinite(rm)) else np.nan
                # A component that never changes has final max 0: plot it flat at 0 rather than dividing by 0.
                frac = rm / final if final > 0 else np.zeros_like(rm)
                ax.plot(np.arange(len(rm)), frac, color=COLORS[pi], ls=ls, lw=1.5, label=f"{policy} {c}")
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("probe step")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6, frameon=False)
    axes[0].set_ylabel("running max |Δf| / final")
    _save_fig(study, fig, "convergence")

    # P3 spread with bootstrap CI, per stat and policy.
    shown = study.cfg.get("arm_variant") or VARIANTS[0]
    spread = pd.read_csv(study.results / "kc_spread.csv")
    spread = spread[spread.variant == shown]
    stats = list(study.cfg["stats"])
    fig, axes = _axes(len(tasks))
    for ax, task in zip(axes, tasks, strict=True):
        for pi, policy in enumerate(POLICIES):
            d = spread[(spread.task == task) & (spread.policy == policy)].set_index("stat").loc[stats]
            x = np.arange(len(stats)) + (pi - 0.5) * 0.25
            unbounded = ~np.isfinite(d.ci_high.to_numpy())
            hi = np.where(unbounded, d.kc_spread, d.ci_high)
            err = np.vstack([d.kc_spread - d.ci_low, hi - d.kc_spread])
            ax.errorbar(x, d.kc_spread, yerr=err, fmt="o", ms=5, color=COLORS[pi], label=policy, capsize=2)
            for xi, yi in zip(x[unbounded], d.kc_spread.to_numpy()[unbounded], strict=True):
                ax.annotate("CI to inf", (xi, yi), xytext=(0, 6), textcoords="offset points", fontsize=6, ha="center")
        ax.axhline(1.0, color="#9c9c9c", lw=1)
        ax.set_xticks(np.arange(len(stats)), stats, fontsize=7)
        ax.set_title(task, fontsize=9)
    axes[0].set_ylabel(f"max k_c / min k_c (95% CI)\n{shown}")
    axes[-1].legend(fontsize=7, frameon=False)
    _save_fig(study, fig, "kc_spread")

    # P4 yardstick per arm, one dot per training seed.
    if not (study.results / "yardstick.csv").exists():
        return  # evaluate has not run (it needs arm_variant)
    yard = pd.read_csv(study.results / "yardstick.csv")
    fig, axes = _axes(len(tasks))
    for ax, task in zip(axes, tasks, strict=True):
        for ai, arm in enumerate(ARMS):
            v = yard[(yard.task == task) & (yard.arm == arm)]["mean"].to_numpy()
            ax.plot(np.full(len(v), ai), v, "o", ms=6, color=COLORS[ai])
            if len(v):
                ax.hlines(v.mean(), ai - 0.25, ai + 0.25, color=COLORS[ai], lw=2)
        ax.set_xticks(range(len(ARMS)), ARMS, fontsize=8)
        ax.set_xlim(-0.5, len(ARMS) - 0.5)
        ax.set_title(task, fontsize=9)
    axes[0].set_ylabel("default-weighted return")
    _save_fig(study, fig, "yardstick")


COMMANDS: dict[str, Callable[[Study], None]] = {
    "probe-random": cmd_probe_random,
    "train-default": cmd_train_default,
    "probe-trained": cmd_probe_trained,
    "weights": cmd_weights,
    "train-arms": cmd_train_arms,
    "evaluate": cmd_evaluate,
    "figures": cmd_figures,
}


def main(argv: Sequence[str] | None = None) -> None:
    """Parses arguments and runs one command, or all of them in order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    study = load_study(args.config)
    for name in COMMANDS if args.command == "all" else [args.command]:
        print(f"[run.py] {name}", flush=True)
        COMMANDS[name](study)


if __name__ == "__main__":
    main()
