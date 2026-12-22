"""Provenance sidecars for committed result files."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

DEFAULT_PACKAGES = ("gymnasium", "mujoco", "stable-baselines3", "torch", "numpy", "pandas", "highway-env")

# Results are rewritten during a run, so they must not mark the tree dirty for the tables that follow.
_DIRTY_PATHSPEC = (":(top)", ":(top,exclude,glob)studies/*/results/**")
_PACKAGE_DIR = Path(__file__).resolve().parent
# Checkout root (src/darb/ is two levels down).
REPO_ROOT = _PACKAGE_DIR.parents[1]


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def git_state(repo: Path = _PACKAGE_DIR) -> tuple[str | None, bool | None]:
    """Returns the HEAD sha and whether the work tree is dirty, ignoring ``studies/*/results``.

    Args:
        repo: Any path inside the repository; defaults to this package's checkout.

    Returns:
        ``(sha, dirty)``, each None when ``repo`` is not a git checkout.
    """
    sha = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain", "--", *_DIRTY_PATHSPEC)
    return (sha.strip() if sha is not None else None, bool(status.strip()) if status is not None else None)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def package_versions(packages: Sequence[str] = DEFAULT_PACKAGES) -> dict[str, str | None]:
    """Installed version of each distribution, None when it is not installed."""
    return {p: _version(p) for p in packages}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_meta(
    path: Path, config_path: Path, packages: Sequence[str] = DEFAULT_PACKAGES, notes: str | None = None
) -> Path:
    """Writes ``<path>.meta.json`` describing what produced ``path``.

    Args:
        path: The result file, already written.
        config_path: The study config used.
        packages: Distribution names whose versions are recorded.
        notes: Free text describing the file (e.g. column definitions); written only when given.

    Returns:
        The sidecar path.
    """
    sha, dirty = git_state()
    meta = {
        "file": path.name,
        "file_sha256": _sha256(path),
        "git_sha": sha,
        "git_dirty": dirty,
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "python": platform.python_version(),
        "versions": package_versions(packages),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if notes is not None:
        meta["notes"] = notes
    meta_path = path.with_name(path.name + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta_path


def write_table(
    df: pd.DataFrame,
    path: Path,
    config_path: Path,
    packages: Sequence[str] = DEFAULT_PACKAGES,
    notes: str | None = None,
) -> None:
    """Writes ``df`` as CSV with fixed float formatting, plus its provenance sidecar.

    Args:
        df: The table.
        path: Destination CSV path.
        config_path: The study config used.
        packages: Distribution names whose versions are recorded.
        notes: Free text for the sidecar, e.g. column definitions.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed precision so reruns diff cleanly and CSVs do not depend on float repr details.
    df.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    write_meta(path, config_path, packages, notes)
