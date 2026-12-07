"""Reproducible run-manifest generation (MASTER_PROJECT.md §33)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from treescreen.common.constants import SCHEMA_VERSION_PROVISIONAL

TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "PyYAML",
    "scipy",
    "Pillow",
    "opencv-python-headless",
    "tifffile",
    "imageio",
    "scikit-learn",
    "torch",
    "pennylane",
    "matplotlib",
)


def get_git_state(repo_dir: Path | None = None) -> dict[str, Any]:
    """Return git commit hash and dirty flag, gracefully handling non-Git directories."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return {"git_commit": None, "git_dirty": None}

    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dirty = bool(status_out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        dirty = None

    return {"git_commit": commit, "git_dirty": dirty}


def hash_config(config_dict: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a configuration dictionary."""
    canonical = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_data_root_fingerprint(data_root: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint of metadata & manifest at data_root.

    Hashes file contents (not absolute local paths) so fingerprints are reproducible
    across machines without leaking private filesystem paths.
    """
    hasher = hashlib.sha256()
    candidates = [
        data_root / "manifest.yaml",
        data_root / "metadata" / "checksums.sha256",
        data_root / "metadata" / "trees.csv",
        data_root / "metadata" / "views.csv",
        data_root / "metadata" / "tomography.csv",
    ]
    for path in candidates:
        rel = path.relative_to(data_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        if path.exists() and path.is_file():
            hasher.update(b":present:")
            hasher.update(path.read_bytes())
        else:
            hasher.update(b":missing:")
    return hasher.hexdigest()


def collect_package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Collect installed versions of tracked packages."""
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def build_run_manifest(
    *,
    config_dict: dict[str, Any],
    device: str,
    data_root: Path,
    data_provenance: str | None,
    seeds: dict[str, int],
    schema_version: str = SCHEMA_VERSION_PROVISIONAL,
    repo_dir: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a run manifest dictionary.

    Note: `timestamp_utc` is non-deterministic across runs; all other fields are
    deterministic for identical code, config, environment, data_root, and seeds.
    """
    git_state = get_git_state(repo_dir)
    manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "data_provenance": data_provenance,
        "git_commit": git_state["git_commit"],
        "git_dirty": git_state["git_dirty"],
        "config_hash": hash_config(config_dict),
        "data_root_fingerprint": compute_data_root_fingerprint(data_root),
        "seeds": dict(sorted(seeds.items())),
        "device": device,
        "python_version": platform.python_version(),
        "package_versions": collect_package_versions(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    """Write run manifest JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return path
