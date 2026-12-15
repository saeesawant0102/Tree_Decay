"""Pytest configuration, shared fixtures, and real-data skip guard."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from treescreen.common.constants import ENV_DATA_ROOT
from treescreen.data.schema import create_empty_data_root
from treescreen.data.synthetic import generate_synthetic_dataset
from treescreen.data.validate import validate_dataset


@pytest.fixture()
def tmp_path() -> Iterator[Path]:
    """Provide a clean temporary directory avoiding pytest 9.2 WinError 5 CreateProcess lock."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        yield Path(tmpdir)


@pytest.fixture()
def tmp_synthetic_root(tmp_path: Path) -> Path:
    """Generate a temporary synthetic dataset root for unit/integration tests."""
    root = tmp_path / "syn_data"
    return generate_synthetic_dataset(root, n_trees=12, seed=12345)


@pytest.fixture()
def tmp_empty_root(tmp_path: Path) -> Path:
    """Generate a temporary empty §10 dataset skeleton."""
    root = tmp_path / "empty_data"
    return create_empty_data_root(root)


@pytest.fixture()
def committed_fixture_root() -> Path:
    """Return path to the committed small synthetic fixture under tests/fixtures/."""
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "synthetic_dataset"
    if not (fixture_dir / "manifest.yaml").exists():
        pytest.skip(
            "Committed fixture tests/fixtures/synthetic_dataset not yet generated "
            "(awaiting Python 3.11 .venv)."
        )
    return fixture_dir


@pytest.fixture()
def real_data_root() -> Path:
    """Return TREESCREEN_DATA_ROOT if and only if populated real data exist; else skip."""
    raw = os.environ.get(ENV_DATA_ROOT, "").strip()
    if not raw:
        pytest.skip(f"{ENV_DATA_ROOT} is not set; skipping real_data test.")
    root = Path(raw).expanduser().resolve()
    if not root.exists():
        pytest.skip(f"{ENV_DATA_ROOT} ({root}) does not exist; skipping real_data test.")

    report = validate_dataset(root)
    if report.is_empty:
        pytest.skip(
            "Data root is an empty skeleton (EMPTY_PENDING_REAL_DATA); skipping real_data test."
        )
    if report.summary.get("data_provenance") != "real":
        pytest.skip("Data root does not contain real-provenance data; skipping real_data test.")
    return root


# ---------------------------------------------------------------------------
# Phase 2 fixtures (synthetic scenes with known ground truth)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def scene_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-wide synthetic-scene data root. Treat as READ-ONLY (copy before writing)."""
    from treescreen.features.synthetic_scenes import generate_synthetic_scene_dataset

    return generate_synthetic_scene_dataset(
        tmp_path_factory.mktemp("scenes") / "root", n_trees=8, seed=2026
    )


@pytest.fixture(scope="session")
def scene_extraction(scene_root: Path):
    """Feature extraction of ``scene_root`` with the default configs/features.yaml."""
    from treescreen.data.loaders import TreeDataset
    from treescreen.features.assemble import extract_features
    from treescreen.features.config import load_feature_config

    cfg = load_feature_config(Path(__file__).resolve().parents[1] / "configs" / "features.yaml")
    return extract_features(TreeDataset.from_root(scene_root), cfg, keep_masks=True)
