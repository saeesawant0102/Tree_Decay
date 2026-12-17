"""Integration: Phase 1 loader (Contract C1) -> Phase 2 feature tables (Contract C2) + CLIs.

SYNTHETIC DATA ONLY — demonstrates executability, not scientific validity.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from treescreen.common.config import load_config
from treescreen.data.loaders import TreeDataset
from treescreen.data.splits import make_outer_splits
from treescreen.data.validate import validate_dataset
from treescreen.features.assemble import extract_features
from treescreen.features.config import load_feature_config
from treescreen.features.store import (
    load_feature_tables,
    validate_feature_tables,
    write_feature_tables,
)

pytestmark = pytest.mark.synthetic


def _run(args: list[str], env_root: Path, out_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(env_root))
    monkeypatch.setenv("TREESCREEN_OUTPUT_ROOT", str(out_root))
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, check=False)


def test_c1_to_c2_contract_with_splits(
    monkeypatch: pytest.MonkeyPatch, scene_root: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(scene_root))
    cfg = load_config("configs/paths.yaml")
    assert validate_dataset(cfg.data_root, cfg.dataset).is_valid
    ds = TreeDataset.from_config(cfg)
    res = extract_features(ds, load_feature_config("configs/features.yaml"))
    write_feature_tables(tmp_path / "processed", res.views, res.trees, res.manifest)
    ft = load_feature_tables(tmp_path / "processed")
    assert validate_feature_tables(ft) == []
    # every tree in Phase 1 metadata appears exactly once; splits' trees can index the tables
    assert set(ft.trees["tree_id"]) == set(ds.trees["tree_id"].astype(str))
    splits = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
    fold = splits.folds[0]
    arr = ft.view_matrix(fold.train_tree_ids)
    assert arr.X.shape == (len(fold.train_tree_ids), 6, 4)
    # unlabelled trees still get features (never labels): DR-28 handled downstream
    assert set(splits.unlabelled_tree_ids) <= set(ft.trees["tree_id"])
    # covariates passed through unchanged for downstream B1/B2 and the model
    merged = ft.trees.merge(
        ds.trees[["tree_id", "street_block_id"]].astype(str), on="tree_id", suffixes=("", "_p1")
    )
    assert (merged["street_block_id"] == merged["street_block_id_p1"]).all()


def test_cli_extract_features_writes_valid_deterministic_tables(
    monkeypatch: pytest.MonkeyPatch, scene_root: Path, tmp_path: Path
) -> None:
    root = Path(shutil.copytree(scene_root, tmp_path / "root"))
    cmd = [
        "scripts/03_extract_features.py",
        "--config",
        "configs/features.yaml",
        "--save-qc",
        "--save-masks",
    ]
    r1 = _run(cmd, root, tmp_path / "out", monkeypatch)
    assert r1.returncode == 0, r1.stderr
    assert "SYNTHETIC DATA" in r1.stdout
    ft1 = load_feature_tables(root / "processed")
    assert validate_feature_tables(ft1) == []
    assert (root / "interim" / "qc" / "descriptor_histograms.png").exists()
    assert list((root / "interim" / "masks").rglob("*_trunk.png"))
    assert list((tmp_path / "out" / "runs").glob("03_extract_features_*/run_manifest.json"))

    r2 = _run(
        ["scripts/03_extract_features.py", "--out-dir", str(tmp_path / "again")],
        root,
        tmp_path / "out",
        monkeypatch,
    )
    assert r2.returncode == 0, r2.stderr
    ft2 = load_feature_tables(tmp_path / "again")
    pd.testing.assert_frame_equal(ft1.views, ft2.views)
    pd.testing.assert_frame_equal(ft1.trees, ft2.trees)


def test_cli_extract_features_on_phase1_fixture(
    monkeypatch: pytest.MonkeyPatch, committed_fixture_root: Path, tmp_path: Path
) -> None:
    root = Path(shutil.copytree(committed_fixture_root, tmp_path / "fx"))
    r = _run(["scripts/03_extract_features.py"], root, tmp_path / "out", monkeypatch)
    assert r.returncode == 0, r.stderr
    assert validate_feature_tables(load_feature_tables(root / "processed")) == []


def test_cli_extract_features_error_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_empty_root: Path, tmp_path: Path
) -> None:
    empty = _run(["scripts/03_extract_features.py"], tmp_empty_root, tmp_path / "out", monkeypatch)
    assert empty.returncode == 1 and "empty skeleton" in empty.stderr
    assert not list((tmp_empty_root / "processed").glob("*.parquet"))
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("segmentation:\n  backend: mask2former\n", encoding="utf-8")
    cfg_err = _run(
        ["scripts/03_extract_features.py", "--config", str(bad_cfg)],
        tmp_empty_root,
        tmp_path / "out",
        monkeypatch,
    )
    assert cfg_err.returncode == 2 and "PLANNED" in cfg_err.stderr


def test_cli_pilot_repeatability(
    monkeypatch: pytest.MonkeyPatch, scene_root: Path, tmp_path: Path
) -> None:
    out = tmp_path / "rep"
    r = _run(
        ["scripts/11_pilot_repeatability.py", "--out-dir", str(out)],
        scene_root,
        tmp_path / "o",
        monkeypatch,
    )
    assert r.returncode == 0, r.stderr
    summary = json.loads((out / "repeatability_summary.json").read_text(encoding="utf-8"))
    assert summary["tau_decision_DR14"] == "undecided_tolerance_not_set"
    assert summary["tau_n_groups"] > 0 and summary["mean_iou"]["trunk"] > 0.99
    assert summary["notice"].startswith("SYNTHETIC")
