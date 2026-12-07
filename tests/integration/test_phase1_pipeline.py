"""Integration tests for Phase 1 pipeline: fixtures -> loaders -> validate -> splits + CLIs."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from treescreen.common.config import load_config
from treescreen.data.loaders import TreeDataset
from treescreen.data.splits import inner_splits, make_outer_splits
from treescreen.data.validate import validate_dataset


@pytest.mark.synthetic
def test_phase1_end_to_end_synthetic(monkeypatch: pytest.MonkeyPatch, tmp_synthetic_root) -> None:
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_synthetic_root))
    cfg = load_config("configs/paths.yaml")

    report = validate_dataset(cfg.data_root, cfg.dataset)
    assert report.is_valid

    ds = TreeDataset.from_config(cfg)
    block5 = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
    lowo = make_outer_splits(ds.trees, ds.labels, kind="lowo", seed=12345)
    assert len(block5.folds) == 5
    assert len(lowo.folds) == 3

    in_folds = inner_splits(
        block5.folds[0].train_tree_ids,
        n_inner=None,
        seed=12345,
        trees=ds.trees,
        labels=ds.labels,
    )
    assert len(in_folds) >= 2


@pytest.mark.synthetic
def test_cli_validate_and_make_splits_deterministic(
    monkeypatch: pytest.MonkeyPatch, tmp_synthetic_root
) -> None:
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_synthetic_root))

    val_res = subprocess.run(
        [sys.executable, "scripts/01_validate_dataset.py", "--config", "configs/paths.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_res.returncode == 0, val_res.stderr

    split_cmd = [
        sys.executable,
        "scripts/02_make_splits.py",
        "--config",
        "configs/paths.yaml",
        "--seed",
        "12345",
    ]
    r1 = subprocess.run(split_cmd, capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stderr
    out_file = tmp_synthetic_root / "splits" / "splits_0.1.0-provisional_12345.json"
    first_bytes = out_file.read_bytes()

    r2 = subprocess.run(split_cmd, capture_output=True, text=True, check=False)
    assert r2.returncode == 0, r2.stderr
    assert out_file.read_bytes() == first_bytes

    payload = json.loads(first_bytes.decode("utf-8"))
    assert "block5" in payload and "lowo" in payload
    assert "latitude" not in first_bytes.decode("utf-8")


@pytest.mark.synthetic
def test_cli_fixture_validate_error_exit_and_empty_skeleton(
    monkeypatch: pytest.MonkeyPatch, committed_fixture_root, tmp_empty_root, tmp_synthetic_root
) -> None:
    # 1. Committed fixture validates cleanly via CLI
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(committed_fixture_root))
    fix_res = subprocess.run(
        [sys.executable, "scripts/01_validate_dataset.py", "--config", "configs/paths.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fix_res.returncode == 0, fix_res.stderr
    assert "Validation status: VALID" in fix_res.stdout

    # 2. Empty skeleton reports EMPTY_PENDING_REAL_DATA and make_splits refuses without writing file
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_empty_root))
    empty_val = subprocess.run(
        [sys.executable, "scripts/01_validate_dataset.py", "--config", "configs/paths.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert empty_val.returncode == 0, empty_val.stderr
    assert "EMPTY_PENDING_REAL_DATA" in empty_val.stdout

    empty_split = subprocess.run(
        [
            sys.executable,
            "scripts/02_make_splits.py",
            "--config",
            "configs/paths.yaml",
            "--seed",
            "12345",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert empty_split.returncode == 1
    assert list((tmp_empty_root / "splits").glob("*.json")) == []

    # 3. Corrupted dataset causes non-zero exit from 01_validate_dataset.py
    (tmp_synthetic_root / "metadata" / "tomography.csv").unlink()
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_synthetic_root))
    bad_val = subprocess.run(
        [sys.executable, "scripts/01_validate_dataset.py", "--config", "configs/paths.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_val.returncode == 1
