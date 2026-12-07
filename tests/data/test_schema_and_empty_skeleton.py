"""Unit tests for schema 0.1.0-provisional and empty real-data skeleton."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from treescreen.data.loaders import TreeDataset
from treescreen.data.schema import (
    DATASET_STATUS_EMPTY,
    SCHEMA_VERSION,
    derive_all_labels,
)
from treescreen.data.splits import make_outer_splits
from treescreen.data.validate import validate_dataset


@pytest.mark.synthetic
def test_derived_labels_inclusive_boundaries() -> None:
    assert derive_all_labels(29.99) == {"y_30": 0, "y_20": 1, "y_40": 0}
    assert derive_all_labels(30.0) == {"y_30": 1, "y_20": 1, "y_40": 0}
    assert derive_all_labels(40.0) == {"y_30": 1, "y_20": 1, "y_40": 1}


@pytest.mark.synthetic
def test_empty_skeleton_layout_and_behavior(tmp_empty_root: Path) -> None:
    for rel in (
        "raw/rgb",
        "raw/thermal",
        "raw/tomography",
        "annotations",
        "interim",
        "processed",
        "splits",
    ):
        assert (tmp_empty_root / rel).is_dir()

    # Optional tables must not be created in empty skeleton
    assert not (tmp_empty_root / "metadata" / "inspection_ratings.csv").exists()
    assert not (tmp_empty_root / "metadata" / "followup_events.csv").exists()

    manifest = yaml.safe_load((tmp_empty_root / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["dataset_status"] == DATASET_STATUS_EMPTY
    assert manifest["data_provenance"] is None
    assert manifest["schema_version"] == SCHEMA_VERSION

    report = validate_dataset(tmp_empty_root)
    assert report.is_empty
    assert not report.has_errors
    assert any("EMPTY" in w for w in report.warnings)

    ds = TreeDataset.from_root(tmp_empty_root)
    assert ds.trees.empty
    assert ds.views.empty
    assert ds.labels.empty
    assert ds.ratings is None

    with pytest.raises(ValueError, match="zero supervised-eligible"):
        make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
