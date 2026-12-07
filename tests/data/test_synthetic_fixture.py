"""Unit tests for synthetic generator and committed fixture agreement (P1-T08)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from treescreen.data.loaders import TreeDataset
from treescreen.data.synthetic import generate_synthetic_dataset


@pytest.mark.synthetic
def test_synthetic_generator_provenance_and_nulls(tmp_synthetic_root) -> None:
    manifest = yaml.safe_load((tmp_synthetic_root / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["data_provenance"] == "synthetic"
    assert not (tmp_synthetic_root / "metadata" / "inspection_ratings.csv").exists()

    ds = TreeDataset.from_root(tmp_synthetic_root)
    assert (ds.trees["data_provenance"] == "synthetic").all()
    assert ds.trees["latitude"].isna().all()
    assert ds.trees["longitude"].isna().all()
    assert (ds.views["is_primary_session"] == False).any()  # noqa: E712
    assert (ds.views["view_available"] == False).any()  # noqa: E712


@pytest.mark.synthetic
def test_committed_fixture_matches_generator(committed_fixture_root, tmp_path) -> None:
    regen = generate_synthetic_dataset(tmp_path / "regen", n_trees=12, seed=12345)

    ds_fix = TreeDataset.from_root(committed_fixture_root)
    ds_reg = TreeDataset.from_root(regen)

    pd.testing.assert_frame_equal(ds_fix.trees, ds_reg.trees)
    pd.testing.assert_frame_equal(ds_fix.views, ds_reg.views)
    pd.testing.assert_frame_equal(ds_fix.labels, ds_reg.labels)

    avail_mask = ds_fix.views["view_available"].fillna(False).astype(bool)
    first_vid = str(ds_fix.views.loc[avail_mask, "view_id"].iloc[0])
    np.testing.assert_array_equal(ds_fix.load_rgb(first_vid), ds_reg.load_rgb(first_vid))
