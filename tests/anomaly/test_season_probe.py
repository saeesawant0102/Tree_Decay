"""Tests for the exploratory grouped shortcut probe."""

import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.season_probe import grouped_shortcut_probe

pytestmark = pytest.mark.synthetic


def _data():
    ids = pd.Index([f"fake_{i}" for i in range(24)], name="tree_id")
    groups = pd.Series(np.repeat([f"g{i}" for i in range(8)], 3), index=ids)
    target = pd.Series(["a", "b", "a"] * 8, index=ids)
    features = pd.DataFrame({"emb_000": np.arange(24), "emb_001": np.arange(24) % 3}, index=ids)
    return features, target, groups


def test_probe_has_one_prediction_per_tree_and_group_disjoint_folds():
    features, target, groups = _data()
    result = grouped_shortcut_probe(features, target, groups, n_splits=4)
    pred = result["predictions"]
    assert pred.index.equals(features.index)
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["balanced_accuracy"] <= 1
    assert (
        pd.DataFrame({"group": groups, "fold": pred.fold}).groupby("group").fold.nunique().max()
        == 1
    )
    pd.testing.assert_frame_equal(
        pred, grouped_shortcut_probe(features, target, groups, n_splits=4)["predictions"]
    )


def test_probe_rejects_banned_or_misaligned_data():
    features, target, groups = _data()
    with pytest.raises(ValueError):
        grouped_shortcut_probe(features.assign(site_id=1), target, groups)
    with pytest.raises(ValueError, match="identical ordered indexes"):
        grouped_shortcut_probe(features, target.iloc[::-1], groups)
    with pytest.raises(ValueError, match="distinct groups"):
        grouped_shortcut_probe(features, target, groups, n_splits=9)
