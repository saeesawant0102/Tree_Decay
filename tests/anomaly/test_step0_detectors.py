"""Ensure detector and calibration data only use sound training trees."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from treescreen.anomaly.step0_detectors import fit_sound_detector
from treescreen.interfaces import build_fold, load_bundle

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


@pytest.mark.parametrize("kind", ["mahalanobis", "unentangled", "classical_ae"])
def test_fit_and_calibration_use_only_disjoint_sound_training_trees(kind):
    train, test = build_fold(load_bundle(FIXTURE), 0, 0)
    detector, scorer, split = fit_sound_detector(train, kind)
    assert not set(split.fit_tree_ids) & set(split.heldback_tree_ids)
    used = set(split.fit_tree_ids) | set(split.heldback_tree_ids)
    assert used <= set(train.y.index[train.y.eq(0)])
    assert not used & set(test.tree_ids)
    assert np.isfinite(scorer.transform(detector.distance(split.heldback_views))).all()
    altered = train.feature_views.copy()
    cols = [f"cue_{cue}" for cue in train.cue_order]
    altered.loc[altered.tree_id.isin(train.y.index[train.y.eq(1)]), cols] = 1e6
    detector2, scorer2, split2 = fit_sound_detector(replace(train, feature_views=altered), kind)
    assert split.fit_tree_ids == split2.fit_tree_ids
    np.testing.assert_allclose(
        detector.distance(split.heldback_views), detector2.distance(split2.heldback_views)
    )
    np.testing.assert_allclose(scorer.reference_, scorer2.reference_)


def test_insufficient_sound_trees_fails():
    train, _ = build_fold(load_bundle(FIXTURE), 0, 0)
    with pytest.raises(ValueError, match="four sound"):
        fit_sound_detector(replace(train, y=train.y * 0 + 1), "mahalanobis")
