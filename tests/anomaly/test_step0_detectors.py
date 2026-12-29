"""Ensure detector and calibration data only use sound training trees."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from treescreen.anomaly.step0_detectors import fit_sound_detector, score_detector_views
from treescreen.gating.gate import create_dynamic_gate
from treescreen.gating.gated_features import build_gated_inputs_for_model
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


def test_detector_scores_only_requested_complete_views_and_rejects_duplicates():
    train, test = build_fold(load_bundle(FIXTURE), 0, 0)
    detector, scorer, _ = fit_sound_detector(train, "mahalanobis")
    requested = (test.tree_ids[0],)
    rows = test.feature_views.copy()
    with pytest.raises(ValueError, match="cue order"):
        score_detector_views(
            rows,
            tree_ids=requested,
            cue_order=tuple(reversed(test.cue_order)),
            detector=detector,
            scorer=scorer,
        )
    first = rows.index[rows.tree_id.eq(requested[0])][0]
    rows.loc[first, f"cue_{test.cue_order[0]}"] = np.nan
    scored = score_detector_views(
        rows, tree_ids=requested, cue_order=test.cue_order, detector=detector, scorer=scorer
    )
    assert set(scored.tree_id) == set(requested)
    assert not scored.loc[0, "effective_mask"] and np.isnan(scored.loc[0, "rho"])
    assert scored.loc[scored.effective_mask, "rho"].between(0, 1).all()
    selected = rows.loc[rows.tree_id.eq(requested[0])]
    cues = torch.tensor(
        selected[[f"cue_{c}" for c in test.cue_order]].to_numpy(), dtype=torch.float32
    ).unsqueeze(0)
    mask = torch.tensor(scored.effective_mask.to_numpy(), dtype=torch.bool).unsqueeze(0)
    rho = torch.tensor(scored.rho.to_numpy(), dtype=torch.float32).unsqueeze(0)
    q = torch.ones_like(cues)
    z, _ = build_gated_inputs_for_model(
        "M1", cues, q, mask, gate=create_dynamic_gate(), scores={"mahalanobis": rho}
    )
    assert torch.isfinite(z).all() and (z[~mask] == 0).all()
    duplicate = pd.concat([rows, rows.loc[[first]]], ignore_index=True)
    with pytest.raises(ValueError, match="view IDs"):
        score_detector_views(
            duplicate,
            tree_ids=requested,
            cue_order=test.cue_order,
            detector=detector,
            scorer=scorer,
        )
