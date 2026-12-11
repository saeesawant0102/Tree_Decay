"""Pilot repeatability (tau test-retest, IoU/Dice) and QC visualisation utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.data.loaders import TreeDataset
from treescreen.features.assemble import extract_features
from treescreen.features.config import load_feature_config
from treescreen.features.repeatability import (
    dice,
    iou,
    segmentation_overlap,
    tau_repeatability_decision,
    tau_test_retest,
)
from treescreen.features.segmentation import SegmentationMasks
from treescreen.features.viz import overlay_masks, plot_descriptor_histograms, save_mask_pngs

pytestmark = pytest.mark.synthetic


def test_pooled_sd_matches_hand_computation() -> None:
    df = pd.DataFrame(
        {
            "tree_id": ["A", "A", "A", "B", "B", "C"],
            "view_slot": [0, 0, 0, 1, 1, 2],
            "cue_tau": [10.0, 12.0, 14.0, 5.0, 9.0, 99.0],
            "thermal_valid": [True] * 6,
            "tau_is_calibrated": [False] * 6,
        }
    )
    rep = tau_test_retest(df)
    expected = math.sqrt(
        ((10 - 12) ** 2 + 0 + (14 - 12) ** 2 + (5 - 7) ** 2 + (9 - 7) ** 2) / (2 + 1)
    )
    assert rep.pooled_sd == pytest.approx(expected)
    assert rep.n_groups == 2 and rep.n_measurements == 5
    assert rep.units == "relative raw thermal units"


def test_pooled_sd_on_scene_pilot_repeats_matches_truth(scene_root: Path) -> None:
    cfg = load_feature_config("configs/features.yaml")
    r = extract_features(TreeDataset.from_root(scene_root), cfg, all_sessions=True)
    truth = pd.read_csv(scene_root / "synthetic_truth" / "views_truth.csv")
    truth = truth[truth["thermal_present"]].rename(columns={"tau_true": "cue_tau"})
    truth["thermal_valid"], truth["tau_is_calibrated"] = True, False
    measured = tau_test_retest(r.views)
    ideal = tau_test_retest(
        truth[["tree_id", "view_slot", "cue_tau", "thermal_valid", "tau_is_calibrated"]]
    )
    assert measured.n_groups == ideal.n_groups > 0
    assert measured.pooled_sd == pytest.approx(ideal.pooled_sd, abs=5.0)


def test_decision_helper_never_decides_without_preregistered_tolerance() -> None:
    assert tau_repeatability_decision(20.0, None) == "undecided_tolerance_not_set"
    assert tau_repeatability_decision(float("nan"), 10.0) == "undecided_no_data"
    assert tau_repeatability_decision(20.0, 25.0) == "include_tau"
    assert tau_repeatability_decision(30.0, 25.0) == "recommend_exclude_tau"


def test_iou_dice_and_overlap_table() -> None:
    a = np.zeros((4, 4), bool)
    a[:2] = True
    b = np.zeros((4, 4), bool)
    b[1:3] = True
    assert iou(a, b) == pytest.approx(4 / 12) and dice(a, b) == pytest.approx(8 / 16)
    assert math.isnan(iou(np.zeros((2, 2)), np.zeros((2, 2))))
    tbl = segmentation_overlap(
        {"v1": {"trunk": a, "cue": a}}, {"v1": {"trunk": b, "cue": np.zeros((3, 3))}, "v2": {}}
    )
    assert list(tbl["kind"]) == ["cue", "trunk"]
    assert tbl.loc[tbl["kind"] == "cue", "note"].iloc[0] == "shape_mismatch"


def test_overlay_and_mask_files(tmp_path: Path, scene_extraction) -> None:
    vid = "SCN_0001_sess01_s0"
    m: SegmentationMasks = scene_extraction.view_masks[vid]
    ann = scene_extraction.view_annuli[vid]
    rgb = np.full(m.shape + (3,), 128, np.uint8)
    over = overlay_masks(rgb, m, ann)
    assert over.shape == rgb.shape and over.dtype == np.uint8
    assert not np.array_equal(over[m.trunk], rgb[m.trunk])
    paths = save_mask_pngs(tmp_path / "masks", vid, m, ann)
    assert {p.name for p in paths} == {
        f"{vid}_{k}.png" for k in ("trunk", "cue", "sealed", "annulus")
    }
    hist = plot_descriptor_histograms(scene_extraction.views, tmp_path / "h.png", "synthetic")
    assert hist.exists() and hist.stat().st_size > 1000
