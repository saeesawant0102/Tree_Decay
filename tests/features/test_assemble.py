"""Feature assembler on synthetic scenes with known truth (P2-T08; SYNTHETIC only)."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.common.constants import V_MAX
from treescreen.data.loaders import TreeDataset
from treescreen.features.assemble import extract_features
from treescreen.features.config import load_feature_config
from treescreen.features.store import coerce_tree_table, coerce_view_table

pytestmark = pytest.mark.synthetic
CFG = load_feature_config("configs/features.yaml")


@pytest.fixture(scope="module")
def merged(scene_root: Path, scene_extraction) -> pd.DataFrame:
    truth = pd.read_csv(scene_root / "synthetic_truth" / "views_truth.csv")
    return scene_extraction.views.merge(truth, on="view_id", how="left", suffixes=("", "_truth"))


def test_all_slots_present_and_masks_follow_view_availability(scene_extraction) -> None:
    v = scene_extraction.views
    assert len(v) == 8 * V_MAX
    assert (
        v.groupby("tree_id")["view_slot"].apply(sorted).apply(list) == [list(range(V_MAX))] * 8
    ).all()
    unavailable = v[v["mask_reason"].str.startswith("view_unavailable")]
    assert (
        len(unavailable) == 3 + 4
    )  # slot 3 for i % 3 == 0 (3 trees) + 4 blocked views of SCN_0002
    assert not unavailable["mask"].any()
    assert v.loc[v["mask"], "mask_reason"].eq("ok").all()


def test_cues_match_ground_truth(merged: pd.DataFrame) -> None:
    ok = merged[merged["mask"]]
    assert np.allclose(ok["cue_a"], ok["a_true"], atol=1e-6)
    assert (ok["kappa_deg"] - ok["kappa_eq_a_deg"]).abs().max() < 0.2
    th = ok[ok["thermal_valid"]]
    assert (
        (th["cue_tau"] - th["tau_true"]).abs() / th["tau_true"].abs().clip(lower=50)
    ).max() < 0.05
    gp = ok[ok["s_method"] == "ground_plane"]
    err = gp["cue_s"] - gp["s_true"]
    assert err.abs().mean() < 0.03 and err.abs().max() < 0.06


def test_lean_vectors_match_truth_and_opposite_views_are_rejected(
    scene_root: Path, scene_extraction
) -> None:
    truth = pd.read_csv(scene_root / "synthetic_truth" / "trees_truth.csv")
    t = scene_extraction.trees.merge(truth, on="tree_id")
    good = t[t["lean_expected_valid"]]
    assert good["lean_valid"].all()
    assert (good["lean_tx"] - good["t_x"]).abs().max() < 0.005
    assert (good["lean_ty"] - good["t_y"]).abs().max() < 0.005
    bad = t[~t["lean_expected_valid"]].iloc[0]
    assert not bad["lean_valid"] and bad["lean_reason"].startswith("ill_conditioned")
    v = scene_extraction.views
    sub = v[v["tree_id"] == bad["tree_id"]]
    assert sub["cue_lambda"].isna().all() and (sub["q_lambda"] == 0).all()
    assert sub["mask"].sum() == 2  # a and s still available for the two usable views


def test_special_cases_fallback_missing_thermal_and_blur(scene_extraction) -> None:
    v = scene_extraction.views.set_index("view_id")
    no_dist = v[v["tree_id"] == "SCN_0003"]
    assert (no_dist.loc[no_dist["mask"], "s_method"] == "image_ellipse").all()
    assert (no_dist.loc[no_dist["mask"], "q_s"] <= 0.5 + 1e-9).all()
    no_th = v.loc["SCN_0005_sess01_s5"]
    assert bool(no_th["mask"]) and not bool(no_th["thermal_valid"])
    assert math.isnan(no_th["cue_tau"]) and no_th["q_tau"] == 0
    blur, sharp = v.loc["SCN_0006_sess01_s1"], v.loc["SCN_0006_sess01_s0"]
    assert blur["q_a"] == pytest.approx(0.5 * sharp["q_a"])
    assert blur["q_lambda"] == pytest.approx(0.5 * sharp["q_lambda"])


def test_tau_never_claimed_calibrated_and_manifest_is_honest(scene_extraction) -> None:
    v, m = scene_extraction.views, scene_extraction.manifest
    assert not v["tau_is_calibrated"].any()
    assert m["tau_calibration_status"] == "uncalibrated_relative_units"
    assert m["segmentation_identifies_biological_decay"] is False
    assert m["segmentation_validated_on_real_images"] is False
    assert m["data_provenance"] == "synthetic" and "NOT A SCIENTIFIC RESULT" in m["notice"]
    assert m["n_lean_valid"] == 7 and m["v_max"] == V_MAX


def test_extraction_is_deterministic(scene_root: Path, scene_extraction) -> None:
    again = extract_features(TreeDataset.from_root(scene_root), CFG)
    pd.testing.assert_frame_equal(
        coerce_view_table(again.views), coerce_view_table(scene_extraction.views)
    )
    pd.testing.assert_frame_equal(
        coerce_tree_table(again.trees), coerce_tree_table(scene_extraction.trees)
    )


def test_all_sessions_mode_includes_pilot_repeat(scene_root: Path) -> None:
    r = extract_features(TreeDataset.from_root(scene_root), CFG, all_sessions=True)
    assert set(r.views["session_id"]) == {"sess01", "sess02"}
    assert len(r.views) == (8 + 2) * V_MAX
    assert r.manifest["primary_sessions_only"] is False


def test_phase1_fixture_runs_without_errors(committed_fixture_root: Path, tmp_path: Path) -> None:
    root = Path(shutil.copytree(committed_fixture_root, tmp_path / "fx"))
    r = extract_features(TreeDataset.from_root(root), CFG)
    assert len(r.views) == 12 * V_MAX
    # Phase 1 fixture images are random stripes, so most views fail segmentation by design.
    assert (
        r.views.loc[~r.views["mask"], "mask_reason"]
        .str.match(r"(segmentation_failed|view_unavailable)")
        .all()
    )


def test_empty_and_mixed_provenance_datasets_raise(tmp_empty_root: Path, scene_root: Path) -> None:
    with pytest.raises(ValueError, match="no trees"):
        extract_features(TreeDataset.from_root(tmp_empty_root), CFG)
    ds = TreeDataset.from_root(scene_root)
    ds.trees = ds.trees.copy()
    ds.trees["data_provenance"] = ds.trees["data_provenance"].astype(object)
    ds.trees.loc[0, "data_provenance"] = "real"
    with pytest.raises(ValueError, match="exactly one data_provenance"):
        extract_features(ds, CFG)
