"""V3 cue set park_rgb_v1 (a, beta, lambda, omega) against synthetic ground truth."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.data.loaders import TreeDataset
from treescreen.features.config import ParkConfig, load_feature_config
from treescreen.features.park import (
    WidthProfile,
    beta_cue,
    defect_fraction,
    extract_park_features,
    omega_loo,
    tree_scale,
    write_park_feature_tables,
)
from treescreen.features.segmentation import ManualMaskSegmenter, SegmentationMasks, build_segmenter
from treescreen.features.synthetic_scenes import Camera, TreeSpec, dbh_m, render_view, true_beta
from treescreen.interfaces import formats as F

pytestmark = pytest.mark.synthetic
PK = ParkConfig()
AZ = np.arange(0, 360, 60.0)


def _profiles(spec: TreeSpec, az=AZ, cam=None) -> list[WidthProfile]:
    cam = cam or Camera()
    return [
        WidthProfile.from_mask(
            render_view(spec, float(a), 6.0, cam, np.random.default_rng(0), noise=0)["trunk"]
        )
        for a in az
    ]


def test_omega_zero_for_ellipse_and_flags_irregular_view() -> None:
    a, b, phi = 0.30, 0.22, math.radians(25)
    w = 2 * np.sqrt(
        a**2 * np.cos(np.radians(AZ) - phi) ** 2 + b**2 * np.sin(np.radians(AZ) - phi) ** 2
    )
    assert np.nanmax(omega_loo(w, AZ)) < 1e-9
    bumped = w.copy()
    bumped[2] *= 1.25
    om = omega_loo(bumped, AZ)
    assert om[2] > 0.15 and np.argmax(om) == 2
    assert np.isnan(omega_loo(w[:3], AZ[:3])).all()  # fewer than 4 views
    # views 0/180 and 60/240 give only two distinct 2*theta values -> rank 2 -> NaN
    assert np.isnan(omega_loo(w[[0, 3, 1, 4]], AZ[[0, 3, 1, 4]])).all()


def test_scale_matches_pinhole_and_needs_dbh() -> None:
    spec = TreeSpec(radius_m=0.25)
    s = tree_scale(_profiles(spec), dbh_m(spec), PK)
    assert s == pytest.approx(6.0 / Camera().focal_px, rel=0.05)
    assert math.isnan(tree_scale(_profiles(spec), None, PK))
    assert math.isnan(tree_scale([], 0.5, PK))


def test_beta_zero_without_flare_and_increasing_with_flare() -> None:
    measured = []
    for fl in (0.0, 0.2, 0.4, 0.6):
        spec = TreeSpec(radius_m=0.25, flare=fl)
        profs = _profiles(spec, az=AZ[::2])
        s = tree_scale(profs, dbh_m(spec), PK)
        measured.append(np.mean([beta_cue(p, s, PK) for p in profs]))
    assert measured[0] == pytest.approx(0.0, abs=1e-9)
    assert all(b2 > b1 for b1, b2 in zip(measured, measured[1:], strict=False))
    # documented bias: apparent flare exceeds the true value (camera looks down at the foot)
    spec = TreeSpec(radius_m=0.25, flare=0.4)
    assert 0 < true_beta(spec) < measured[2] < true_beta(spec) + 0.12


def test_ellipse_trunk_gives_small_omega_and_stable_beta() -> None:
    spec = TreeSpec(radius_m=0.25, ellipse_ratio=1.3, ellipse_angle_deg=20)
    profs = _profiles(spec, cam=Camera(width=480, height=800, focal_px=440))
    s = tree_scale(profs, dbh_m(spec), PK)
    w10 = np.array([p.width_at_row(p.row_at_height(PK.omega_height_m, s)) for p in profs])
    assert w10.max() / w10.min() > 1.15  # the views really see different widths
    assert np.nanmax(omega_loo(w10, AZ)) < 0.05


def test_defect_fraction_band_and_unmeasured() -> None:
    trunk = np.zeros((100, 20), bool)
    trunk[:, 5:15] = True
    cue = np.zeros_like(trunk)
    cue[90:100, 5:15] = True  # bottom 10 rows
    p = WidthProfile.from_mask(trunk)
    m = SegmentationMasks(trunk=trunk, cue=cue, sealed_surface=np.zeros_like(trunk), backend="x")
    # scale 0.05 m/px: the 0-2 m band covers 40 rows above the base
    assert defect_fraction(m, p, 0.05, PK) == pytest.approx(10 / 41, rel=0.05)
    m.cue_measured = False
    assert math.isnan(defect_fraction(m, p, 0.05, PK))


def _cfg():
    return replace(load_feature_config("configs/features.yaml"), cue_set="park_rgb_v1")


def test_extract_park_features_on_scenes(scene_root: Path, tmp_path: Path) -> None:
    ds = TreeDataset.from_root(scene_root)
    cfg = _cfg()
    fv, ft, man = extract_park_features(ds, build_segmenter(cfg, scene_root), cfg)
    assert F.validate_feature_views(fv, man) == [] and F.validate_feature_trees(ft) == []
    assert man["cue_set"] == "park_rgb_v1" and man["notice"].startswith("SYNTHETIC")
    truth = pd.read_csv(scene_root / "synthetic_truth" / "views_truth.csv")
    m = fv.merge(truth, on="view_id")
    ok = m[m["mask"] & m["cue_lambda"].notna()]
    assert (ok["cue_lambda"] - ok["kappa_eq_a_deg"]).abs().max() < 0.2
    used = fv[fv["mask"]]
    assert used["cue_beta"].abs().max() < 0.1  # circular, flare-free trunks
    assert used["cue_omega"].dropna().max() < 0.12
    assert (
        used["cue_a"].dropna() == 0
    ).all()  # synthetic defect patch sits at 2.5 m, above the band
    no_dbh_free = ft.set_index("tree_id")
    assert not no_dbh_free.loc["SCN_0002", "lean_valid"]  # opposite views only
    write_park_feature_tables(tmp_path / "f", fv, ft, man)
    assert (tmp_path / "f" / "feature_manifest.json").exists()


def test_mask_files_without_defects_give_nan_a(scene_root: Path) -> None:
    """Masks read from a folder without *_cue.png (e.g. SAM output): a is unknown, not 0."""
    ds = TreeDataset.from_root(scene_root)
    cfg = _cfg()
    manual = ManualMaskSegmenter(scene_root, "annotations/masks")  # has cue files
    fv, _, man = extract_park_features(ds, manual, cfg)
    assert man["a_measured"] and fv.loc[fv["mask"], "cue_a"].notna().all()

    class NoCue(ManualMaskSegmenter):
        def segment(self, rgb, *, tree_id, view_id):
            m = super().segment(rgb, tree_id=tree_id, view_id=view_id)
            m.cue_measured = False
            return m

    fv2, _, man2 = extract_park_features(ds, NoCue(scene_root, "annotations/masks"), cfg)
    assert not man2["a_measured"] and fv2["cue_a"].isna().all() and (fv2["q_a"] == 0).all()
    assert fv2.loc[fv2["mask"], "cue_beta"].notna().all()
