"""Segmentation backends: colour-threshold (placeholder) and manual reference masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from treescreen.features.config import ColorThresholdConfig, FeatureConfig
from treescreen.features.repeatability import iou
from treescreen.features.segmentation import (
    ColorThresholdSegmenter,
    ManualMaskSegmenter,
    SegmentationMasks,
    build_segmenter,
)
from treescreen.features.segmentation.manual import manual_mask_path
from treescreen.features.synthetic_scenes import SKY, Camera, TreeSpec, render_view

pytestmark = pytest.mark.synthetic


@pytest.fixture(scope="module")
def rendered() -> dict[str, np.ndarray]:
    spec = TreeSpec(radius_m=0.25, t_east=0.05, t_north=-0.03, r_pit_m=0.6, cue_width_frac=0.5)
    return render_view(spec, 60.0, 6.0, Camera(), np.random.default_rng(0))


def test_color_segmenter_recovers_rendered_masks(rendered: dict[str, np.ndarray]) -> None:
    seg = ColorThresholdSegmenter(ColorThresholdConfig(), min_trunk_area_px=40)
    m = seg.segment(rendered["rgb"], tree_id="T", view_id="V")
    assert m.trunk.dtype == bool and m.trunk.shape == rendered["trunk"].shape
    assert iou(m.trunk, rendered["trunk"]) > 0.99
    assert iou(m.cue, rendered["cue"]) > 0.95
    assert iou(m.sealed_surface, rendered["sealed"]) > 0.99
    assert not (m.cue & ~m.trunk).any(), "cue must lie inside the trunk"
    assert not (m.sealed_surface & m.trunk).any(), "sealed surface can never be trunk"


def test_color_segmenter_signals_failure_on_image_without_trunk() -> None:
    sky = np.zeros((60, 40, 3), np.uint8)
    sky[:] = SKY
    m = ColorThresholdSegmenter(ColorThresholdConfig()).segment(sky, tree_id="T", view_id="V")
    assert not m.trunk.any()
    assert m.notes and m.notes[0] in {"no_trunk_candidate", "no_bark_pixels"}


def test_color_segmenter_min_area_and_input_checks(rendered: dict[str, np.ndarray]) -> None:
    big = ColorThresholdSegmenter(ColorThresholdConfig(), min_trunk_area_px=10**7)
    assert not big.segment(rendered["rgb"], tree_id="T", view_id="V").trunk.any()
    with pytest.raises(ValueError):
        big.segment(rendered["rgb"].astype(np.float32), tree_id="T", view_id="V")


def test_segmentation_masks_enforce_invariants() -> None:
    trunk = np.zeros((5, 5), bool)
    trunk[1:4, 2] = True
    everything = np.ones((5, 5), bool)
    m = SegmentationMasks(trunk=trunk, cue=everything, sealed_surface=everything, backend="x")
    assert (m.cue == trunk).all()
    assert (m.sealed_surface == ~trunk).all()
    with pytest.raises(ValueError):
        SegmentationMasks(
            trunk=trunk, cue=np.zeros((4, 4), bool), sealed_surface=trunk, backend="x"
        )


def _write_mask(path: Path, m: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m.astype(np.uint8) * 255, mode="L").save(path)


def test_manual_segmenter_reads_masks_and_handles_absence(tmp_path: Path, rendered) -> None:
    root = tmp_path
    seg = ManualMaskSegmenter(root, "annotations/masks")
    rgb = rendered["rgb"]
    # absent trunk mask -> failure note
    absent = seg.segment(rgb, tree_id="T1", view_id="T1_sess01_s0")
    assert not absent.trunk.any() and absent.notes == ["manual_trunk_mask_missing"]
    # trunk only: cue/sealed treated as empty with notes
    _write_mask(
        manual_mask_path(root, "annotations/masks", "T1", "T1_sess01_s0", "trunk"),
        rendered["trunk"],
    )
    m = seg.segment(rgb, tree_id="T1", view_id="T1_sess01_s0")
    assert (m.trunk == rendered["trunk"]).all() and not m.cue.any()
    assert "manual_cue_mask_absent_treated_empty" in m.notes
    # shape mismatch -> failure
    _write_mask(
        manual_mask_path(root, "annotations/masks", "T1", "T1_sess01_s0", "cue"),
        np.ones((3, 3), bool),
    )
    bad = seg.segment(rgb, tree_id="T1", view_id="T1_sess01_s0")
    assert not bad.trunk.any() and bad.notes == ["manual_cue_mask_shape_mismatch"]


def test_manual_mask_path_rejects_escape_and_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        manual_mask_path(tmp_path, "../outside", "T", "V", "trunk")
    with pytest.raises(ValueError):
        manual_mask_path(tmp_path, "annotations/masks", "T", "V", "annulus")


def test_build_segmenter_factory(tmp_path: Path) -> None:
    cfg = FeatureConfig()
    assert build_segmenter(cfg, tmp_path).name == "color_threshold"
    from dataclasses import replace

    manual = build_segmenter(
        replace(cfg, segmentation=replace(cfg.segmentation, backend="manual")), tmp_path
    )
    assert manual.name == "manual"
