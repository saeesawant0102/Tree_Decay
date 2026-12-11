"""Deterministic HSV colour-threshold segmentation backend (placeholder, DR-41).

PURPOSE: a dependency-free, deterministic backend that lets the whole Phase 2 pipeline run
and be tested on synthetic scenes. Its thresholds match the synthetic-scene palette in
``treescreen.features.synthetic_scenes``. It has NOT been validated on real street images
and must not be reported as a real segmentation method. A learned model (SAM /
Mask2Former, DR-41) is expected to replace it for real data.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from treescreen.features.config import ColorThresholdConfig
from treescreen.features.segmentation.base import SegmentationMasks, empty_masks

BACKEND_NAME = "color_threshold"


class ColorThresholdSegmenter:
    """Brown-bark / dark-cue / grey-surface HSV thresholding with morphology."""

    name = BACKEND_NAME

    def __init__(self, cfg: ColorThresholdConfig, min_trunk_area_px: int = 40) -> None:
        self.cfg = cfg
        self.min_trunk_area_px = int(min_trunk_area_px)

    def segment(self, rgb: np.ndarray, *, tree_id: str, view_id: str) -> SegmentationMasks:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 (H, W, 3) RGB, got {rgb.dtype} {rgb.shape}")
        h, w = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        brown = cv2.inRange(
            hsv,
            np.array(self.cfg.trunk_hsv_low, np.uint8),
            np.array(self.cfg.trunk_hsv_high, np.uint8),
        ).astype(bool)
        dark = val <= self.cfg.cue_v_max
        candidate = brown | dark

        k = max(1, int(self.cfg.morph_kernel_px))
        kernel = np.ones((k, k), np.uint8)
        candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(
            bool
        )

        labels, n = ndimage.label(candidate)
        if n == 0:
            return empty_masks((h, w), self.name, "no_trunk_candidate")
        # Choose the component holding the most brown (bark) pixels; dark-only blobs are not trunks.
        brown_counts = ndimage.sum(brown, labels, index=np.arange(1, n + 1))
        best = int(np.argmax(brown_counts)) + 1
        if brown_counts[best - 1] <= 0:
            return empty_masks((h, w), self.name, "no_bark_pixels")
        trunk = ndimage.binary_fill_holes(labels == best)
        if int(trunk.sum()) < self.min_trunk_area_px:
            return empty_masks((h, w), self.name, "trunk_below_min_area")

        cue = dark & trunk
        sealed = (
            (sat <= self.cfg.sealed_s_max)
            & (val >= self.cfg.sealed_v_low)
            & (val <= self.cfg.sealed_v_high)
            & ~trunk
        )
        del hue  # hue only enters via cv2.inRange
        return SegmentationMasks(trunk=trunk, cue=cue, sealed_surface=sealed, backend=self.name)
