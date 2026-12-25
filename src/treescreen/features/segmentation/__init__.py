"""Segmentation backends and factory (DR-41: model selection still OPEN)."""

from __future__ import annotations

from pathlib import Path

from treescreen.features.config import FeatureConfig, validate_feature_config
from treescreen.features.segmentation.base import SegmentationMasks, Segmenter, empty_masks
from treescreen.features.segmentation.color import ColorThresholdSegmenter
from treescreen.features.segmentation.manual import ManualMaskSegmenter

__all__ = [
    "ColorThresholdSegmenter",
    "ManualMaskSegmenter",
    "SegmentationMasks",
    "Segmenter",
    "build_segmenter",
    "empty_masks",
]


def build_segmenter(cfg: FeatureConfig, data_root: Path) -> Segmenter:
    """Return the configured backend. 'sam'/'mask2former' raise (PLANNED, DR-41)."""
    validate_feature_config(cfg)
    seg = cfg.segmentation
    if seg.backend == "color_threshold":
        return ColorThresholdSegmenter(seg.color_threshold, seg.min_trunk_area_px)
    return ManualMaskSegmenter(data_root, seg.manual_masks_dir)
