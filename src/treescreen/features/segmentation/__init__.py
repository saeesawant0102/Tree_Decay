"""Segmentation backends and factory (DR-41: model selection still OPEN)."""

from __future__ import annotations

from pathlib import Path

from treescreen.common.config import ConfigError
from treescreen.features.config import FeatureConfig, validate_feature_config
from treescreen.features.segmentation.base import SegmentationMasks, Segmenter, empty_masks
from treescreen.features.segmentation.color import ColorThresholdSegmenter
from treescreen.features.segmentation.manual import ManualMaskSegmenter
from treescreen.features.segmentation.v2 import (
    SamTrunkSegmenter,
    TrunkMask,
    load_sam_predictor,
    segment_trunk,
)

__all__ = [
    "ColorThresholdSegmenter",
    "ManualMaskSegmenter",
    "SegmentationMasks",
    "SamTrunkSegmenter",
    "Segmenter",
    "TrunkMask",
    "build_segmenter",
    "empty_masks",
    "load_sam_predictor",
    "segment_trunk",
]


def build_segmenter(cfg: FeatureConfig, data_root: Path) -> Segmenter:
    """Return the configured backend ('mask2former' raises: PLANNED, DR-41).

    'sam' loads the real SamPredictor (weights from ``segmentation.sam.checkpoint``).
    """
    validate_feature_config(cfg)
    seg = cfg.segmentation
    classical = ColorThresholdSegmenter(seg.color_threshold, seg.min_trunk_area_px)
    if seg.backend == "color_threshold":
        return classical
    if seg.backend == "sam":
        if not seg.sam.checkpoint:
            raise ConfigError(
                "Segmentation backend 'sam' needs segmentation.sam.checkpoint (path to the SAM "
                "weights, kept outside Git; see docs/segmentation_model_card.md)."
            )
        predictor = load_sam_predictor(seg.sam.checkpoint, seg.sam.model_type, seg.sam.device)
        return SamTrunkSegmenter(predictor, classical if seg.sam.classical_prompts else None)
    return ManualMaskSegmenter(data_root, seg.manual_masks_dir)
