"""Manual reference-mask backend (DR-45 proposal).

Reads hand-drawn binary masks from the data root:

    <data_root>/<manual_masks_dir>/<tree_id>/<view_id>_trunk.png    (required)
    <data_root>/<manual_masks_dir>/<tree_id>/<view_id>_cue.png      (optional; empty if absent)
    <data_root>/<manual_masks_dir>/<tree_id>/<view_id>_sealed.png   (optional; empty if absent)

Any non-zero pixel is foreground. Masks must have the same H x W as the EXIF-corrected
RGB frame returned by ``TreeDataset.load_rgb``. Used for (a) segmentation-overlap checks
(P2-T10) and (b) extracting features from manually annotated views.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from treescreen.features.segmentation.base import SegmentationMasks, empty_masks

BACKEND_NAME = "manual"
MASK_KINDS: tuple[str, ...] = ("trunk", "cue", "sealed")


def manual_mask_path(
    data_root: Path, masks_dir: str, tree_id: str, view_id: str, kind: str
) -> Path:
    if kind not in MASK_KINDS:
        raise ValueError(f"Unknown manual mask kind {kind!r}; expected one of {MASK_KINDS}")
    root = Path(data_root).resolve()
    path = (root / masks_dir / tree_id / f"{view_id}_{kind}.png").resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manual mask path escapes data root: {path}") from exc
    return path


def read_binary_mask(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"))
    return arr > 0


class ManualMaskSegmenter:
    name = BACKEND_NAME

    def __init__(self, data_root: Path, masks_dir: str = "annotations/masks") -> None:
        self.data_root = Path(data_root).resolve()
        self.masks_dir = masks_dir

    def segment(self, rgb: np.ndarray, *, tree_id: str, view_id: str) -> SegmentationMasks:
        shape = tuple(rgb.shape[:2])
        trunk_path = manual_mask_path(self.data_root, self.masks_dir, tree_id, view_id, "trunk")
        if not trunk_path.exists():
            return empty_masks(shape, self.name, "manual_trunk_mask_missing")
        masks: dict[str, np.ndarray] = {}
        notes: list[str] = []
        cue_file = manual_mask_path(self.data_root, self.masks_dir, tree_id, view_id, "cue")
        for kind in MASK_KINDS:
            p = manual_mask_path(self.data_root, self.masks_dir, tree_id, view_id, kind)
            if p.exists():
                m = read_binary_mask(p)
                if m.shape != shape:
                    return empty_masks(shape, self.name, f"manual_{kind}_mask_shape_mismatch")
                masks[kind] = m
            else:
                masks[kind] = np.zeros(shape, dtype=bool)
                notes.append(f"manual_{kind}_mask_absent_treated_empty")
        return SegmentationMasks(
            trunk=masks["trunk"],
            cue=masks["cue"],
            sealed_surface=masks["sealed"],
            backend=self.name,
            notes=notes,
            cue_measured=cue_file.exists(),
        )
