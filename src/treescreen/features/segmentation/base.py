"""Segmentation interface shared by all backends (P2-T01/T02, DR-41).

A backend returns three image-space binary masks for one RGB view:

* ``trunk``          — visible trunk silhouette (holes filled).
* ``cue``            — visible decay-cue candidate pixels inside the trunk
                       (cavity / wound / dark patch). This is a *visible* surface cue,
                       NOT a measurement of internal biological decay.
* ``sealed_surface`` — sealed ground surface (paving / concrete) anywhere in the image.

The root-zone annulus is *not* segmented: it is built geometrically from the trunk base
(see ``treescreen.features.ground_plane``). The final sealed-area mask used for ``s_v`` is
``sealed_surface & annulus``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class SegmentationMasks:
    """Binary masks (bool, H x W) for one view plus provenance notes."""

    trunk: np.ndarray
    cue: np.ndarray
    sealed_surface: np.ndarray
    backend: str
    notes: list[str] = field(default_factory=list)
    # False: the backend did not look for defects, so an empty cue means "unknown", not "none"
    cue_measured: bool = True

    def __post_init__(self) -> None:
        shapes = {self.trunk.shape, self.cue.shape, self.sealed_surface.shape}
        if len(shapes) != 1:
            raise ValueError(f"Mask shapes differ: {shapes}")
        if self.trunk.ndim != 2:
            raise ValueError(f"Masks must be 2-D (H, W), got {self.trunk.shape}")
        self.trunk = self.trunk.astype(bool, copy=False)
        # A cue can only exist on the trunk; sealed surface can never be trunk.
        self.cue = self.cue.astype(bool, copy=False) & self.trunk
        self.sealed_surface = self.sealed_surface.astype(bool, copy=False) & ~self.trunk

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.trunk.shape)  # type: ignore[return-value]

    @property
    def trunk_area_px(self) -> int:
        return int(self.trunk.sum())


class Segmenter(Protocol):
    """Protocol implemented by every segmentation backend."""

    name: str

    def segment(self, rgb: np.ndarray, *, tree_id: str, view_id: str) -> SegmentationMasks:
        """Segment an RGB uint8 (H, W, 3) image. Must not raise for ordinary images;
        an empty ``trunk`` mask signals segmentation failure."""
        ...


def empty_masks(shape: tuple[int, int], backend: str, note: str) -> SegmentationMasks:
    """All-False masks used to signal a failed / unavailable segmentation."""
    z = np.zeros(shape, dtype=bool)
    return SegmentationMasks(
        trunk=z, cue=z.copy(), sealed_surface=z.copy(), backend=backend, notes=[note]
    )
