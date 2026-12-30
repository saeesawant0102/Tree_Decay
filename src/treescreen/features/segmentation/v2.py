"""Segmentation v2 (task V1): one function returns one trunk mask per photo.

``segment_trunk(rgb, predictor=..., classical=...)``:

* **SAM path** (promptable model, e.g. Segment Anything ``SamPredictor``): the Hrdina view
  picker chooses frames with the trunk near the image centre, so the prompts are
  (a) positive points on the central column of the lower 3/4 of the frame, or on the centre
  line of the classical mask when that mask looks like a trunk, (b) negative points near the
  left and right borders, and (c) a central box. SAM returns several candidate masks; each is
  scored ``predicted_iou x centre_cover x height_span`` and the best one is cleaned (connected
  component holding the positive points, holes filled).
* **Classical path**: the existing ``ColorThresholdSegmenter`` (Phase 2). It is tuned to the
  synthetic palette and is kept as a fallback and as a prompt source, not as a real-photo
  method.

The predictor is injected (anything with SamPredictor's ``set_image``/``predict``), so tests
use a stand-in and the weights are only needed where the code really runs (Colab or Tanish's
machine). ``load_sam_predictor`` builds the real one lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy import ndimage

from treescreen.features.segmentation.base import SegmentationMasks, empty_masks


class PromptablePredictor(Protocol):
    """The subset of ``segment_anything.SamPredictor`` used here."""

    def set_image(self, image: np.ndarray, image_format: str = "RGB") -> None: ...

    def predict(
        self,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, Any]: ...


class ClassicalSegmenter(Protocol):
    def segment(self, rgb: np.ndarray, *, tree_id: str, view_id: str) -> SegmentationMasks: ...


@dataclass(frozen=True)
class V2Config:
    centre_band: float = 0.30  # width of the central band (fraction of image width)
    positive_rows: tuple[float, ...] = (0.40, 0.55, 0.70, 0.85)  # fractions of height
    negative_cols: tuple[float, ...] = (0.06, 0.94)
    negative_row: float = 0.60
    box: tuple[float, float, float, float] = (0.25, 0.02, 0.75, 0.99)  # x0, y0, x1, y1 fractions
    min_height_span: float = 0.25  # selected mask must span at least this fraction of height
    min_area_frac: float = 0.005
    classical_prompt_min_rows: float = 0.25  # classical mask height span needed to seed prompts


@dataclass
class TrunkMask:
    mask: np.ndarray  # bool (H, W)
    method: str  # "sam" | "classical" | "none"
    score: float  # selection score in [0, 1] (0 when no trunk)
    prompt_source: str = ""  # "centre" | "classical" | ""
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.mask.any())


def _height_span(mask: np.ndarray) -> float:
    rows = np.nonzero(mask.any(axis=1))[0]
    return 0.0 if rows.size == 0 else float(rows.max() - rows.min() + 1) / mask.shape[0]


def build_prompts(
    shape: tuple[int, int], cfg: V2Config, classical_trunk: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(points (N,2) xy, labels (N,), box (4,), source) for one image."""
    h, w = shape
    source = "centre"
    pos: list[tuple[float, float]] = []
    if (
        classical_trunk is not None
        and classical_trunk.any()
        and _height_span(classical_trunk) >= cfg.classical_prompt_min_rows
    ):
        for fr in cfg.positive_rows:
            r = int(round(fr * (h - 1)))
            cols = np.nonzero(classical_trunk[r])[0]
            if cols.size:
                pos.append((float(cols.mean()), float(r)))
        if len(pos) >= 2:
            source = "classical"
        else:
            pos = []
    if not pos:
        pos = [(0.5 * (w - 1), fr * (h - 1)) for fr in cfg.positive_rows]
    neg = [(fc * (w - 1), cfg.negative_row * (h - 1)) for fc in cfg.negative_cols]
    pts = np.array(pos + neg, dtype=np.float32)
    labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
    x0, y0, x1, y1 = cfg.box
    if source == "classical":
        ys, xs = np.nonzero(classical_trunk)
        pad = 0.1 * (xs.max() - xs.min() + 1)
        box = np.array([max(0, xs.min() - pad), 0, min(w - 1, xs.max() + pad), h - 1], np.float32)
    else:
        box = np.array([x0 * (w - 1), y0 * (h - 1), x1 * (w - 1), y1 * (h - 1)], np.float32)
    return pts, labels, box, source


def candidate_score(
    mask: np.ndarray, predicted_iou: float, cfg: V2Config, pos_pts: np.ndarray
) -> float:
    """Selection score in [0, 1]; 0 for masks that cannot be the trunk."""
    h, w = mask.shape
    if mask.sum() < cfg.min_area_frac * h * w:
        return 0.0
    span = _height_span(mask)
    if span < cfg.min_height_span:
        return 0.0
    hits = [mask[int(round(y)), int(round(x))] for x, y in pos_pts]
    cover = float(np.mean(hits)) if hits else 0.0
    if cover < 0.5:
        return 0.0
    # Penalise masks that fill most of the frame width (background / ground).
    width_frac = float(mask.any(axis=0).sum()) / w
    width_pen = 1.0 if width_frac <= 0.6 else max(0.0, (1.0 - width_frac) / 0.4)
    return float(np.clip(predicted_iou, 0.0, 1.0) * cover * min(1.0, span / 0.6) * width_pen)


def clean_mask(mask: np.ndarray, pos_pts: np.ndarray) -> np.ndarray:
    """Keep connected components touching a positive point; fill holes."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask.astype(bool)
    keep = {labels[int(round(y)), int(round(x))] for x, y in pos_pts} - {0}
    if not keep:
        sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
        keep = {int(np.argmax(sizes)) + 1}
    return ndimage.binary_fill_holes(np.isin(labels, list(keep)))


def segment_trunk(
    rgb: np.ndarray,
    *,
    predictor: PromptablePredictor | None = None,
    classical: ClassicalSegmenter | None = None,
    cfg: V2Config | None = None,
    tree_id: str = "",
    view_id: str = "",
) -> TrunkMask:
    """Return one trunk mask for an RGB uint8 (H, W, 3) photo (see module docstring)."""
    cfg = cfg or V2Config()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 (H, W, 3) RGB, got {rgb.dtype} {rgb.shape}")
    h, w = rgb.shape[:2]
    classical_mask = None
    notes: list[str] = []
    if classical is not None:
        cm = classical.segment(rgb, tree_id=tree_id, view_id=view_id)
        classical_mask = cm.trunk if cm.trunk.any() else None
        notes += [f"classical:{n}" for n in cm.notes]
    if predictor is None:
        if classical_mask is None:
            return TrunkMask(np.zeros((h, w), bool), "none", 0.0, "", notes + ["no_trunk"])
        return TrunkMask(classical_mask, "classical", 1.0, "", notes)

    pts, labels, box, source = build_prompts((h, w), cfg, classical_mask)
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(
        point_coords=pts, point_labels=labels, box=box, multimask_output=True
    )
    masks = np.asarray(masks).astype(bool)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if masks.ndim == 2:
        masks = masks[None]
    pos = pts[labels == 1]
    ranked = [
        (candidate_score(m, s, cfg, pos), i)
        for i, (m, s) in enumerate(zip(masks, scores, strict=True))
    ]
    best_score, best = max(ranked) if ranked else (0.0, -1)
    if best_score <= 0:
        notes.append("sam_no_trunk_candidate")
        if classical_mask is not None:
            return TrunkMask(
                classical_mask, "classical", 0.5, source, notes + ["fallback_classical"]
            )
        return TrunkMask(np.zeros((h, w), bool), "none", 0.0, source, notes)
    mask = clean_mask(masks[best], pos)
    return TrunkMask(mask, "sam", float(best_score), source, notes)


class SamTrunkSegmenter:
    """``Segmenter`` backend wrapping ``segment_trunk`` (trunk only; cue and sealed empty)."""

    name = "sam"

    def __init__(
        self,
        predictor: PromptablePredictor,
        classical: ClassicalSegmenter | None = None,
        cfg: V2Config | None = None,
    ) -> None:
        self.predictor = predictor
        self.classical = classical
        self.cfg = cfg or V2Config()

    def segment(self, rgb: np.ndarray, *, tree_id: str, view_id: str) -> SegmentationMasks:
        res = segment_trunk(
            rgb,
            predictor=self.predictor,
            classical=self.classical,
            cfg=self.cfg,
            tree_id=tree_id,
            view_id=view_id,
        )
        if not res.ok:
            return empty_masks(rgb.shape[:2], self.name, res.notes[-1] if res.notes else "no_trunk")
        z = np.zeros_like(res.mask)
        return SegmentationMasks(
            trunk=res.mask,
            cue=z,
            sealed_surface=z.copy(),
            backend=self.name,
            notes=[f"method={res.method}", f"score={res.score:.3f}", *res.notes],
            cue_measured=False,
        )


def load_sam_predictor(checkpoint: Path | str, model_type: str = "vit_b", device: str = "cpu"):
    """Build a real ``SamPredictor`` (needs ``pip install segment-anything`` and torchvision).

    Weights are not in the repository: download the checkpoint matching ``model_type`` from
    the Segment Anything release page (Apache-2.0) to Drive / Colab and pass its path.
    """
    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {ckpt}")
    try:
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise ImportError(
            "segment-anything is not installed: pip install segment-anything"
        ) from exc
    sam = sam_model_registry[model_type](checkpoint=str(ckpt))  # pragma: no cover
    sam.to(device)  # pragma: no cover
    return SamPredictor(sam)  # pragma: no cover
