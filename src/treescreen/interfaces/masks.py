"""Trunk-mask files and LabelMe outline conversion (Step 0.1 masks, Step 0.3 outline rules).

Mask file: single-channel 8-bit PNG, 0 = background, 255 = trunk, same height x width as
the EXIF-corrected photo that ``TreeDataset.load_rgb`` returns. Any non-zero pixel reads
as trunk.

Layout (relative to a bundle / data root):

* manual outlines (from LabelMe): ``annotations/masks/<tree_id>/<view_id>_trunk.png``
  (plus optional ``<view_id>_cue.png`` for visible defects) — the layout Phase 2's
  ``ManualMaskSegmenter`` already reads;
* automatic masks:               ``interim/masks/<backend>/<tree_id>/<view_id>_trunk.png``.

Both are listed in ``masks.csv`` (see ``formats.MASKS``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TRUNK_LABEL = "trunk"
OCCLUDER_LABEL = "occluder"
DEFECT_LABEL = "defect"
KNOWN_LABELS = (TRUNK_LABEL, OCCLUDER_LABEL, DEFECT_LABEL)


def manual_mask_relpath(tree_id: str, view_id: str, kind: str = "trunk") -> str:
    if kind not in ("trunk", "cue"):
        raise ValueError("kind must be 'trunk' or 'cue'")
    return f"annotations/masks/{tree_id}/{view_id}_{kind}.png"


def auto_mask_relpath(backend: str, tree_id: str, view_id: str) -> str:
    return f"interim/masks/{backend}/{tree_id}/{view_id}_trunk.png"


def read_mask(path: Path | str) -> np.ndarray:
    """Read a mask PNG as bool (H, W)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > 0


def write_mask(path: Path | str, mask: np.ndarray) -> Path:
    """Write a bool/0-1 mask as an 8-bit 0/255 PNG."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((m.astype(bool).astype(np.uint8) * 255), mode="L").save(p)
    return p


@dataclass
class OutlineMasks:
    trunk: np.ndarray  # bool (H, W)
    defect: np.ndarray  # bool (H, W), subset of trunk
    image_path: str | None
    warnings: list[str]


def _polygon_mask(shape: tuple[int, int], points: list[list[float]]) -> np.ndarray:
    h, w = shape
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([(float(x), float(y)) for x, y in points], fill=255, outline=255)
    return np.asarray(img) > 0


def labelme_to_masks(data: dict | Path | str) -> OutlineMasks:
    """Convert one LabelMe JSON (polygons) into trunk and defect masks.

    trunk = union("trunk" polygons) minus union("occluder" polygons);
    defect = union("defect" polygons) & trunk.
    Unknown labels and non-polygon shapes are ignored with a warning; a file without any
    "trunk" polygon raises ValueError.
    """
    if not isinstance(data, dict):
        data = json.loads(Path(data).read_text(encoding="utf-8"))
    try:
        h, w = int(data["imageHeight"]), int(data["imageWidth"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("LabelMe JSON needs imageHeight and imageWidth") from exc
    layers = {k: np.zeros((h, w), bool) for k in KNOWN_LABELS}
    warnings: list[str] = []
    for i, shape in enumerate(data.get("shapes", [])):
        label = str(shape.get("label", "")).strip().lower()
        kind = shape.get("shape_type", "polygon")
        if label not in KNOWN_LABELS:
            warnings.append(f"shape {i}: unknown label {label!r} ignored")
            continue
        if kind != "polygon" or len(shape.get("points", [])) < 3:
            warnings.append(
                f"shape {i}: {kind!r} with {len(shape.get('points', []))} points ignored"
            )
            continue
        layers[label] |= _polygon_mask((h, w), shape["points"])
    if not layers[TRUNK_LABEL].any():
        raise ValueError("no 'trunk' polygon in the outline file")
    trunk = layers[TRUNK_LABEL] & ~layers[OCCLUDER_LABEL]
    return OutlineMasks(
        trunk=trunk,
        defect=layers[DEFECT_LABEL] & trunk,
        image_path=data.get("imagePath"),
        warnings=warnings,
    )
