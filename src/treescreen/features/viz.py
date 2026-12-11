"""QC visualisation utilities (P2-T09): mask overlays, mask files, descriptor plots.

Overlays are for human quality control only; they are not evidence that segmentation is
correct on real images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from treescreen.features.segmentation import SegmentationMasks

OVERLAY_COLOURS: dict[str, tuple[int, int, int]] = {
    "trunk": (255, 200, 0),  # amber
    "cue": (255, 0, 255),  # magenta
    "annulus": (0, 200, 255),  # cyan
    "sealed": (255, 60, 60),  # red
}


def overlay_masks(
    rgb: np.ndarray,
    masks: SegmentationMasks,
    annulus: np.ndarray | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend coloured masks onto an RGB uint8 image (returns a new uint8 array)."""
    out = rgb.astype(np.float32).copy()
    layers: list[tuple[str, np.ndarray]] = [("trunk", masks.trunk), ("cue", masks.cue)]
    if annulus is not None:
        layers.append(("annulus", annulus & ~masks.sealed_surface))
        layers.append(("sealed", annulus & masks.sealed_surface))
    for name, m in layers:
        if m is None or not m.any():
            continue
        colour = np.array(OVERLAY_COLOURS[name], dtype=np.float32)
        out[m] = (1 - alpha) * out[m] + alpha * colour
    return np.clip(out, 0, 255).astype(np.uint8)


def save_mask_pngs(
    out_dir: Path, view_id: str, masks: SegmentationMasks, annulus: np.ndarray | None = None
) -> list[Path]:
    """Write <view_id>_<kind>.png (0/255) for trunk, cue, sealed surface and annulus."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = {"trunk": masks.trunk, "cue": masks.cue, "sealed": masks.sealed_surface}
    if annulus is not None:
        items["annulus"] = annulus
    paths = []
    for kind, m in items.items():
        p = out_dir / f"{view_id}_{kind}.png"
        Image.fromarray((m.astype(np.uint8) * 255), mode="L").save(p)
        paths.append(p)
    return paths


def save_overlay_png(
    path: Path, rgb: np.ndarray, masks: SegmentationMasks, annulus: np.ndarray | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay_masks(rgb, masks, annulus)).save(path)
    return path


def plot_descriptor_histograms(
    views: pd.DataFrame, path: Path, provenance: str | None = None
) -> Path:
    """Histogram of each cue over usable views. Synthetic data is stamped on the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["cue_a", "cue_s", "cue_lambda", "cue_tau"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    usable = views[views["mask"].astype(bool)]
    for ax, col in zip(axes, cols, strict=True):
        vals = usable[col].dropna().to_numpy(dtype=float)
        if vals.size:
            ax.hist(vals, bins=min(20, max(3, vals.size)), color="#4a7a96")
        ax.set_title(f"{col} (n={vals.size})")
    if provenance == "synthetic":
        fig.suptitle("SYNTHETIC DATA — NOT A SCIENTIFIC RESULT", color="#b00020")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
