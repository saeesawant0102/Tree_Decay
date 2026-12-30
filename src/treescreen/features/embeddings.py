"""Image embeddings of trunk crops (task V5): frozen pretrained network, batched and cached.

Crop rule (recorded in the manifest): bounding box of the trunk mask, enlarged by ``margin``
on each side, made square around its centre, background pixels (outside the trunk mask)
painted with the ImageNet mean colour, resized to ``size`` x ``size``. Masking the background
removes rope-park platforms, fences and other site cues (CR-3 §6.2, shortcut control).

The backbone is injected (``Backbone``: callable on a normalised float32 batch N x 3 x S x S
returning N x D). ``TorchHubDinoV2`` loads DINOv2 from torch.hub on Colab/Tanish's machine;
tests use a stand-in, because the weights are not downloadable in every environment.
Embeddings are cached per view as ``<cache>/<backbone>/<view_id>_<crop hash>.npy``, so a rerun
(or a resumed Colab session) only computes new or changed crops.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from treescreen.interfaces import formats as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
FILL_RGB = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)  # (124, 116, 104)
DINOV2_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


class Backbone(Protocol):
    name: str
    dim: int

    def __call__(self, batch: np.ndarray) -> np.ndarray: ...


def crop_rule_text(margin: float, size: int) -> str:
    return (
        f"trunk-mask bbox + {margin:.0%} margin, square, background painted {FILL_RGB}, "
        f"resized to {size}x{size}, ImageNet normalisation"
    )


def trunk_crop(
    rgb: np.ndarray, trunk: np.ndarray, *, margin: float = 0.10, size: int = 224
) -> np.ndarray:
    """Masked square crop (uint8 size x size x 3) of the trunk; raises if the mask is empty."""
    if rgb.shape[:2] != trunk.shape:
        raise ValueError(f"photo {rgb.shape[:2]} and mask {trunk.shape} differ in size")
    ys, xs = np.nonzero(trunk)
    if xs.size == 0:
        raise ValueError("empty trunk mask")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = FILL_RGB
    masked = np.where(trunk[..., None], rgb, np.array(FILL_RGB, np.uint8))
    h, w = trunk.shape
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(w, left + side), min(h, top + side)
    canvas[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = masked[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def normalise(crops: list[np.ndarray]) -> np.ndarray:
    """uint8 HxWx3 crops -> float32 N x 3 x H x W, ImageNet-normalised."""
    x = np.stack(crops).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class TorchHubDinoV2:
    """Frozen DINOv2 from torch.hub (CLS embedding). Weights download on first use (Colab)."""

    def __init__(self, model: str = "dinov2_vits14", device: str = "cpu") -> None:
        if model not in DINOV2_DIMS:
            raise ValueError(f"unknown DINOv2 model {model!r}; choose from {sorted(DINOV2_DIMS)}")
        import torch  # local import: only needed where the real model runs

        self.name, self.dim, self.device = model, DINOV2_DIMS[model], device
        self._torch = torch
        self._model = (
            torch.hub.load("facebookresearch/dinov2", model).to(device).eval()
        )  # pragma: no cover

    def __call__(self, batch: np.ndarray) -> np.ndarray:  # pragma: no cover - needs weights
        with self._torch.no_grad():
            out = self._model(self._torch.from_numpy(batch).to(self.device))
        return out.float().cpu().numpy()


@dataclass
class ViewItem:
    tree_id: str
    view_id: str
    view_slot: int
    load: Callable[[], tuple[np.ndarray, np.ndarray]]  # -> (rgb uint8, trunk bool)


@dataclass
class ExtractStats:
    computed: int = 0
    cached: int = 0
    skipped: int = 0


class EmbeddingExtractor:
    def __init__(
        self,
        backbone: Backbone,
        *,
        cache_dir: Path | str | None = None,
        batch_size: int = 32,
        size: int = 224,
        margin: float = 0.10,
    ) -> None:
        self.backbone, self.batch_size, self.size, self.margin = backbone, batch_size, size, margin
        self.cache = Path(cache_dir) / backbone.name if cache_dir else None
        self.stats = ExtractStats()

    def _cache_path(self, view_id: str, crop: np.ndarray) -> Path | None:
        if self.cache is None:
            return None
        key = hashlib.sha256(crop.tobytes() + f"{self.margin}:{self.size}".encode()).hexdigest()[
            :16
        ]
        return self.cache / f"{view_id}_{key}.npy"

    def extract(self, items: Iterable[ViewItem], provenance: str) -> pd.DataFrame:
        """One row per view with a non-empty mask, in the Step 0 embeddings format."""
        self.stats = ExtractStats()
        rows: list[dict] = []
        pending: list[tuple[ViewItem, np.ndarray, Path | None]] = []

        def flush() -> None:
            if not pending:
                return
            emb = np.asarray(self.backbone(normalise([c for _, c, _ in pending])), dtype=np.float32)
            if emb.shape != (len(pending), self.backbone.dim) or not np.isfinite(emb).all():
                raise ValueError(
                    f"backbone returned {emb.shape}, expected ({len(pending)}, {self.backbone.dim})"
                )
            for (it, _, cp), e in zip(pending, emb, strict=True):
                if cp is not None:
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cp, e)
                rows.append(self._row(it, e, provenance))
            self.stats.computed += len(pending)
            pending.clear()

        for it in items:
            rgb, trunk = it.load()
            if not np.asarray(trunk).any():
                self.stats.skipped += 1
                continue
            crop = trunk_crop(rgb, np.asarray(trunk, bool), margin=self.margin, size=self.size)
            cp = self._cache_path(it.view_id, crop)
            if cp is not None and cp.exists():
                rows.append(self._row(it, np.load(cp), provenance))
                self.stats.cached += 1
                continue
            pending.append((it, crop, cp))
            if len(pending) >= self.batch_size:
                flush()
        flush()
        cols = [
            "tree_id",
            "view_id",
            "view_slot",
            *F.embedding_columns(self.backbone.dim),
            "data_provenance",
        ]
        df = (
            pd.DataFrame(rows, columns=cols)
            .sort_values(["tree_id", "view_slot"])
            .reset_index(drop=True)
        )
        df["view_slot"] = df["view_slot"].astype("int8")
        return df

    def _row(self, it: ViewItem, e: np.ndarray, provenance: str) -> dict:
        cols = F.embedding_columns(self.backbone.dim)
        return {
            "tree_id": it.tree_id,
            "view_id": it.view_id,
            "view_slot": int(it.view_slot),
            **{c: np.float32(v) for c, v in zip(cols, e, strict=True)},
            "data_provenance": provenance,
        }

    def manifest(self, provenance: str, weights: str) -> dict:
        return {
            "interfaces_version": F.INTERFACES_VERSION,
            "model_name": self.backbone.name,
            "weights": weights,
            "dim": self.backbone.dim,
            "crop_rule": crop_rule_text(self.margin, self.size),
            "data_provenance": provenance,
        }


def write_embeddings(out_dir: Path | str, df: pd.DataFrame, manifest: dict) -> None:
    errs = F.validate_embeddings(df, manifest)
    if errs:
        raise ValueError("embeddings invalid:\n  " + "\n  ".join(errs[:10]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "embeddings.parquet", index=False)
    F.write_json(manifest, out / "embedding_manifest.json")
