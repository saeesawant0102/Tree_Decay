"""Image preprocessing utilities: EXIF orientation, RGB normalisation, raw thermal read.

Scope boundary (Phase 1): NO segmentation, NO resizing assumptions, NO radiometric
temperature calibration, and NO cue computation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def load_and_normalize_rgb(path: Path | str) -> np.ndarray:
    """Load an RGB image, apply EXIF orientation, normalise to RGB uint8 (H, W, 3)."""
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"RGB image file not found: {img_path}")
    try:
        with Image.open(img_path) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable or corrupt RGB image '{img_path}': {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array from '{img_path}', got shape {arr.shape}")
    return arr


def read_thermal_raw(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Read raw thermal image array without claiming radiometric calibration (DR-32).

    Never assumes JPEG or PNG files are radiometric temperatures.
    """
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Thermal image file not found: {img_path}")

    suffix = img_path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        try:
            import tifffile

            with tifffile.TiffFile(img_path) as tif:
                arr = tif.asarray()
            metadata: dict[str, Any] = {
                "format": "TIFF",
                "shape": tuple(arr.shape),
                "dtype": str(arr.dtype),
                "calibration_claimed": False,
            }
            return arr, metadata
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Unreadable or corrupt TIFF thermal image '{img_path}': {exc}"
            ) from exc

    try:
        with Image.open(img_path) as img:
            transposed = ImageOps.exif_transpose(img)
            arr = np.asarray(transposed)
            metadata = {
                "format": img.format or suffix.lstrip(".").upper(),
                "mode": img.mode,
                "shape": tuple(arr.shape),
                "dtype": str(arr.dtype),
                "calibration_claimed": False,
            }
            return arr, metadata
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable or corrupt thermal image '{img_path}': {exc}") from exc


def verify_image_readable(path: Path | str) -> None:
    """Verify that an image file exists and can be decoded without error."""
    img_path = Path(path)
    if not img_path.exists() or not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    suffix = img_path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        read_thermal_raw(img_path)
        return

    try:
        with Image.open(img_path) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable or corrupt image '{img_path}': {exc}") from exc
