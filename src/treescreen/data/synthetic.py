"""Synthetic dataset generator for Phase 1 testing (P1-T08).

All generated rows and manifests are stamped `data_provenance="synthetic"`.
Synthetic data is for software verification only and is never a scientific finding.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from treescreen.common.constants import AZIMUTH_SLOTS_DEG, V_MAX
from treescreen.common.seeds import derive_seed
from treescreen.data.schema import (
    SCHEMA_VERSION,
    TOMOGRAPHY_SCHEMA,
    TREES_SCHEMA,
    VIEWS_SCHEMA,
    column_names,
    derive_all_labels,
    format_view_id,
)


def _make_synthetic_rgb(width: int, height: int, seed: int, label_text: str) -> Image.Image:
    """Create a tiny visibly synthetic RGB image (striped + geometric marker)."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    base_color = rng.integers(40, 220, size=3, dtype=np.uint8)
    arr[:, :] = base_color
    arr[::4, :, :] = 255 - base_color
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([1, 1, max(2, width - 2), max(2, height - 2)], outline=(255, 255, 0))
    draw.text((2, 2), label_text[:4], fill=(255, 255, 255))
    return img


def _make_synthetic_thermal(width: int, height: int, seed: int) -> Image.Image:
    """Create a tiny visibly synthetic grayscale thermal-placeholder PNG."""
    rng = np.random.default_rng(seed)
    grad = np.linspace(40, 200, width, dtype=np.uint8)[None, :]
    noise = rng.integers(0, 15, size=(height, width), dtype=np.uint8)
    arr = np.clip(grad + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _save_exif_rotated_jpeg(img: Image.Image, path: Path, orientation: int = 6) -> None:
    """Save a JPEG with an explicit EXIF Orientation tag (default 6 = 90° CW)."""
    exif = img.getexif()
    exif[0x0112] = orientation  # Orientation tag
    img.save(path, format="JPEG", exif=exif, quality=90)


def generate_synthetic_dataset(
    root: Path | str,
    n_trees: int = 12,
    seed: int = 12345,
) -> Path:
    """Generate a complete synthetic dataset root following §10 and §11.

    Includes:
      - labelled and unlabelled trees
      - >= 6 street blocks across 3 wards (supporting block5 and lowo)
      - boundary compromised_pct == 30.0
      - view_available=False views
      - a non-primary (pilot-repeat) session
      - AM and PM synthetic thermal files
      - nullable fields left null (including latitude/longitude)
      - at least one EXIF-rotated JPEG image
      - data_provenance="synthetic" everywhere; no inspection_ratings.csv
    """
    if n_trees < 8:
        raise ValueError(
            "n_trees must be >= 8 so block5 (5+ blocks) and lowo (3 wards) are testable."
        )

    data_root = Path(root).expanduser().resolve()
    for rel_dir in (
        "raw/rgb",
        "raw/thermal",
        "raw/tomography",
        "metadata",
        "annotations",
        "interim",
        "processed",
        "splits",
    ):
        (data_root / rel_dir).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(derive_seed(seed, "synthetic_dataset"))

    wards = ["W01", "W02", "W03"]
    blocks = ["B01", "B02", "B03", "B04", "B05", "B06"]
    species_list = [
        ("Peltophorum pterocarpum", "broadleaf"),
        ("Samanea saman", "broadleaf"),
        ("Ficus benghalensis", "ficus"),
    ]

    n_unlabelled = max(2, n_trees // 4)
    n_labelled = n_trees - n_unlabelled

    tree_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    tomo_rows: list[dict[str, Any]] = []
    files_to_hash: list[Path] = []

    exif_placed = False

    for i in range(n_trees):
        tid = f"SYN_{i + 1:04d}"
        ward = wards[i % len(wards)]
        block = blocks[i % len(blocks)]
        sp, sp_grp = species_list[i % len(species_list)]

        tree_rows.append(
            {
                "tree_id": tid,
                "species": sp,
                "species_group": sp_grp,
                "dbh_cm": round(float(rng.uniform(25.0, 95.0)), 1),
                "height_m": round(float(rng.uniform(6.0, 18.0)), 1),
                "crown_size_m": None,
                "pit_length_m": 1.5,
                "pit_width_m": 1.5,
                "excavation_history": None,
                "pruning_history": None,
                "wind_exposure": None,
                "site_type": "street",
                "street_block_id": block,
                "ward_id": ward,
                "latitude": None,
                "longitude": None,
                "severe_visible_defect_flag": bool(i % 7 == 0),
                "data_provenance": "synthetic",
                "schema_version": SCHEMA_VERSION,
            }
        )

        # Sessions: primary sess01 for all trees; repeat sess02 for first 2 trees
        sessions = [("sess01", True)]
        if i < 2:
            sessions.append(("sess02", False))

        for sess_id, is_primary in sessions:
            rgb_dir = data_root / "raw" / "rgb" / tid / sess_id
            th_dir = data_root / "raw" / "thermal" / tid / sess_id
            rgb_dir.mkdir(parents=True, exist_ok=True)
            th_dir.mkdir(parents=True, exist_ok=True)

            for slot in range(V_MAX):
                vid = format_view_id(tid, sess_id, slot)
                az = float(AZIMUTH_SLOTS_DEG[slot])
                available = not (i % 3 == 0 and slot == 2)

                rgb_rel: str | None = None
                th_am_rel: str | None = None
                th_pm_rel: str | None = None
                unusable_reason: str | None = None

                if available:
                    if not exif_placed:
                        rgb_file = rgb_dir / f"{vid}.jpg"
                        img = _make_synthetic_rgb(24, 16, seed + i * 10 + slot, vid)
                        _save_exif_rotated_jpeg(img, rgb_file, orientation=6)
                        exif_placed = True
                    else:
                        rgb_file = rgb_dir / f"{vid}.png"
                        img = _make_synthetic_rgb(16, 16, seed + i * 10 + slot, vid)
                        img.save(rgb_file, format="PNG")
                    rgb_rel = rgb_file.relative_to(data_root).as_posix()
                    files_to_hash.append(rgb_file)

                    # Add thermal AM & PM for even slots
                    if slot % 2 == 0:
                        am_file = th_dir / f"{vid}_am.png"
                        pm_file = th_dir / f"{vid}_pm.png"
                        _make_synthetic_thermal(16, 16, seed + i * 100 + slot).save(
                            am_file, format="PNG"
                        )
                        _make_synthetic_thermal(16, 16, seed + i * 200 + slot).save(
                            pm_file, format="PNG"
                        )
                        th_am_rel = am_file.relative_to(data_root).as_posix()
                        th_pm_rel = pm_file.relative_to(data_root).as_posix()
                        files_to_hash.extend([am_file, pm_file])
                else:
                    unusable_reason = "vehicle"

                view_rows.append(
                    {
                        "tree_id": tid,
                        "session_id": sess_id,
                        "is_primary_session": is_primary,
                        "view_slot": slot,
                        "view_id": vid,
                        "azimuth_deg": az,
                        "capture_timestamp_rgb": "2026-05-10T08:30:00+05:30" if available else None,
                        "rgb_path": rgb_rel,
                        "thermal_am_path": th_am_rel,
                        "thermal_pm_path": th_pm_rel,
                        "thermal_am_timestamp": "2026-05-10T08:30:00+05:30" if th_am_rel else None,
                        "thermal_pm_timestamp": "2026-05-10T18:30:00+05:30" if th_pm_rel else None,
                        "thermal_is_radiometric": None,
                        "camera_model_rgb": None,
                        "camera_model_thermal": None,
                        "capture_distance_m": 5.0 if available else None,
                        "weather": "clear",
                        "sun_condition": None,
                        "wetness": None,
                        "thermal_ref_description": None,
                        "thermal_ref_value": None,
                        "view_available": available,
                        "unusable_reason": unusable_reason,
                        "image_quality_flag": None,
                        "data_provenance": "synthetic",
                        "schema_version": SCHEMA_VERSION,
                    }
                )

        # Labelled subset only; unlabelled trees have NO tomography row
        if i < n_labelled:
            if i == 0:
                pct = 30.0  # Exact boundary test case
            elif i % 3 == 0:
                pct = round(float(rng.uniform(32.0, 65.0)), 1)
            else:
                pct = round(float(rng.uniform(2.0, 28.0)), 1)

            labels_dict = derive_all_labels(pct)
            tomo_rows.append(
                {
                    "tree_id": tid,
                    "tomography_date": "2026-05-15",
                    "compromised_pct": pct,
                    "y_30": labels_dict["y_30"],
                    "y_20": labels_dict["y_20"],
                    "y_40": labels_dict["y_40"],
                    "tomography_device": None,
                    "tomography_method": None,
                    "quality_flag": "ok",
                    "ambiguous_flag": bool(i == 1),
                    "drilling_performed": False,
                    "sampling_probability": 0.25 if i % 2 == 0 else 0.5,
                    "sampling_stratum": f"{sp_grp}_low_low",
                    "notes": "synthetic fixture",
                    "data_provenance": "synthetic",
                    "schema_version": SCHEMA_VERSION,
                }
            )

    trees_df = pd.DataFrame(tree_rows, columns=column_names(TREES_SCHEMA))
    views_df = pd.DataFrame(view_rows, columns=column_names(VIEWS_SCHEMA))
    tomo_df = pd.DataFrame(tomo_rows, columns=column_names(TOMOGRAPHY_SCHEMA))

    trees_csv = data_root / "metadata" / "trees.csv"
    views_csv = data_root / "metadata" / "views.csv"
    tomo_csv = data_root / "metadata" / "tomography.csv"
    # Always write LF line endings so checksums are identical on Windows, macOS and Linux.
    trees_df.to_csv(trees_csv, index=False, lineterminator="\n")
    views_df.to_csv(views_csv, index=False, lineterminator="\n")
    tomo_df.to_csv(tomo_csv, index=False, lineterminator="\n")
    files_to_hash.extend([trees_csv, views_csv, tomo_csv])

    manifest: dict[str, Any] = {
        "dataset_version": f"0.1.0-synthetic-seed{seed}",
        "schema_version": SCHEMA_VERSION,
        "dataset_status": "SYNTHETIC_FIXTURE",
        "data_provenance": "synthetic",
        "checksum_file": "metadata/checksums.sha256",
        "notes": "SYNTHETIC DATA ONLY — for software verification, not a scientific result.",
    }
    manifest_path = data_root / "manifest.yaml"
    with manifest_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    checksum_lines: list[str] = []
    for fpath in sorted(files_to_hash, key=lambda p: p.relative_to(data_root).as_posix()):
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        rel = fpath.relative_to(data_root).as_posix()
        checksum_lines.append(f"{digest}  {rel}")
    (data_root / "metadata" / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    return data_root
