"""Synthetic street-tree scenes with known ground truth, for Phase 2 testing only.

Renders each view through a level pinhole camera (the model assumed by Eq. A and the
DR-42 ground-plane correction): a leaning cylindrical trunk, a dark visible-cue patch,
a soil tree pit of radius ``r_pit`` surrounded by grey paving, and a sky/wall background.
Thermal AM/PM frames are 16-bit relative-unit images (never radiometric).

The data root is a valid Phase 1 dataset (schema 0.1.0-provisional) stamped
``data_provenance = "synthetic"``. Ground truth is written to ``synthetic_truth/`` and
manual reference masks to ``annotations/masks/`` (DR-45 proposal layout).

SYNTHETIC DATA ONLY — software verification, never a scientific result.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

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

# Palette matched to configs/features.yaml colour thresholds (RGB).
SKY = (175, 195, 220)
SOIL = (70, 120, 50)
PAVING = (140, 140, 140)
BARK = (120, 75, 40)
CUE = (30, 22, 15)


@dataclass(frozen=True)
class Camera:
    width: int = 240
    height: int = 400
    focal_px: float = 220.0
    height_m: float = 1.5

    @property
    def cx(self) -> float:
        return 0.5 * self.width

    @property
    def horizon(self) -> float:
        return 0.5 * self.height


@dataclass(frozen=True)
class TreeSpec:
    radius_m: float = 0.25
    height_m: float = 6.0
    t_east: float = 0.0  # lean of the axis per unit height (east component)
    t_north: float = 0.0
    r_pit_m: float = 0.6
    cue_height_m: float = 2.5
    cue_half_height_m: float = 0.35
    cue_width_frac: float = 0.6  # cue ellipse half-width as a fraction of trunk half-width
    # Park cues (V3). Defaults reproduce the original circular, flare-free trunk exactly.
    flare: float = (
        0.0  # extra radius at the ground, relative: r(z) = R (1 + flare e^(-z / flare_decay_m))
    )
    flare_decay_m: float = 0.3
    ellipse_ratio: float = 1.0  # cross-section semi-axes R*sqrt(k) and R/sqrt(k)
    ellipse_angle_deg: float = 0.0  # orientation of the long axis, from east, counter-clockwise


def radius_at(spec: TreeSpec, z: float) -> float:
    """Mean-radius scale of the cross-section at height z (m)."""
    return spec.radius_m * (1.0 + spec.flare * math.exp(-z / spec.flare_decay_m))


def true_beta(spec: TreeSpec, flare_h: float = 0.3, breast_h: float = 1.3) -> float:
    """Exact basal-flare cue: width(0.3 m) / width(1.3 m) - 1 (same in every view)."""
    return radius_at(spec, flare_h) / radius_at(spec, breast_h) - 1.0


def dbh_m(spec: TreeSpec, breast_h: float = 1.3) -> float:
    """Circumference at breast height / pi (Ramanujan's ellipse perimeter)."""
    r = radius_at(spec, breast_h)
    a, b = r * math.sqrt(spec.ellipse_ratio), r / math.sqrt(spec.ellipse_ratio)
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h))) / math.pi


def eq_a_t(spec: TreeSpec) -> tuple[float, float]:
    """Eq. A frame components for a tree lean (see treescreen.features.lean docstring)."""
    return -spec.t_north, -spec.t_east


def true_s(spec: TreeSpec, r_out_m: float = 1.0) -> float:
    """Radially symmetric sealing => exact ground-area ratio in the annulus R..r_out."""
    r_in = spec.radius_m
    r_pit = min(max(spec.r_pit_m, r_in), r_out_m)
    return (r_out_m**2 - r_pit**2) / (r_out_m**2 - r_in**2)


def _camera_basis(azimuth_deg: float, distance_m: float, cam: Camera) -> tuple[np.ndarray, ...]:
    th = math.radians(azimuth_deg)
    c = np.array([distance_m * math.sin(th), distance_m * math.cos(th), cam.height_m])
    d = np.array([-math.sin(th), -math.cos(th), 0.0])  # forward (towards tree)
    r = np.array([-math.cos(th), math.sin(th), 0.0])  # image right
    u = np.array([0.0, 0.0, 1.0])
    return c, d, r, u


def _project(
    points: np.ndarray, c: np.ndarray, d: np.ndarray, r: np.ndarray, u: np.ndarray, cam: Camera
) -> np.ndarray:
    rel = points - c
    zc = rel @ d
    xc = rel @ r
    yc = rel @ u
    return np.column_stack([cam.cx + cam.focal_px * xc / zc, cam.horizon - cam.focal_px * yc / zc])


def _fill_convex_exact(mask: np.ndarray, pts: np.ndarray) -> None:
    """Set pixels whose CENTRE lies inside the convex hull of ``pts`` (continuous coords,
    pixel (r, c) centre at (c + 0.5, r + 0.5)). Exact, unlike cv2.fillPoly which also paints
    the outline and widens shapes by about one pixel."""
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    h, w = mask.shape
    c0 = max(0, int(np.floor(hull[:, 0].min() - 0.5)))
    c1 = min(w, int(np.ceil(hull[:, 0].max() + 0.5)))
    r0 = max(0, int(np.floor(hull[:, 1].min() - 0.5)))
    r1 = min(h, int(np.ceil(hull[:, 1].max() + 0.5)))
    if c0 >= c1 or r0 >= r1:
        return
    vv, uu = np.mgrid[r0:r1, c0:c1].astype(np.float64) + 0.5
    inside = np.ones(uu.shape, dtype=bool)
    n = len(hull)
    # cv2.convexHull returns points in a consistent orientation; test each edge half-plane.
    area2 = sum(
        hull[i, 0] * hull[(i + 1) % n, 1] - hull[(i + 1) % n, 0] * hull[i, 1] for i in range(n)
    )
    sign = 1.0 if area2 >= 0 else -1.0
    for i in range(n):
        x0, y0 = hull[i]
        x1, y1 = hull[(i + 1) % n]
        cross = (x1 - x0) * (vv - y0) - (y1 - y0) * (uu - x0)
        inside &= sign * cross >= 0
    mask[r0:r1, c0:c1] |= inside


def render_view(
    spec: TreeSpec,
    azimuth_deg: float,
    distance_m: float,
    cam: Camera,
    rng: np.random.Generator,
    noise: int = 6,
) -> dict[str, np.ndarray]:
    """Render RGB plus exact masks (trunk, cue, sealed surface) for one view."""
    h, w = cam.height, cam.width
    c, d, r, u = _camera_basis(azimuth_deg, distance_m, cam)

    # --- trunk silhouette: union of convex hulls of consecutive horizontal circle slices
    trunk_b = np.zeros((h, w), bool)
    phis = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    zs = np.linspace(0.0, spec.height_m, 41)
    if spec.flare:
        zs = np.union1d(zs, np.linspace(0.0, 2.0, 81))  # resolve the flare profile
    k = math.sqrt(spec.ellipse_ratio)
    rot = math.radians(spec.ellipse_angle_deg)
    ex = k * np.cos(phis) * math.cos(rot) - np.sin(phis) / k * math.sin(rot)
    ey = k * np.cos(phis) * math.sin(rot) + np.sin(phis) / k * math.cos(rot)
    prev = None
    for z in zs:
        centre = np.array([z * spec.t_east, z * spec.t_north, z])
        ring = centre + radius_at(spec, z) * np.column_stack([ex, ey, np.zeros_like(phis)])
        pts = _project(ring, c, d, r, u, cam)
        if prev is not None:
            _fill_convex_exact(trunk_b, np.vstack([prev, pts]))
        prev = pts

    # --- visible cue patch: ellipse around the projected axis point at cue_height
    zc_h = spec.cue_height_m
    axis_pt = np.array([[zc_h * spec.t_east, zc_h * spec.t_north, zc_h]])
    top_pt = axis_pt + np.array([[0, 0, spec.cue_half_height_m]])
    (cu, cv_), (_, tv) = _project(np.vstack([axis_pt, top_pt]), c, d, r, u, cam)
    depth = float((axis_pt[0] - c) @ d)
    half_w = spec.cue_width_frac * cam.focal_px * spec.radius_m / depth
    half_h = abs(cv_ - tv)
    vg, ug = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    cue_b = (
        ((ug - cu) / max(half_w, 0.5)) ** 2 + ((vg - cv_) / max(half_h, 0.5)) ** 2 <= 1.0
    ) & trunk_b

    # --- ground: back-project pixel centres below the horizon onto the ground plane
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    dv = vv - cam.horizon
    below = dv > 0
    zc_g = np.where(below, cam.focal_px * cam.height_m / np.where(below, dv, 1.0), 0.0)
    xc_g = (uu - cam.cx) * zc_g / cam.focal_px
    gx = c[0] + xc_g * r[0] + zc_g * d[0]
    gy = c[1] + xc_g * r[1] + zc_g * d[1]
    rho = np.hypot(gx, gy)
    soil = below & (rho < spec.r_pit_m)
    paving = below & ~soil

    rgb = np.empty((h, w, 3), np.float64)
    rgb[:] = SKY
    rgb[soil] = SOIL
    rgb[paving] = PAVING
    rgb[trunk_b] = BARK
    rgb[cue_b] = CUE
    if noise:
        rgb += rng.integers(-noise, noise + 1, size=rgb.shape)
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    return {"rgb": rgb_u8, "trunk": trunk_b, "cue": cue_b, "sealed": paving & ~trunk_b}


def render_thermal(
    trunk: np.ndarray,
    background: float,
    trunk_offset: float,
    rng: np.random.Generator,
    scale: float = 0.5,
    noise_sd: float = 15.0,
) -> np.ndarray:
    """16-bit relative-unit thermal frame on a co-aligned grid (nearest-resized trunk)."""
    th, tw = int(round(trunk.shape[0] * scale)), int(round(trunk.shape[1] * scale))
    m = cv2.resize(trunk.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST).astype(bool)
    arr = np.full((th, tw), background, np.float64) + rng.normal(0, noise_sd, size=(th, tw))
    arr[m] += trunk_offset
    return np.clip(arr, 0, 65535).astype(np.uint16)


def _save_mask(path: Path, m: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m.astype(np.uint8) * 255, mode="L").save(path)


def generate_synthetic_scene_dataset(
    root: Path | str,
    n_trees: int = 8,
    seed: int = 2026,
    camera: Camera | None = None,
    distance_m: float = 6.0,
    tau_session_sd: float = 30.0,
) -> Path:
    """Write a Phase-1-valid synthetic data root with known Phase 2 ground truth.

    Special cases built in (tree index i):
      * i % 3 == 0 : slot 3 unavailable (vehicle)
      * i == 1     : only slots 0 and 3 available (opposite views -> lean must be invalid)
      * i == 2     : capture_distance_m missing (s falls back to image ellipse)
      * i == 4     : slot 5 has no thermal files
      * i == 5     : slot 1 image_quality_flag = "blur"
      * i < 2      : extra non-primary session "sess02" (pilot repeat) with tau noise
    """
    if n_trees < 6:
        raise ValueError("n_trees must be >= 6 so every special case and 5 blocks exist")
    cam = camera or Camera()
    data_root = Path(root).expanduser().resolve()
    for rel in (
        "raw/rgb",
        "raw/thermal",
        "metadata",
        "annotations/masks",
        "interim",
        "processed",
        "splits",
        "synthetic_truth",
    ):
        (data_root / rel).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(derive_seed(seed, "synthetic_scenes"))
    wards = ["W01", "W02", "W03"]
    blocks = ["B01", "B02", "B03", "B04", "B05", "B06"]

    tree_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    tomo_rows: list[dict[str, Any]] = []
    truth_views: list[dict[str, Any]] = []
    truth_trees: list[dict[str, Any]] = []
    files: list[Path] = []

    for i in range(n_trees):
        tid = f"SCN_{i + 1:04d}"
        lean_mag = math.tan(math.radians(rng.uniform(1.0, 8.0)))
        lean_dir = rng.uniform(0, 2 * math.pi)
        spec = TreeSpec(
            radius_m=round(float(rng.uniform(0.18, 0.32)), 3),
            t_east=lean_mag * math.sin(lean_dir),
            t_north=lean_mag * math.cos(lean_dir),
            r_pit_m=round(float(rng.uniform(0.4, 0.8)), 3),
            cue_width_frac=float(rng.uniform(0.2, 0.7)),
        )
        tx, ty = eq_a_t(spec)
        truth_trees.append(
            {
                "tree_id": tid,
                "t_x": tx,
                "t_y": ty,
                "t_east": spec.t_east,
                "t_north": spec.t_north,
                "lambda_deg": math.degrees(math.atan(math.hypot(tx, ty))),
                "radius_m": spec.radius_m,
                "r_pit_m": spec.r_pit_m,
                "s_true": true_s(spec),
                "lean_expected_valid": i != 1,
            }
        )
        tree_rows.append(
            {
                "tree_id": tid,
                "species": "Synthetic arbor",
                "species_group": ["broadleaf", "ficus"][i % 2],
                "dbh_cm": round(spec.radius_m * 200.0, 1),
                "height_m": spec.height_m,
                "crown_size_m": None,
                "pit_length_m": round(2 * spec.r_pit_m, 2),
                "pit_width_m": round(2 * spec.r_pit_m, 2),
                "excavation_history": None,
                "pruning_history": None,
                "wind_exposure": None,
                "site_type": "street",
                "street_block_id": blocks[i % len(blocks)],
                "ward_id": wards[i % len(wards)],
                "latitude": None,
                "longitude": None,
                "severe_visible_defect_flag": bool(i == 3),
                "data_provenance": "synthetic",
                "schema_version": SCHEMA_VERSION,
            }
        )
        tau_true = float(rng.uniform(-800, 800))
        off_am = float(rng.uniform(-300, 300))
        sessions = [("sess01", True)] + ([("sess02", False)] if i < 2 else [])
        for sess, primary in sessions:
            tau_sess = tau_true + (
                float(rng.normal(0, tau_session_sd)) if tau_session_sd > 0 else 0.0
            )
            for slot in range(V_MAX):
                vid = format_view_id(tid, sess, slot)
                az = float(AZIMUTH_SLOTS_DEG[slot])
                available = not ((i % 3 == 0 and slot == 3) or (i == 1 and slot not in (0, 3)))
                row: dict[str, Any] = {c: None for c in column_names(VIEWS_SCHEMA)}
                row.update(
                    {
                        "tree_id": tid,
                        "session_id": sess,
                        "is_primary_session": primary,
                        "view_slot": slot,
                        "view_id": vid,
                        "azimuth_deg": az,
                        "view_available": available,
                        "unusable_reason": None if available else "vehicle",
                        "thermal_is_radiometric": False,
                        "weather": "clear",
                        "capture_distance_m": None if (i == 2 or not available) else distance_m,
                        "image_quality_flag": "blur" if (i == 5 and slot == 1) else None,
                        "data_provenance": "synthetic",
                        "schema_version": SCHEMA_VERSION,
                    }
                )
                if available:
                    view_rng = np.random.default_rng(derive_seed(seed, vid))
                    rend = render_view(spec, az, distance_m, cam, view_rng)
                    rgb_path = data_root / "raw" / "rgb" / tid / sess / f"{vid}.png"
                    rgb_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rend["rgb"], mode="RGB").save(rgb_path)
                    files.append(rgb_path)
                    row["rgb_path"] = rgb_path.relative_to(data_root).as_posix()
                    row["capture_timestamp_rgb"] = "2026-05-10T08:30:00+05:30"
                    for kind in ("trunk", "cue", "sealed"):
                        _save_mask(
                            data_root / "annotations" / "masks" / tid / f"{vid}_{kind}.png",
                            rend[kind],
                        )
                    if not (i == 4 and slot == 5):
                        bg_am, bg_pm = 20000.0, 21500.0
                        am = render_thermal(rend["trunk"], bg_am, off_am, view_rng)
                        pm = render_thermal(rend["trunk"], bg_pm, off_am + tau_sess, view_rng)
                        th_dir = data_root / "raw" / "thermal" / tid / sess
                        th_dir.mkdir(parents=True, exist_ok=True)
                        for tag, arr in (("am", am), ("pm", pm)):
                            p = th_dir / f"{vid}_{tag}.png"
                            cv2.imwrite(str(p), arr)
                            files.append(p)
                            row[f"thermal_{tag}_path"] = p.relative_to(data_root).as_posix()
                        row["thermal_am_timestamp"] = "2026-05-10T08:30:00+05:30"
                        row["thermal_pm_timestamp"] = "2026-05-10T18:30:00+05:30"
                    trunk_px = int(rend["trunk"].sum())
                    truth_views.append(
                        {
                            "tree_id": tid,
                            "session_id": sess,
                            "view_slot": slot,
                            "view_id": vid,
                            "azimuth_deg": az,
                            "a_true": float(rend["cue"].sum()) / trunk_px if trunk_px else math.nan,
                            "s_true": true_s(spec),
                            "kappa_eq_a_deg": math.degrees(
                                math.atan(
                                    -tx * math.sin(math.radians(az))
                                    + ty * math.cos(math.radians(az))
                                )
                            ),
                            "tau_true": tau_sess,
                            "thermal_present": row["thermal_am_path"] is not None,
                        }
                    )
                view_rows.append(row)
        if i < n_trees - 2:  # last two trees stay unlabelled
            pct = round(float(rng.uniform(2.0, 65.0)), 1)
            tomo_rows.append(
                {
                    "tree_id": tid,
                    "tomography_date": "2026-05-15",
                    "compromised_pct": pct,
                    **derive_all_labels(pct),
                    "tomography_device": None,
                    "tomography_method": None,
                    "quality_flag": "ok",
                    "ambiguous_flag": False,
                    "drilling_performed": False,
                    "sampling_probability": 0.5,
                    "sampling_stratum": "synthetic_stratum",
                    "notes": "synthetic scene",
                    "data_provenance": "synthetic",
                    "schema_version": SCHEMA_VERSION,
                }
            )

    meta = data_root / "metadata"
    for name, rows, schema in (
        ("trees", tree_rows, TREES_SCHEMA),
        ("views", view_rows, VIEWS_SCHEMA),
        ("tomography", tomo_rows, TOMOGRAPHY_SCHEMA),
    ):
        p = meta / f"{name}.csv"
        pd.DataFrame(rows, columns=column_names(schema)).to_csv(p, index=False, lineterminator="\n")
        files.append(p)
    pd.DataFrame(truth_views).to_csv(
        data_root / "synthetic_truth" / "views_truth.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(truth_trees).to_csv(
        data_root / "synthetic_truth" / "trees_truth.csv", index=False, lineterminator="\n"
    )
    manifest = {
        "dataset_version": f"0.1.0-synthetic-scenes-seed{seed}",
        "schema_version": SCHEMA_VERSION,
        "dataset_status": "SYNTHETIC_FIXTURE",
        "data_provenance": "synthetic",
        "checksum_file": "metadata/checksums.sha256",
        "notes": "SYNTHETIC SCENES — Phase 2 software verification only, not a scientific result.",
    }
    with (data_root / "manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(data_root).as_posix()}"
        for p in sorted(files, key=lambda q: q.relative_to(data_root).as_posix())
    ]
    (meta / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_root
