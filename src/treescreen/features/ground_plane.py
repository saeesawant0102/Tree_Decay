"""Root-zone annulus construction and ground-plane-corrected sealing ratio s_v (DR-42 proposal).

Model (proposal, pending lead approval under DR-42)
--------------------------------------------------
Continuous image coordinates put the centre of pixel (row r, col c) at (c + 0.5, r + 0.5).
Level pinhole camera (the same assumption Eq. A already makes), principal point
``(c_x, v_h)`` where ``v_h`` is the horizon row (default: image centre). A ground pixel
``(u, v)`` with ``v > v_h`` lies at depth ``Z = f h / (v - v_h)`` and lateral position
``X = (u - c_x) Z / f``. The ground area covered by one pixel is ``|d(X,Z)/d(u,v)| =
Z^3 / (f^2 h)``, so each annulus pixel is weighted by ``Z^3``; constants cancel in the
ratio ``s_v = sum(w * sealed) / sum(w * annulus)``.

Scale comes from tree metadata only (no camera intrinsics needed):

* ``f = trunk_width_px * D / DBH`` with ``D = capture_distance_m`` (camera to trunk axis)
  and DBH from ``trees.csv``. Trunk width is measured near the base (root flare is a known
  error source — documented in docs/feature_spec.md).
* ``f h = (v_base - v_h) (D - R)``, R = DBH / 2: the lowest trunk pixel is the trunk's
  front ground contact.

The annulus is ``R <= rho <= R_out`` on the ground around the trunk axis (``R_out`` from
``configs/features.yaml``), minus trunk pixels and anything at/above the horizon.
By default only the **front half** (ground nearer to the camera than the trunk axis) is
used: the trunk hides the near-trunk ground behind it, which would bias s_v towards the
outer part of the ring. The front half is never occluded by the trunk.

Fallback (``method = "image_ellipse"``): when DBH or distance is missing, or the base is not
below the horizon, an image-space elliptical ring around the base is used with uniform
weights. This is NOT ground-plane corrected; it is flagged and q_s is penalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from treescreen.features.config import GroundPlaneConfig
from treescreen.features.descriptors import TrunkGeometry

METHOD_GROUND = "ground_plane"
METHOD_ELLIPSE = "image_ellipse"


@dataclass
class Annulus:
    mask: np.ndarray  # bool (H, W)
    weights: np.ndarray  # float64 (H, W); 0 outside the annulus
    method: str
    focal_px: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.mask))


def ground_area_weights(shape: tuple[int, int], horizon_row: float) -> np.ndarray:
    """Relative ground area per pixel (∝ (v - v_h)^-3) for a level pinhole camera.

    Pixels at or above the horizon get weight 0. The proportionality constant
    (f h)^3 / (f^2 h) is irrelevant for ratios.
    """
    h, w = shape
    v = np.arange(h, dtype=np.float64)[:, None] + 0.5  # pixel centres
    dv = v - horizon_row
    wts = np.zeros((h, 1), dtype=np.float64)
    below = dv > 0
    wts[below] = dv[below] ** -3.0
    return np.broadcast_to(wts, (h, w)).copy()


def _ellipse_annulus(
    shape: tuple[int, int],
    geom: TrunkGeometry,
    trunk: np.ndarray,
    cfg: GroundPlaneConfig,
    note: str,
) -> Annulus:
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    r_in = max(geom.base_width_px / 2.0, 1.0)
    r_out = max(cfg.fallback_outer_radius_trunk_widths * geom.base_width_px, r_in + 1.0)
    du = uu - (geom.base_col + 0.5)
    dv = (vv - (geom.base_row + 0.5)) / max(cfg.fallback_ellipse_aspect, 1e-6)
    rho = np.sqrt(du**2 + dv**2)
    mask = (rho >= r_in) & (rho <= r_out) & ~trunk
    return Annulus(mask=mask, weights=mask.astype(np.float64), method=METHOD_ELLIPSE, notes=[note])


def build_annulus(
    trunk: np.ndarray,
    geom: TrunkGeometry,
    *,
    dbh_m: float | None,
    distance_m: float | None,
    cfg: GroundPlaneConfig,
) -> Annulus:
    """Construct the root-zone annulus for one view (see module docstring)."""
    h, w = trunk.shape
    v_h = cfg.horizon_row_fraction * h
    c_x = cfg.principal_col_fraction * w

    def _finite_pos(x: float | None) -> bool:
        return x is not None and np.isfinite(x) and x > 0

    if not (_finite_pos(dbh_m) and _finite_pos(distance_m)):
        return _ellipse_annulus((h, w), geom, trunk, cfg, "missing_dbh_or_distance")
    assert dbh_m is not None and distance_m is not None
    radius = dbh_m / 2.0
    if distance_m <= radius:
        return _ellipse_annulus((h, w), geom, trunk, cfg, "distance_not_greater_than_radius")
    if geom.base_row <= v_h + 1 or geom.base_width_px < 2:
        return _ellipse_annulus((h, w), geom, trunk, cfg, "base_not_below_horizon")

    # The front ground contact lies between the centre of the lowest trunk row and the
    # centre of the row below it; its expected position is base_row + 1.0.
    base_v = geom.base_row + 1.0
    base_u = geom.base_col + 0.5
    f = geom.base_width_px * distance_m / dbh_m
    fh = (base_v - v_h) * (distance_m - radius)
    x_c = (base_u - c_x) * (distance_m - radius) / f
    z_c = distance_m

    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    dv = vv - v_h
    below = dv > 0
    z = np.where(below, fh / np.where(below, dv, 1.0), 0.0)
    x = (uu - c_x) * z / f
    rho = np.sqrt((x - x_c) ** 2 + (z - z_c) ** 2)
    mask = below & (rho >= radius) & (rho <= cfg.annulus_outer_radius_m) & ~trunk
    if cfg.front_half_only:
        mask &= z <= z_c  # ground between the camera and the trunk axis: never trunk-occluded
    weights = np.where(mask, z**3, 0.0)
    return Annulus(mask=mask, weights=weights, method=METHOD_GROUND, focal_px=float(f))


def compute_s(sealed_surface: np.ndarray, annulus: Annulus) -> float:
    """s_v = weighted sealed area / weighted annulus area (NaN if annulus is empty)."""
    total = float(annulus.weights[annulus.mask].sum())
    if total <= 0 or annulus.area_px == 0:
        return float("nan")
    sealed = annulus.mask & sealed_surface.astype(bool)
    return float(annulus.weights[sealed].sum()) / total
