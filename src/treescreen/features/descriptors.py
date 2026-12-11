"""Per-view descriptors from masks: a_v, kappa_v, trunk geometry and bounding box (P2-T03/T07).

Conventions (feature schema 0.1.0-provisional):

* Image coordinates: column ``u`` grows to the right, row ``v`` grows downward.
* ``kappa_deg`` is the signed angle of the trunk centre line from image vertical.
  **Positive = the trunk top leans toward image right.** It is estimated by a weighted
  least-squares fit of the per-row trunk centre column against row index
  (``u_c(v) = a + b v``) so that taper, root flare and filled cue holes do not bias it;
  ``kappa = atan(-b)``.
* ``a_v = A_cue / A_trunk`` in image pixels (visible fraction of the trunk silhouette
  flagged as a decay-cue candidate). It is a *visible surface* ratio, not internal decay.
* Trunk bounding box is half-open in pixels of the loaded (EXIF-corrected) RGB frame:
  ``[x0, x1) x [y0, y1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrunkGeometry:
    area_px: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 (half-open)
    base_row: int  # lowest trunk row (largest v)
    base_col: float  # centre column of the trunk at its base rows
    base_width_px: float  # median trunk width over the lowest rows
    kappa_deg: float  # signed angle from vertical; + = top toward image right
    elongation: float  # PCA major/minor standard-deviation ratio
    side_border_fraction: float  # share of trunk rows touching the left/right image border
    n_rows: int


def compute_a(trunk: np.ndarray, cue: np.ndarray) -> float:
    """a_v = cue area / trunk area (NaN if the trunk is empty)."""
    t = int(np.count_nonzero(trunk))
    if t == 0:
        return float("nan")
    return float(np.count_nonzero(cue & trunk)) / float(t)


def _row_runs(trunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows containing trunk, their centre columns and widths (pixel counts)."""
    rows = np.nonzero(trunk.any(axis=1))[0]
    cols = np.arange(trunk.shape[1], dtype=np.float64)
    sub = trunk[rows].astype(np.float64)
    counts = sub.sum(axis=1)
    centres = (sub * cols[None, :]).sum(axis=1) / counts
    return rows, centres, counts


def trunk_kappa_deg(trunk: np.ndarray) -> float:
    """Signed trunk angle from image vertical (degrees), + = top leans right."""
    rows, centres, counts = _row_runs(trunk)
    if rows.size < 2:
        return float("nan")
    w = counts
    v = rows.astype(np.float64)
    vm = np.average(v, weights=w)
    um = np.average(centres, weights=w)
    var_v = np.average((v - vm) ** 2, weights=w)
    if var_v <= 0:
        return float("nan")
    b = np.average((v - vm) * (centres - um), weights=w) / var_v
    return math.degrees(math.atan(-b))


def trunk_elongation(trunk: np.ndarray) -> float:
    ys, xs = np.nonzero(trunk)
    if xs.size < 3:
        return float("nan")
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    ev = np.sort(np.linalg.eigvalsh(cov))
    if ev[0] <= 1e-12:
        return float("inf")
    return float(math.sqrt(ev[1] / ev[0]))


def trunk_geometry(
    trunk: np.ndarray, base_width_rows_fraction: float = 0.15
) -> TrunkGeometry | None:
    """Geometry of a non-empty trunk mask; None when the mask is empty."""
    trunk = trunk.astype(bool)
    area = int(np.count_nonzero(trunk))
    if area == 0:
        return None
    h, w = trunk.shape
    ys, xs = np.nonzero(trunk)
    bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    rows, centres, counts = _row_runs(trunk)
    n_base = max(1, int(round(rows.size * base_width_rows_fraction)))
    base_rows_idx = np.argsort(rows)[-n_base:]
    base_row = int(rows.max())
    base_col = float(np.average(centres[base_rows_idx], weights=counts[base_rows_idx]))
    base_width = float(np.median(counts[base_rows_idx]))
    touches = trunk[:, 0] | trunk[:, w - 1]
    side_frac = float(np.count_nonzero(touches[rows])) / float(rows.size)
    return TrunkGeometry(
        area_px=area,
        bbox=bbox,
        base_row=base_row,
        base_col=base_col,
        base_width_px=base_width,
        kappa_deg=trunk_kappa_deg(trunk),
        elongation=trunk_elongation(trunk),
        side_border_fraction=side_frac,
        n_rows=int(rows.size),
    )
