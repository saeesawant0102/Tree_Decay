"""Common 3-D lean fit across views — MASTER §8.1 Eq. A (P2-T04, DR-43 proposal).

    t_hat = argmin_t  sum_v m_v ( tan(kappa_v) - (-t_x sin(theta_v) + t_y cos(theta_v)) )^2
    lambda = arctan(||t_hat||)

One lean vector per tree. ``theta_v`` is the view azimuth (degrees, north = 0, clockwise)
and ``kappa_v`` the signed image trunk angle (+ = top toward image right).

Validity rules (proposal):
* at least ``min_views`` usable views;
* the 2x2 normal matrix ``A^T A`` must be well conditioned
  (``cond <= max_condition_number``). Opposite views (theta and theta + 180) give
  parallel rows, rank 1, cond = inf, and are rejected.

Per-view lean seen in view v (cue ``lambda_v``, DR-43 proposal):
    lambda_v = degrees( arctan( -t_x sin(theta_v) + t_y cos(theta_v) ) )   (signed)

Geographic note: ``t`` lives in the Eq. A frame. If the azimuth is the camera's bearing
*from* the tree and kappa > 0 means "top toward image right", then the lean of the top
per unit height in (east, north) is ``t_east = -t_y`` and ``t_north = -t_x``
(verified by the simulated pinhole test in tests/features/test_lean.py).

Assumptions (from the PDF): roughly straight trunk, level camera, no lens distortion.
Real-world error is untested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class LeanFit:
    t_x: float
    t_y: float
    lambda_deg: float
    rmse_deg: float
    n_views: int
    condition_number: float
    valid: bool
    reason: str
    residuals_deg: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))


def design_matrix(azimuth_deg: np.ndarray) -> np.ndarray:
    th = np.radians(np.asarray(azimuth_deg, dtype=np.float64))
    return np.column_stack([-np.sin(th), np.cos(th)])


def view_lean_deg(t_x: float, t_y: float, azimuth_deg: np.ndarray | float) -> np.ndarray:
    """Signed lean component seen in each view (degrees)."""
    a = design_matrix(np.atleast_1d(azimuth_deg))
    return np.degrees(np.arctan(a @ np.array([t_x, t_y], dtype=np.float64)))


def _invalid(n: int, cond: float, reason: str, size: int) -> LeanFit:
    nan = float("nan")
    return LeanFit(nan, nan, nan, nan, n, cond, False, reason, np.full(size, np.nan))


def fit_lean(
    kappa_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    usable: np.ndarray,
    *,
    min_views: int = 2,
    max_condition_number: float = 50.0,
) -> LeanFit:
    """Fit Eq. A. Inputs are aligned 1-D arrays over a tree's view slots.

    ``usable`` should already exclude views with no trunk / unreliable kappa.
    Residuals are returned for every input slot (NaN where not usable).
    """
    kappa = np.asarray(kappa_deg, dtype=np.float64)
    az = np.asarray(azimuth_deg, dtype=np.float64)
    use = np.asarray(usable, dtype=bool) & np.isfinite(kappa) & np.isfinite(az)
    if not (kappa.shape == az.shape == use.shape):
        raise ValueError("kappa_deg, azimuth_deg and usable must have the same shape")
    n = int(use.sum())
    if n < min_views:
        return _invalid(n, float("nan"), f"fewer_than_{min_views}_usable_views", kappa.size)

    a = design_matrix(az[use])
    ata = a.T @ a
    eig = np.linalg.eigvalsh(ata)
    cond = float("inf") if eig[0] <= 1e-12 * max(eig[1], 1e-300) else float(eig[1] / eig[0])
    if not math.isfinite(cond) or cond > max_condition_number:
        return _invalid(n, cond, "ill_conditioned_views_opposite_or_too_close", kappa.size)

    b = np.tan(np.radians(kappa[use]))
    t, *_ = np.linalg.lstsq(a, b, rcond=None)
    t_x, t_y = float(t[0]), float(t[1])

    pred_all = view_lean_deg(t_x, t_y, az)
    residuals = np.where(use, kappa - pred_all, np.nan)
    rmse = float(np.sqrt(np.nanmean(residuals[use] ** 2)))
    lam = math.degrees(math.atan(math.hypot(t_x, t_y)))
    return LeanFit(t_x, t_y, lam, rmse, n, cond, True, "ok", residuals)
