"""Thermal cue tau_v (P2-T05; DR-32 and DR-33 OPEN).

    tau_v = (T_trunk - T_ref)_{18:30} - (T_trunk - T_ref)_{08:30}

Calibration honesty (DR-32): ``ThermalFrame.temperature_c`` is ``None`` unless radiometric
calibration is confirmed. When either frame lacks calibrated temperatures, tau is computed
from raw pixel values, ``tau_is_calibrated = False``, and tau is in *relative raw units*
(NOT kelvin / degrees C). Ordinary JPEG thermal images never give calibrated temperatures.

Proposals pending DR-33 (field protocol not yet defined):
* T_trunk = median of thermal pixels under the trunk mask.
* T_ref  = median of the remaining frame pixels after dilating the trunk mask by
  ``background_exclusion_dilate_px`` ("background_median"), or 0 ("none").
* Trunk mask transfer RGB -> thermal: ``assumed_coaligned`` — the RGB trunk mask is
  resized (nearest neighbour) onto the thermal grid, assuming both cameras share the field
  of view. ``phase_correlation`` additionally estimates a translation between the AM and PM
  frames and shifts the mask for the PM frame; shifts above ``max_registration_shift_px``
  invalidate the view's tau.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from treescreen.data.loaders import ThermalFrame
from treescreen.features.config import ThermalConfig


@dataclass
class TauResult:
    tau: float
    tau_is_calibrated: bool
    thermal_valid: bool
    reason: str
    n_trunk_px: int = 0
    registration_shift_px: float = 0.0
    components: dict[str, float] = field(default_factory=dict)


def _invalid(reason: str) -> TauResult:
    return TauResult(float("nan"), False, False, reason)


def frame_values(frame: ThermalFrame) -> tuple[np.ndarray, bool]:
    """2-D float array to use for statistics, and whether it is calibrated temperature."""
    if frame.temperature_c is not None:
        arr = np.asarray(frame.temperature_c, dtype=np.float64)
        calibrated = True
    else:
        arr = np.asarray(frame.raw, dtype=np.float64)
        calibrated = False
    if arr.ndim == 3:  # colour-mapped thermal JPEG/PNG: use luminance-like mean (relative only)
        arr = arr[..., :3].mean(axis=2)
        calibrated = False
    if arr.ndim != 2:
        raise ValueError(f"Thermal frame must be 2-D after reduction, got {arr.shape}")
    return arr, calibrated


def transfer_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a bool mask onto another grid (assumed co-aligned FOV)."""
    if mask.shape == shape:
        return mask.astype(bool)
    resized = cv2.resize(
        mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def _shift_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(
        mask.astype(np.uint8),
        m,
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    return out.astype(bool)


def _frame_offset(
    trunk: np.ndarray, values: np.ndarray, cfg: ThermalConfig
) -> tuple[float, float, int]:
    """(T_trunk, T_ref, n_trunk_px) for one frame."""
    trunk_vals = values[trunk]
    t_trunk = float(np.median(trunk_vals))
    if cfg.t_ref_method == "none":
        return t_trunk, 0.0, int(trunk_vals.size)
    k = max(0, int(cfg.background_exclusion_dilate_px))
    excl = (
        cv2.dilate(trunk.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
        if k
        else trunk
    )
    bg = values[~excl]
    if bg.size == 0:
        return t_trunk, float("nan"), int(trunk_vals.size)
    return t_trunk, float(np.median(bg)), int(trunk_vals.size)


def compute_tau(
    trunk_rgb: np.ndarray,
    frame_am: ThermalFrame | None,
    frame_pm: ThermalFrame | None,
    cfg: ThermalConfig,
) -> TauResult:
    """Compute tau_v for one view from its RGB trunk mask and AM/PM thermal frames."""
    if not cfg.include_tau:
        return _invalid("tau_excluded_by_config_DR14")
    if frame_am is None or frame_pm is None:
        return _invalid("thermal_frame_missing")
    if not trunk_rgb.any():
        return _invalid("no_trunk_mask")

    v_am, cal_am = frame_values(frame_am)
    v_pm, cal_pm = frame_values(frame_pm)
    if v_am.shape != v_pm.shape:
        return _invalid("am_pm_shape_mismatch")

    m_am = transfer_mask(trunk_rgb, v_am.shape)
    shift = 0.0
    m_pm = m_am
    if cfg.registration == "phase_correlation":
        (dx, dy), _ = cv2.phaseCorrelate(v_am.astype(np.float64), v_pm.astype(np.float64))
        shift = float(np.hypot(dx, dy))
        if shift > cfg.max_registration_shift_px:
            res = _invalid("am_pm_registration_shift_too_large")
            res.registration_shift_px = shift
            return res
        m_pm = _shift_mask(m_am, dx, dy)

    n_px = int(min(m_am.sum(), m_pm.sum()))
    if n_px < cfg.min_trunk_thermal_px:
        return _invalid("too_few_trunk_thermal_pixels")

    tt_am, tr_am, _ = _frame_offset(m_am, v_am, cfg)
    tt_pm, tr_pm, _ = _frame_offset(m_pm, v_pm, cfg)
    if not all(np.isfinite([tt_am, tr_am, tt_pm, tr_pm])):
        return _invalid("reference_region_empty")

    tau = (tt_pm - tr_pm) - (tt_am - tr_am)
    return TauResult(
        tau=float(tau),
        tau_is_calibrated=bool(cal_am and cal_pm),
        thermal_valid=True,
        reason="ok",
        n_trunk_px=n_px,
        registration_shift_px=shift,
        components={"t_trunk_am": tt_am, "t_ref_am": tr_am, "t_trunk_pm": tt_pm, "t_ref_pm": tr_pm},
    )
