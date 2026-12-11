"""Cue-quality scores q_vj and view-mask rules (P2-T06; DR-43/DR-44 proposals).

Range and direction (DR-43 proposal): ``q in [0, 1]``, **1 = highest quality**,
``q = 0`` wherever the cue is invalid (cue value NaN). Formulas below are tunable
heuristics recorded in configs/features.yaml — they are design decisions, not research.

* q_a      = min(1, trunk_area / good_trunk_area) * (1 - side_border_fraction)
* q_s      = min(1, annulus_area / good_annulus_area) [* ellipse_fallback_s_factor]
* q_lambda = exp(-rmse_deg / lean_rmse_scale_deg) * min(1, (n_lean_views - 1) / 2)
             (an exactly determined 2-view fit has no residual check, so it is halved)
* q_tau    = min(1, n_trunk_thermal_px / (4 * min_trunk_thermal_px))
             [* uncalibrated_tau_factor if not calibrated]
             [* (1 - shift / max_shift) when phase-correlation registration is used]
* every q is multiplied by the views.csv ``image_quality_flag`` penalty, if listed.

View mask (``mask = True`` = view usable for geometric/visual cues):
primary-session row exists AND view_available AND RGB readable AND trunk segmented with
area >= min_trunk_area_px. Otherwise all cues NaN and q = 0 (Contract C2).
"""

from __future__ import annotations

import math

from treescreen.features.config import QualityConfig, ThermalConfig
from treescreen.features.descriptors import TrunkGeometry
from treescreen.features.ground_plane import METHOD_ELLIPSE, Annulus
from treescreen.features.lean import LeanFit
from treescreen.features.thermal import TauResult


def _clip01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return float(min(1.0, max(0.0, x)))


def image_quality_multiplier(flag: object, cfg: QualityConfig) -> float:
    if flag is None or (isinstance(flag, float) and math.isnan(flag)):
        return 1.0
    try:
        import pandas as pd

        if pd.isna(flag):
            return 1.0
    except (TypeError, ValueError):
        pass
    return float(cfg.image_quality_penalties.get(str(flag).strip(), 1.0))


def q_a(geom: TrunkGeometry | None, cfg: QualityConfig) -> float:
    if geom is None:
        return 0.0
    return _clip01(
        min(1.0, geom.area_px / cfg.good_trunk_area_px) * (1.0 - geom.side_border_fraction)
    )


def q_s(annulus: Annulus | None, cfg: QualityConfig) -> float:
    if annulus is None or annulus.area_px == 0:
        return 0.0
    q = min(1.0, annulus.area_px / cfg.good_annulus_area_px)
    if annulus.method == METHOD_ELLIPSE:
        q *= cfg.ellipse_fallback_s_factor
    return _clip01(q)


def q_lambda(fit: LeanFit, cfg: QualityConfig) -> float:
    if not fit.valid:
        return 0.0
    dof_factor = min(1.0, (fit.n_views - 1) / 2.0)
    return _clip01(math.exp(-fit.rmse_deg / cfg.lean_rmse_scale_deg) * dof_factor)


def q_tau(res: TauResult, cfg: QualityConfig, thermal_cfg: ThermalConfig) -> float:
    if not res.thermal_valid or not math.isfinite(res.tau):
        return 0.0
    q = min(1.0, res.n_trunk_px / (4.0 * max(1, thermal_cfg.min_trunk_thermal_px)))
    if not res.tau_is_calibrated:
        q *= cfg.uncalibrated_tau_factor
    if (
        thermal_cfg.registration == "phase_correlation"
        and thermal_cfg.max_registration_shift_px > 0
    ):
        q *= max(0.0, 1.0 - res.registration_shift_px / thermal_cfg.max_registration_shift_px)
    return _clip01(q)
