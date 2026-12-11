"""Cue-quality scores q in [0, 1] (DR-43/DR-44 proposals)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from treescreen.features.config import QualityConfig, ThermalConfig
from treescreen.features.descriptors import TrunkGeometry
from treescreen.features.ground_plane import METHOD_ELLIPSE, METHOD_GROUND, Annulus
from treescreen.features.lean import LeanFit
from treescreen.features.quality import image_quality_multiplier, q_a, q_lambda, q_s, q_tau
from treescreen.features.thermal import TauResult

pytestmark = pytest.mark.synthetic
Q = QualityConfig()


def _geom(area: int, side: float = 0.0) -> TrunkGeometry:
    return TrunkGeometry(area, (0, 0, 1, 1), 10, 5.0, 4.0, 0.0, 5.0, side, 10)


def _fit(valid: bool, n: int, rmse: float) -> LeanFit:
    nan = float("nan")
    return LeanFit(0.0 if valid else nan, 0.0 if valid else nan, 0.0, rmse, n, 1.0, valid, "ok")


def test_q_a_area_and_border() -> None:
    assert q_a(None, Q) == 0.0
    assert q_a(_geom(800), Q) == 1.0
    assert q_a(_geom(200), Q) == pytest.approx(0.5)
    assert q_a(_geom(800, side=0.25), Q) == pytest.approx(0.75)


def test_q_s_area_and_ellipse_penalty() -> None:
    m = np.zeros((10, 40), bool)
    m[:, :20] = True  # 200 px
    assert q_s(Annulus(m, m.astype(float), METHOD_GROUND), Q) == 1.0
    assert q_s(Annulus(m, m.astype(float), METHOD_ELLIPSE), Q) == pytest.approx(0.5)
    assert q_s(Annulus(np.zeros_like(m), np.zeros((10, 40)), METHOD_GROUND), Q) == 0.0
    assert q_s(None, Q) == 0.0


def test_q_lambda_validity_rmse_and_dof() -> None:
    assert q_lambda(_fit(False, 6, 0.0), Q) == 0.0
    assert q_lambda(_fit(True, 6, 0.0), Q) == 1.0
    assert q_lambda(_fit(True, 2, 0.0), Q) == pytest.approx(0.5)  # exactly determined fit
    assert q_lambda(_fit(True, 6, 2.0), Q) == pytest.approx(math.exp(-1.0))


def test_q_tau_pixels_calibration_and_registration() -> None:
    th = ThermalConfig(min_trunk_thermal_px=6)
    ok = TauResult(1.0, False, True, "ok", n_trunk_px=24)
    assert q_tau(ok, Q, th) == 1.0
    assert q_tau(TauResult(1.0, False, True, "ok", n_trunk_px=12), Q, th) == pytest.approx(0.5)
    assert q_tau(TauResult(float("nan"), False, False, "x"), Q, th) == 0.0
    assert q_tau(ok, QualityConfig(uncalibrated_tau_factor=0.8), th) == pytest.approx(0.8)
    reg = ThermalConfig(registration="phase_correlation", max_registration_shift_px=4.0)
    shifted = TauResult(1.0, True, True, "ok", n_trunk_px=24, registration_shift_px=1.0)
    assert q_tau(shifted, Q, reg) == pytest.approx(0.75)


def test_image_quality_multiplier() -> None:
    assert image_quality_multiplier(None, Q) == 1.0
    assert image_quality_multiplier(float("nan"), Q) == 1.0
    assert image_quality_multiplier("blur", Q) == 0.5
    assert image_quality_multiplier("unknown_flag", Q) == 1.0
