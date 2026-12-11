"""Eq. A common lean fit, rank-deficiency rejection and the simulated pinhole test (P2-T04/T11)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from treescreen.features.descriptors import trunk_geometry
from treescreen.features.lean import design_matrix, fit_lean, view_lean_deg
from treescreen.features.synthetic_scenes import Camera, TreeSpec, eq_a_t, render_view

pytestmark = pytest.mark.synthetic

AZ6 = np.array([0, 60, 120, 180, 240, 300], dtype=float)


def _kappa_from_t(tx: float, ty: float, az: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan(design_matrix(az) @ np.array([tx, ty])))


def test_noise_free_recovery_all_views() -> None:
    tx, ty = 0.08, -0.05
    fit = fit_lean(_kappa_from_t(tx, ty, AZ6), AZ6, np.ones(6, bool))
    assert fit.valid and fit.reason == "ok"
    assert fit.t_x == pytest.approx(tx, abs=1e-12) and fit.t_y == pytest.approx(ty, abs=1e-12)
    assert fit.lambda_deg == pytest.approx(math.degrees(math.atan(math.hypot(tx, ty))))
    assert fit.rmse_deg == pytest.approx(0.0, abs=1e-9)
    assert fit.condition_number == pytest.approx(1.0)


def test_opposite_views_are_rejected_as_rank_deficient() -> None:
    k = _kappa_from_t(0.05, 0.02, np.array([0.0, 180.0]))
    fit = fit_lean(k, np.array([0.0, 180.0]), np.ones(2, bool))
    assert not fit.valid and fit.reason.startswith("ill_conditioned")
    assert math.isnan(fit.t_x) and math.isinf(fit.condition_number)


def test_near_opposite_views_rejected_by_condition_threshold() -> None:
    az = np.array([0.0, 170.0])
    fit = fit_lean(_kappa_from_t(0.05, 0.02, az), az, np.ones(2, bool), max_condition_number=50)
    assert not fit.valid and fit.condition_number > 50


def test_two_orthogonal_views_are_enough_and_masked_views_ignored() -> None:
    k = _kappa_from_t(-0.04, 0.07, AZ6)
    usable = np.array([True, False, False, False, False, False])
    assert not fit_lean(k, AZ6, usable).valid  # one view
    usable = np.array([True, False, False, False, True, False])  # 0 and 240 deg (not opposite)
    k_bad = k.copy()
    k_bad[~usable] = 45.0  # garbage in masked slots must be ignored
    fit = fit_lean(k_bad, AZ6, usable)
    assert fit.valid and fit.t_x == pytest.approx(-0.04) and fit.t_y == pytest.approx(0.07)
    assert np.isnan(fit.residuals_deg[~usable]).all()


def test_view_lean_formula_matches_dr43_proposal() -> None:
    tx, ty = 0.1, 0.03
    lam = view_lean_deg(tx, ty, AZ6)
    expected = np.degrees(np.arctan(-tx * np.sin(np.radians(AZ6)) + ty * np.cos(np.radians(AZ6))))
    assert np.allclose(lam, expected)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        fit_lean(np.zeros(3), np.zeros(4), np.ones(3, bool))


@pytest.mark.parametrize(
    "lean_deg,direction_deg", [(3.0, 20.0), (6.0, 135.0), (8.0, 250.0), (1.5, 310.0)]
)
def test_simulated_pinhole_lean_recovery(lean_deg: float, direction_deg: float) -> None:
    """Render a leaning cylinder through a level pinhole camera from 6 azimuths, measure
    kappa from the rendered silhouettes and recover t with Eq. A."""
    mag = math.tan(math.radians(lean_deg))
    d = math.radians(direction_deg)
    spec = TreeSpec(radius_m=0.25, t_east=mag * math.sin(d), t_north=mag * math.cos(d))
    tx_true, ty_true = eq_a_t(spec)
    cam = Camera()
    kappas = []
    for az in AZ6:
        r = render_view(spec, float(az), 6.0, cam, np.random.default_rng(1), noise=0)
        kappas.append(trunk_geometry(r["trunk"]).kappa_deg)
    kappas = np.array(kappas)
    expected_k = _kappa_from_t(tx_true, ty_true, AZ6)
    assert np.max(np.abs(kappas - expected_k)) < 0.2  # PDF reports < 0.2 deg in its own simulation
    fit = fit_lean(kappas, AZ6, np.ones(6, bool))
    assert fit.valid
    assert fit.t_x == pytest.approx(tx_true, abs=0.004) and fit.t_y == pytest.approx(
        ty_true, abs=0.004
    )
    assert fit.lambda_deg == pytest.approx(lean_deg, abs=0.25)
    # Geographic mapping documented in lean.py: t_east = -t_y, t_north = -t_x
    assert -fit.t_y == pytest.approx(spec.t_east, abs=0.004)
    assert -fit.t_x == pytest.approx(spec.t_north, abs=0.004)
