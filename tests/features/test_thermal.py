"""tau_v computation and calibration honesty (P2-T05, DR-32/DR-33)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from treescreen.data.loaders import ThermalFrame
from treescreen.features.config import ThermalConfig
from treescreen.features.thermal import compute_tau, frame_values, transfer_mask

pytestmark = pytest.mark.synthetic


def _trunk(h: int = 40, w: int = 30) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[5:35, 12:18] = True
    return m


def _frame(
    trunk: np.ndarray, bg: float, offset: float, *, temp: bool = False, shift: int = 0
) -> ThermalFrame:
    arr = np.full(trunk.shape, bg, dtype=np.float64)
    arr[np.roll(trunk, shift, axis=1)] += offset
    if temp:
        return ThermalFrame(
            raw=arr.astype(np.uint16), is_radiometric=True, temperature_c=arr, metadata={}
        )
    return ThermalFrame(
        raw=arr.astype(np.uint16), is_radiometric=None, temperature_c=None, metadata={}
    )


def test_tau_formula_relative_units() -> None:
    t = _trunk()
    res = compute_tau(t, _frame(t, 1000, 50), _frame(t, 1300, 170), ThermalConfig())
    assert res.thermal_valid and res.reason == "ok"
    assert res.tau == pytest.approx((170 - 0) - (50 - 0))  # (Ttr-Tref)_pm - (Ttr-Tref)_am
    assert res.tau_is_calibrated is False, "raw frames must never be reported as calibrated"


def test_tau_calibrated_only_when_both_frames_have_temperature() -> None:
    t = _trunk()
    both = compute_tau(
        t, _frame(t, 25, 1.5, temp=True), _frame(t, 30, 0.5, temp=True), ThermalConfig()
    )
    assert both.tau_is_calibrated and both.tau == pytest.approx(-1.0)
    one = compute_tau(t, _frame(t, 25, 1.5, temp=True), _frame(t, 30, 0.5), ThermalConfig())
    assert not one.tau_is_calibrated


def test_rgb_mask_is_transferred_to_lower_resolution_thermal_grid() -> None:
    rgb_trunk = np.zeros((80, 60), bool)
    rgb_trunk[10:70, 24:36] = True
    th = transfer_mask(rgb_trunk, (40, 30))
    assert th.shape == (40, 30) and th[20, 15] and not th[20, 2]
    res = compute_tau(rgb_trunk, _frame(th, 500, 10), _frame(th, 600, 40), ThermalConfig())
    assert res.tau == pytest.approx(30.0)


def test_invalid_cases() -> None:
    t = _trunk()
    f = _frame(t, 1000, 10)
    cfg = ThermalConfig()
    assert compute_tau(t, None, f, cfg).reason == "thermal_frame_missing"
    assert compute_tau(np.zeros_like(t), f, f, cfg).reason == "no_trunk_mask"
    assert (
        compute_tau(t, f, f, replace(cfg, include_tau=False)).reason
        == "tau_excluded_by_config_DR14"
    )
    tiny = np.zeros_like(t)
    tiny[10, 10] = True
    assert compute_tau(tiny, f, f, cfg).reason == "too_few_trunk_thermal_pixels"
    other = _frame(np.zeros((10, 10), bool), 1, 1)
    assert compute_tau(t, f, other, cfg).reason == "am_pm_shape_mismatch"
    for bad in (compute_tau(t, None, f, cfg),):
        assert math.isnan(bad.tau) and not bad.thermal_valid and not bad.tau_is_calibrated


def test_t_ref_none_uses_absolute_trunk_values() -> None:
    t = _trunk()
    res = compute_tau(
        t, _frame(t, 1000, 50), _frame(t, 1300, 170), ThermalConfig(t_ref_method="none")
    )
    assert res.tau == pytest.approx(1470 - 1050)


def test_phase_correlation_registration_tracks_shift_and_rejects_large_shift() -> None:
    rng = np.random.default_rng(0)
    t = _trunk(64, 64)
    base = rng.normal(1000, 40, size=t.shape)
    am_arr = base.copy()
    am_arr[t] += 200
    pm_arr = np.roll(base, 2, axis=1) + 100
    pm_arr[np.roll(t, 2, axis=1)] += 260
    am = ThermalFrame(raw=am_arr, is_radiometric=None, temperature_c=None, metadata={})
    pm = ThermalFrame(raw=pm_arr, is_radiometric=None, temperature_c=None, metadata={})
    cfg = ThermalConfig(registration="phase_correlation", max_registration_shift_px=4.0)
    res = compute_tau(t, am, pm, cfg)
    assert res.thermal_valid and res.registration_shift_px == pytest.approx(2.0, abs=0.3)
    assert res.tau == pytest.approx(60.0, abs=15.0)
    strict = compute_tau(t, am, pm, replace(cfg, max_registration_shift_px=0.5))
    assert strict.reason == "am_pm_registration_shift_too_large"


def test_colour_mapped_thermal_is_reduced_and_never_calibrated() -> None:
    rgb_like = np.zeros((4, 4, 3), np.uint8)
    frame = ThermalFrame(raw=rgb_like, is_radiometric=None, temperature_c=None, metadata={})
    vals, cal = frame_values(frame)
    assert vals.shape == (4, 4) and cal is False
