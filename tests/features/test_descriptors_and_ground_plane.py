"""Descriptors (a, kappa, geometry) and the DR-42 ground-plane annulus / s_v."""

from __future__ import annotations

import math

import numpy as np
import pytest

from treescreen.features.config import GroundPlaneConfig
from treescreen.features.descriptors import compute_a, trunk_geometry, trunk_kappa_deg
from treescreen.features.ground_plane import (
    METHOD_ELLIPSE,
    METHOD_GROUND,
    build_annulus,
    compute_s,
    ground_area_weights,
)
from treescreen.features.synthetic_scenes import (
    Camera,
    TreeSpec,
    _fill_convex_exact,
    render_view,
    true_s,
)

pytestmark = pytest.mark.synthetic


def _tilted_bar(
    angle_deg: float, h: int = 200, w: int = 120, length: float = 150, width: float = 14
) -> np.ndarray:
    """Exactly rasterised bar whose top leans toward image right by +angle."""
    a = math.radians(angle_deg)
    base = np.array([w / 2, h - 20.0])
    axis = np.array([math.sin(a), -math.cos(a)])  # up and to the right for a > 0
    perp = np.array([math.cos(a), math.sin(a)]) * width / 2
    top = base + axis * length
    m = np.zeros((h, w), bool)
    _fill_convex_exact(m, np.array([base - perp, base + perp, top + perp, top - perp]))
    return m


@pytest.mark.parametrize("angle", [-12.0, -3.0, 0.0, 5.0, 15.0])
def test_kappa_sign_and_value_on_tilted_bars(angle: float) -> None:
    assert trunk_kappa_deg(_tilted_bar(angle)) == pytest.approx(angle, abs=0.25)


def test_compute_a_and_empty_trunk() -> None:
    trunk = np.zeros((10, 10), bool)
    trunk[:, 4:6] = True
    cue = np.zeros_like(trunk)
    cue[2:7, 4] = True
    assert compute_a(trunk, cue) == pytest.approx(5 / 20)
    assert math.isnan(compute_a(np.zeros_like(trunk), cue))
    assert trunk_geometry(np.zeros_like(trunk)) is None


def test_trunk_geometry_bbox_base_and_width() -> None:
    m = np.zeros((50, 30), bool)
    m[10:40, 12:18] = True  # 6 px wide, rows 10..39
    g = trunk_geometry(m)
    assert g is not None
    assert g.bbox == (12.0, 10.0, 18.0, 40.0)  # half-open
    assert g.base_row == 39 and g.base_width_px == 6.0
    assert g.base_col == pytest.approx(14.5)
    assert g.kappa_deg == pytest.approx(0.0)
    assert g.side_border_fraction == 0.0 and g.elongation > 2


def test_ground_area_weights_follow_inverse_cube_and_vanish_above_horizon() -> None:
    w = ground_area_weights((20, 3), horizon_row=10.0)
    assert (w[:10] == 0).all()
    # pixel centres at v = r + 0.5 -> dv = r - 9.5
    assert w[12, 0] / w[15, 0] == pytest.approx((5.5 / 2.5) ** 3)


@pytest.fixture(scope="module")
def pit_views():
    spec = TreeSpec(radius_m=0.24, t_east=0.03, t_north=0.02, r_pit_m=0.55)
    cam = Camera()
    out = []
    for az in (0, 60, 120, 180, 240, 300):
        r = render_view(spec, float(az), 6.0, cam, np.random.default_rng(az))
        out.append((r, trunk_geometry(r["trunk"])))
    return spec, out


def test_ground_plane_s_recovers_true_sealing_ratio(pit_views) -> None:
    spec, views = pit_views
    cfg = GroundPlaneConfig()
    errs, errs_uncorrected = [], []
    for r, g in views:
        ann = build_annulus(r["trunk"], g, dbh_m=2 * spec.radius_m, distance_m=6.0, cfg=cfg)
        assert ann.method == METHOD_GROUND and ann.focal_px == pytest.approx(220.0, rel=0.05)
        errs.append(compute_s(r["sealed"], ann) - true_s(spec))
        ann.weights = ann.mask.astype(float)  # same annulus, no area correction
        errs_uncorrected.append(compute_s(r["sealed"], ann) - true_s(spec))
    assert np.mean(np.abs(errs)) < 0.03 and np.max(np.abs(errs)) < 0.06
    assert np.mean(np.abs(errs)) < np.mean(np.abs(errs_uncorrected)), "correction must reduce error"


def test_front_half_annulus_is_never_behind_trunk_axis(pit_views) -> None:
    spec, views = pit_views
    r, g = views[0]
    front = build_annulus(
        r["trunk"], g, dbh_m=2 * spec.radius_m, distance_m=6.0, cfg=GroundPlaneConfig()
    )
    full = build_annulus(
        r["trunk"],
        g,
        dbh_m=2 * spec.radius_m,
        distance_m=6.0,
        cfg=GroundPlaneConfig(front_half_only=False),
    )
    assert 0 < front.area_px < full.area_px
    rows = np.nonzero(front.mask)[0]
    assert rows.min() > g.base_row - 12  # front half sits at/below the trunk base region


def test_fallbacks_to_image_ellipse(pit_views) -> None:
    spec, views = pit_views
    r, g = views[0]
    cfg = GroundPlaneConfig()
    for kwargs, note in [
        ({"dbh_m": None, "distance_m": 6.0}, "missing_dbh_or_distance"),
        ({"dbh_m": 0.5, "distance_m": float("nan")}, "missing_dbh_or_distance"),
        ({"dbh_m": 0.5, "distance_m": 0.2}, "distance_not_greater_than_radius"),
    ]:
        ann = build_annulus(r["trunk"], g, cfg=cfg, **kwargs)
        assert ann.method == METHOD_ELLIPSE and ann.notes == [note]
        assert ann.area_px > 0 and not (ann.mask & r["trunk"]).any()
        assert 0.0 <= compute_s(r["sealed"], ann) <= 1.0


def test_compute_s_is_nan_for_empty_annulus(pit_views) -> None:
    _, views = pit_views
    r, g = views[0]
    ann = build_annulus(r["trunk"], g, dbh_m=0.48, distance_m=6.0, cfg=GroundPlaneConfig())
    ann.mask[:] = False
    assert math.isnan(compute_s(r["sealed"], ann))
