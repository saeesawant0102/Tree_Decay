"""Synthetic tests for the ArborSonic .f3d reader and time-of-flight features."""

from __future__ import annotations

import math
import zipfile

import numpy as np
import pytest

from treescreen.data.arborsonic import (
    layer_features,
    parse_project_xml,
    project_features,
    read_f3d,
    sensor_positions,
)


def ellipse(n=10, a=40.0, b=32.0):
    k = np.arange(n)
    return np.column_stack([a * np.cos(2 * np.pi * k / n), b * np.sin(2 * np.pi * k / n)])


def irregular_raw(p):
    """Raw data as ArborSonic stores it: distances from sensor 1, then from sensor m+1."""
    n = len(p)
    m = n // 2
    dist = lambda i, j: float(np.hypot(*(p[i] - p[j])))  # noqa: E731
    d1 = [dist(0, k) for k in range(1, n)]
    d2 = [dist(m, k) for k in range(1, n) if k != m]
    return d1 + d2 + [2.5, 1.5]


def pairwise(p):
    return np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1))


def travel_rows(p, t0, slow_core=None, v=1500.0, taps=3):
    """Rows of tap times (µs). Rays crossing a slow core of radius rc at speed vc are slower."""
    n = len(p)
    rows = []
    for s in range(n):
        for _ in range(taps):
            row = []
            for i in range(n):
                if i == s:
                    row.append(0)
                    continue
                d = float(np.hypot(*(p[s] - p[i])))
                t = d / v * 1e4
                if slow_core:
                    rc, vc = slow_core
                    # chord length of the segment inside the central disk
                    a, b = p[s], p[i]
                    ab = b - a
                    f = np.clip(-(a @ ab) / (ab @ ab), 0, 1)
                    h = float(np.hypot(*(a + f * ab)))
                    if h < rc:
                        chord = 2 * math.sqrt(rc * rc - h * h)
                        t += chord * (1 / vc - 1 / v) * 1e4
                row.append(int(round(t + t0)))
            rows.append(row)
    return rows


def test_irregular_geometry_recovers_shape():
    p = ellipse()
    rec = sensor_positions("Irregular", irregular_raw(p), len(p))
    assert rec is not None
    np.testing.assert_allclose(pairwise(rec), pairwise(p), atol=1e-6)


def test_circle_geometry():
    rec = sensor_positions("Circle", [143.0, 2.5, 1.5], 10)
    r = 143.0 / (2 * math.pi)
    np.testing.assert_allclose(np.hypot(rec[:, 0], rec[:, 1]), r)
    assert sensor_positions("Unknown", [1.0], 10) is None


def test_sound_trunk_has_no_slow_area():
    p = ellipse()
    f = layer_features(p, travel_rows(p, t0=27.5), t0=27.5)
    assert f["q10"] > 0.95 and f["fr07"] == 0.0
    assert f["fr70"] < 0.02


def test_slow_core_is_detected():
    p = ellipse()
    sound = layer_features(p, travel_rows(p, 27.5), 27.5)
    decayed = layer_features(p, travel_rows(p, 27.5, slow_core=(20.0, 400.0)), 27.5)
    assert decayed["longr"] < sound["longr"] - 0.2  # rays through the centre slow down
    assert decayed["fr70"] > sound["fr70"] + 0.1  # SIRT finds a low-velocity area
    assert decayed["shortr"] > 0.9  # neighbour rays stay outside the core


def test_bad_rows_are_ignored_and_too_few_rays_give_none():
    p = ellipse()
    rows = travel_rows(p, 27.5)
    rows.append([0, 0, 5])  # wrong length
    rows.append([0] * 10)  # several zeros: tapped sensor unknown
    assert layer_features(p, rows, 27.5) is not None
    assert layer_features(p, [], 27.5) is None


def _xml(p, rows, height=150, scheme="Irregular", raw=None, y_first=False):
    raw = raw if raw is not None else irregular_raw(p)
    v = "".join(f'<v t="d" v="{x}" />' for x in raw)
    tr = "".join('<a t="v">' + "".join(f'<v t="i" v="{t}" />' for t in r) + "</a>" for r in rows)
    coords = (
        f'<Y t="d" v="0" /><X t="d" v="0" /><Z t="d" v="{height}" />'
        if y_first
        else f'<X t="d" v="0" /><Y t="d" v="0" /><Z t="d" v="{height}" />'
    )
    return (
        f"<Plane_Center>{coords}</Plane_Center>"
        f'<SensorPos_SensorCount t="i" v="{len(p)}" />'
        f'<SensorPos_PositionScheme t="s" v="{scheme}" />'
        f'<SensorPos_RawData t="v">{v}</SensorPos_RawData><TimeRows t="a">{tr}</TimeRows>'
    )


def test_parse_plane_center_with_y_before_x():
    p = ellipse()
    xml = (
        "<o>"
        + _xml(p, travel_rows(p, 27.5), 50, scheme="Circle", raw=[128.0, 2.5], y_first=True)
        + '<Name t="s" v="LayerContent1" />'
        + '<MinT0 t="i" v="20" /><MaxT0 t="i" v="35" /></o>'
    )
    proj = parse_project_xml(xml)
    assert [la.height_cm for la in proj.layers] == [50.0]
    assert proj.layers[0].scheme == "Circle"


def test_parse_and_read_project(tmp_path):
    p = ellipse()
    xml = (
        "<o>"
        + _xml(p, travel_rows(p, 27.5), 50)
        + '<Name t="s" v="LayerContent1" />'
        + _xml(p, travel_rows(p, 27.5, slow_core=(15, 500)), 150)
        + '<Name t="s" v="LayerContent2" />'
        + '<MinT0 t="i" v="20" /><MaxT0 t="i" v="35" /></o>'
    )
    proj = parse_project_xml(xml)
    assert proj.t0_us == 27.5
    assert [layer.height_cm for layer in proj.layers] == [50.0, 150.0]
    assert proj.layers[0].n == 10 and len(proj.layers[0].rows) == 30
    path = tmp_path / "t.f3d"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.f3d", xml)
    feats = project_features(read_f3d(path))
    assert len(feats) == 2
    assert feats[1]["fr70"] > feats[0]["fr70"]
    assert feats[0]["perimeter_cm"] == pytest.approx(
        float(np.sum(np.hypot(*(p - np.roll(p, -1, axis=0)).T))), rel=1e-6
    )
