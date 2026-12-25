"""Tests for measuring ArborSonic 3D pictures, on drawn pictures (no real data)."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np
import pytest
from PIL import Image

from treescreen.data.tomogram_pictures import measure, picture_labels, ramp_position


def rgb_of(hue_deg: float, value: float = 1.0) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(hue_deg / 360.0, 1.0, value)
    return int(r * 255), int(g * 255), int(b * 255)


GREEN, DARK_GREEN, YELLOW = rgb_of(120), rgb_of(120, 0.45), rgb_of(55)
RED, BLUE = rgb_of(0), rgb_of(240)


def canvas(h: int = 600, w: int = 500) -> np.ndarray:
    img = np.full((h, w, 3), 255, np.uint8)
    for x in range(0, w, 25):  # grey grid and black text: must not count as tomogram
        cv2.line(img, (x, 0), (x, h - 1), (170, 170, 170), 1)
    cv2.putText(img, "150 cm", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return img


def slice_(img, centre, axes, colour, defect=None, defect_frac=0.0):
    """Filled ellipse; the left ``defect_frac`` of its width gets the defect colour."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(mask, centre, axes, 0, 0, 360, 1, -1)
    img[mask == 1] = colour
    if defect is not None:
        left = np.zeros_like(mask)
        left[:, : centre[0] - axes[0] + int(2 * axes[0] * defect_frac)] = 1
        img[(mask == 1) & (left == 1)] = defect
    cv2.circle(img, (centre[0] + axes[0], centre[1]), 4, (0, 0, 0), -1)  # sensor dot
    return mask


def share(mask, frac, centre, axes):
    left = np.zeros_like(mask)
    left[:, : centre[0] - axes[0] + int(2 * axes[0] * frac)] = 1
    return 100.0 * ((mask == 1) & (left == 1)).sum() / (mask == 1).sum()


def test_ramp_runs_from_green_to_light_blue():
    assert ramp_position([120, 60, 0, 360, 300, 240, 180]).tolist() == [
        0, 60, 120, 120, 180, 240, 300,
    ]  # fmt: skip


def test_two_separate_slices_bottom_first_and_defect_share():
    img = canvas()
    slice_(img, (250, 150), (180, 60), GREEN)  # upper slice, sound
    m = slice_(img, (250, 420), (180, 70), GREEN, defect=RED, defect_frac=0.4)
    low, high = measure(img, expected=2)
    assert low.bbox[1] > high.bbox[1]
    assert low.pct == pytest.approx(share(m, 0.4, (250, 420), (180, 70)), abs=1.5)
    assert high.pct == pytest.approx(0.0, abs=0.5)
    assert not low.split and not low.thin


def test_shaded_green_is_sound_and_yellow_counts_as_defect():
    img = canvas()
    m = slice_(img, (250, 300), (180, 80), DARK_GREEN, defect=YELLOW, defect_frac=0.25)
    (s,) = measure(img, expected=1)
    assert s.pct == pytest.approx(share(m, 0.25, (250, 300), (180, 80)), abs=1.5)


def test_touching_slices_are_split_at_the_narrowest_row():
    img = canvas()
    slice_(img, (250, 220), (170, 60), GREEN)
    slice_(img, (250, 335), (170, 60), BLUE)  # touches the slice above
    s = measure(img, expected=2)
    assert len(s) == 2 and all(x.split for x in s)
    assert s[0].pct > 90 and s[1].pct < 10  # bottom is blue (defect), top is green


def test_edge_on_slice_is_flagged_thin():
    img = canvas()
    slice_(img, (250, 120), (200, 12), GREEN)
    slice_(img, (250, 400), (180, 80), GREEN)
    low, high = measure(img, expected=2)
    assert high.thin and not low.thin


def test_picture_labels_maps_numbers_heights_and_reports_problems(tmp_path):
    img = canvas()
    slice_(img, (250, 150), (180, 60), GREEN, defect=BLUE, defect_frac=0.2)
    slice_(img, (250, 420), (180, 70), GREEN, defect=RED, defect_frac=0.5)
    Image.fromarray(img).save(tmp_path / "042.png")
    Image.fromarray(img).save(tmp_path / "043.png")
    lab, slices, problems = picture_labels(
        tmp_path,
        numbers={"010122a011": 42, "010122a012": 43, "010122a013": 44},
        heights={"010122a011": [150.0, 50.0], "010122a012": [50.0, 100.0, 150.0]},
    )
    assert lab.tree_id.tolist() == ["010122a011", "010122a012"]
    assert lab.picture_flags.tolist() == ["", "missing_slices"]  # 2 slices, 3 heights, ≥30 %
    row = lab.iloc[0]
    assert row.y30 == 1.0 and row.label_source == "picture"
    assert row.layers_height_m_pct.startswith("0.5m:") and " 1.5m:" in row.layers_height_m_pct
    assert slices[slices.tree_id == "010122a011"].height_cm.tolist() == [50.0, 150.0]
    assert problems == []  # 010122a013 has no picture: simply not labelled


def test_heights_drawn_without_tomogram(tmp_path):
    """Fewer slices than heights: label only if the shown slices already reach 30 %."""
    bad = canvas()
    slice_(bad, (250, 150), (180, 60), GREEN)
    slice_(bad, (250, 420), (180, 70), GREEN, defect=RED, defect_frac=0.5)
    Image.fromarray(bad).save(tmp_path / "001.png")
    ok = canvas()
    slice_(ok, (250, 150), (180, 60), GREEN)
    slice_(ok, (250, 420), (180, 70), GREEN, defect=RED, defect_frac=0.1)
    Image.fromarray(ok).save(tmp_path / "002.png")
    heights = {"t1": [50.0, 100.0, 150.0, 200.0], "t2": [50.0, 100.0, 150.0, 200.0]}
    lab, _, problems = picture_labels(tmp_path, {"t1": 1, "t2": 2}, heights)
    assert lab.tree_id.tolist() == ["t1"]
    assert lab.iloc[0].picture_flags == "missing_slices" and lab.iloc[0].y30 == 1.0
    assert lab.iloc[0].layers_height_m_pct.startswith("?m:")
    assert any(p.startswith("t2:") for p in problems)


def test_odd_outline_is_flagged_and_cannot_decide_alone(tmp_path):
    img = canvas()
    slice_(img, (250, 450), (180, 70), GREEN)  # bottom: sound, normal outline
    pts = np.array([[60, 120], [440, 120], [440, 160], [120, 160], [120, 260], [60, 260]])
    cv2.fillPoly(img, [pts], RED)  # upper: L-shaped, far from convex, all defect
    low, high = measure(img, expected=2)
    assert high.odd_shape and not low.odd_shape and high.pct > 90
    Image.fromarray(img).save(tmp_path / "007.png")
    lab, _, problems = picture_labels(tmp_path, {"t7": 7}, {"t7": [50.0, 150.0]})
    assert lab.empty and problems == ["t7: decision at 30 % rests on a thin or odd slice"]
