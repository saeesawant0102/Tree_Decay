"""Manual anchors, anchor thinning and the photo-check scripts (synthetic data only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from treescreen.data.hrdina import (
    NEAR_BAG_MIN_Y,
    ManualAnchors,
    assign_azimuths,
    build_dataset,
    pass_candidates,
    read_manual_anchors,
    select_views,
    thin_anchors,
)
from treescreen.data.validate import validate_dataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from test_hrdina import _write_xlsx, orbit_offsets  # noqa: E402


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


# --------------------------------------------------------------------- ring helpers --


def near_bag(n_per_ring: int, rings: int, direction: int, start_deg: float = 0.0):
    """Offsets of a bag lying north of the trunk, seen only while in front of the camera.

    Within 60 deg of north the bag is at the bottom of the photo; after a north pass it
    drifts RIGHT when the bearing increases (the opposite of a bag behind the trunk).
    """
    n = n_per_ring * rings + 1
    bearing = (start_deg + direction * 360.0 * np.arange(n) / n_per_ring) % 360.0
    rel = (bearing + 180.0) % 360.0 - 180.0  # -180..180, 0 = north
    off = np.where(np.abs(rel) <= 60.0, 0.45 * np.sin(np.radians(rel)), np.nan)
    near = np.isfinite(off)
    return bearing, off, near


def walk_around(
    steps_deg: np.ndarray,
    *,
    r_cam: float = 3.0,
    r_bag: float = 1.4,
    trunk_r: float = 0.3,
    cam_h: float = 1.5,
    hfov: float = 45.0,
    vfov: float = 70.0,
    pitch: float = 10.0,
    start_deg: float = 20.0,
):
    """Bag offsets and box heights seen by a camera walking round a trunk, aimed at it.

    Bag on the ground ``r_bag`` north of the trunk. Offset = horizontal angle from the trunk
    / ``hfov``; box_y from the depth of the bag (camera at ``cam_h``, tilted ``pitch`` deg
    down). With the defaults the box heights match the photos: about 0.95 at north, 0.6 at
    south, 0.7-0.8 at the sides. Hidden
    when outside the photo, below its bottom edge, or behind the trunk.
    """
    bearing = start_deg + np.concatenate([[0.0], np.cumsum(steps_deg)])
    th = np.radians(bearing)
    cam = np.stack([r_cam * np.sin(th), r_cam * np.cos(th)], axis=1)
    fwd = -cam / r_cam
    right = np.stack([fwd[:, 1], -fwd[:, 0]], axis=1)
    v = np.array([0.0, r_bag]) - cam
    depth = (v * fwd).sum(1)
    alpha = np.degrees(np.arctan2((v * right).sum(1), depth))
    off = alpha / hfov
    box_y = 0.5 + (np.degrees(np.arctan2(cam_h, depth)) - pitch) / vfov
    hidden = (np.abs(off) > 0.5) | (box_y > 1.0)
    hidden |= (depth > r_cam) & (np.abs(alpha) < np.degrees(np.arctan2(trunk_r, r_cam)))
    off = np.where(hidden, np.nan, off)
    return bearing % 360.0, off, np.where(hidden, np.nan, box_y)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_walk_with_changing_speed_and_hidden_passes(direction, seed):
    """Realistic geometry: north passes partly below the frame, south passes behind the
    trunk, walking speed varying 2x, 25 % missed detections."""
    rng = np.random.default_rng(seed)
    speed = np.interp(np.arange(100), [0, 40, 70, 99], [9.0, 7.0, 15.0, 12.0])
    truth, off, box_y = walk_around(direction * speed[:99])
    off[rng.random(off.size) < 0.25] = np.nan
    near = np.isfinite(box_y) & (box_y >= NEAR_BAG_MIN_Y)
    ra = assign_azimuths(off, near=near)
    assert ra.method == "backpack" and ra.direction == direction
    assert set(ra.anchor_kinds) == {"N", "S"}
    m = ra.ring == 0
    assert m.sum() >= 25
    err = np.abs((ra.azimuth_deg[m] - truth[m] + 180) % 360 - 180)
    assert err.max() < 30.0 and np.median(err) < 12.0
    assert all(p is not None for p in select_views(ra.azimuth_deg, ra.ring))


def test_crossings_are_interpolated_and_carry_their_sense():
    off = np.full(30, np.nan)
    off[[3, 7]] = [0.30, -0.10]  # hidden at the pass, crossing right to left
    off[[20, 21]] = [-0.05, 0.02]  # centred and crossing: one pass
    cands = pass_candidates(off, kind="S", center_tol=0.08, max_gap=10)
    assert [round(c.frame, 2) for c in cands] == [6.0, 20.71]
    assert [c.sense for c in cands] == [-1, 1]
    assert pass_candidates(off, kind="S", center_tol=0.08, max_gap=3)[0].frame == 20.0 + 5 / 7


def test_two_south_passes_without_the_north_between_make_one_turn():
    off = np.full(70, np.nan)
    off[[8, 10]] = [0.2, -0.2]  # south at 9, falling: clockwise
    off[[48, 50]] = [0.2, -0.2]  # south at 49 (north pass not seen)
    ra = assign_azimuths(off)
    assert ra.anchor_kinds == ["S", "S"] and ra.direction == 1
    assert (ra.ring[9:49] == 0).all() and ra.ring[8] == -1 and ra.ring[49] == -1
    assert ra.azimuth_deg[29] == pytest.approx(0.0)  # half way = north


def test_pass_against_the_walking_direction_is_ignored():
    off = np.full(80, np.nan)
    near = np.zeros(80, dtype=bool)
    for f in (5, 45):  # north crossings left to right: clockwise
        off[[f - 1, f + 1]] = [-0.2, 0.2]
        near[[f - 1, f + 1]] = True
    off[[24, 26]] = [0.2, -0.2]  # south, consistent
    off[[36, 38]] = [-0.2, 0.2]  # a 'south' crossing the wrong way: spurious
    ra = assign_azimuths(off, near=near)
    assert ra.direction == 1 and ra.anchor_kinds == ["N", "S", "N"]
    assert any("against the walking direction" in n for n in ra.notes)
    assert (ra.ring[5:45] == 0).all()
    assert ra.azimuth_deg[25] == pytest.approx(180.0)


def test_too_long_gap_breaks_the_chain():
    off = np.full(200, np.nan)
    off[[9, 11]] = [0.2, -0.2]
    off[[189, 191]] = [0.2, -0.2]  # 180 photos for one turn: not credible
    ra = assign_azimuths(off)
    assert (ra.ring == -1).all()
    assert any("too long" in n for n in ra.notes)


def test_thin_anchors_keeps_the_more_centred_of_a_close_pair():
    off = np.full(80, np.nan)
    off[[1, 22, 78]] = [0.05, 0.01, 0.02]
    assert thin_anchors([1, 22, 78], off, 25) == [22, 78]
    assert thin_anchors([1, 40, 78], off, 25) == [1, 40, 78]


def test_false_close_anchor_no_longer_makes_a_short_ring():
    _, off = orbit_offsets(40, 2, 1, start_deg=180.0)
    off[12] = 0.03  # a spurious centred detection 12 frames after the real anchor
    ra = assign_azimuths(off)
    assert 12 not in ra.anchors
    spacing = np.diff(ra.anchors)
    assert (spacing >= 25).all()
    assert ra.method == "backpack"


@pytest.mark.parametrize("direction", [1, -1])
def test_north_passes_of_a_bag_in_front_give_the_ring(direction):
    truth, off, near = near_bag(50, 2, direction)
    ra = assign_azimuths(off, near=near)
    assert ra.method == "backpack" and ra.anchors == [0, 50, 100]
    assert ra.anchor_kinds == ["N", "N", "N"]
    assert ra.direction == direction
    m = ra.ring >= 0
    err = np.abs((ra.azimuth_deg[m] - truth[m] + 180) % 360 - 180)
    assert err.max() < 1e-6
    assert all(p is not None for p in select_views(ra.azimuth_deg, ra.ring))


def test_bag_in_front_is_not_mistaken_for_a_south_pass():
    """Without the near flag a north pass looks like a south pass (the old error)."""
    truth, off, near = near_bag(50, 2, 1)
    wrong = assign_azimuths(off)
    right = assign_azimuths(off, near=near)
    assert wrong.anchor_kinds[0] == "S" and wrong.azimuth_deg[0] == pytest.approx(180.0)
    assert right.azimuth_deg[0] == pytest.approx(0.0)


def test_far_passes_still_used_when_there_are_no_north_anchors():
    _, off = orbit_offsets(27, 3, 1)
    ra = assign_azimuths(off, near=np.zeros(off.size, dtype=bool))
    assert ra.method == "backpack" and len(ra.anchors) >= 3 and ra.direction == 1
    assert set(ra.anchor_kinds) == {"S"}


@pytest.mark.parametrize("direction", [1, -1])
def test_manual_anchors_build_a_ring_without_detections(direction):
    off = np.full(70, np.nan)
    ra = assign_azimuths(off, manual=ManualAnchors([1, 64], direction))
    assert ra.method == "manual" and ra.direction == direction
    assert (ra.ring[1:64] == 0).all() and (ra.ring[64:] == -1).all() and ra.ring[0] == -1
    assert ra.azimuth_deg[1] == pytest.approx(0.0)
    quarter = 1 + round(63 / 4)
    expected = (direction * 360.0 * (quarter - 1) / 63) % 360
    assert ra.azimuth_deg[quarter] == pytest.approx(expected)
    assert all(p is not None for p in select_views(ra.azimuth_deg, ra.ring))


def test_manual_direction_falls_back_to_the_bag_in_front():
    _, off, near = near_bag(30, 2, -1)
    ra = assign_azimuths(off, near=near, manual=ManualAnchors([0, 30], 0))
    assert ra.direction == -1 and ra.method == "manual"
    ra2 = assign_azimuths(np.full(61, np.nan), manual=ManualAnchors([0, 30], 0))
    assert ra2.direction == 0 and "walking direction unclear" in ra2.notes


def test_manual_none_records_no_ring():
    _, off = orbit_offsets(30, 3, 1)
    ra = assign_azimuths(off, manual=ManualAnchors([], 0))
    assert (ra.ring == -1).all()
    assert any("manual review" in n for n in ra.notes)


def test_manual_short_ring_is_skipped():
    ra = assign_azimuths(np.full(60, np.nan), manual=ManualAnchors([1, 10, 50], 1))
    assert (ra.ring[10:50] == 0).all() and (ra.ring[1:10] == -1).all()
    assert any("shorter than" in n for n in ra.notes)


# ------------------------------------------------------------------ manual CSV reader --


def test_read_manual_anchors(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        "tree_id,north_frames,direction,reviewer,note\n"
        "010122A901,64;1,-1,tk,ok\n"
        "010122a902,none,,tk,bag never visible\n"
        "020122a903,,,,\n",
        encoding="utf-8",
    )
    m = read_manual_anchors(p)
    assert set(m) == {"010122a901", "010122a902"}
    assert m["010122a901"] == ManualAnchors([1, 64], -1, "ok")
    assert m["010122a902"].north_frames == []


@pytest.mark.parametrize(
    "row",
    [
        "x1,1;64,1",
        "010122a901,1;b,1",
        "010122a901,1;64,2",
        "010122a901,-1;64,1",
    ],
)
def test_read_manual_anchors_rejects_bad_rows(tmp_path, row):
    p = tmp_path / "m.csv"
    p.write_text(f"tree_id,north_frames,direction\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manual_anchors(p)


def test_read_manual_anchors_rejects_duplicates_and_missing_columns(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        "tree_id,north_frames,direction\n010122a901,1;40,1\n010122a901,1;40,1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="twice"):
        read_manual_anchors(p)
    p.write_text("tree_id,frames\n010122a901,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_manual_anchors(p)


# --------------------------------------------------------------- dataset end to end --


@pytest.fixture()
def two_tree_source(tmp_path):
    """Tree a901 has good detections; tree a902 has photos but no bag detections."""
    src = tmp_path / "AiDecayData"
    src.mkdir()
    header = ["No.", "TreeID", "Genus", "Species", "TreeType", "Height", "Locality"]
    rows = [
        ["1", "010122a901", "Picea", "abies", "coniferous", "20.0", "lanovy-park"],
        ["2", "010122a902", "Picea", "abies", "coniferous", "25.0", "lanovy-park"],
    ]
    _write_xlsx(src / "Trees-info.xlsx", [header] + rows)
    det = []
    _, off = orbit_offsets(27, 3, 1)
    for tid, offsets in (("010122a901", off), ("010122a902", np.full(70, np.nan))):
        pdir = src / "01-Photo-iPhone12Pro" / tid / f"{tid}_Pred"
        pdir.mkdir(parents=True)
        for i, o in enumerate(offsets):
            name = f"IMG_2022_01_01-08_{15 + i // 30:02d}_{(2 * i) % 60:02d}_0000_{i:08X}.jpeg"
            Image.new("RGB", (8, 12), (90, 70 + i % 50, 50)).save(pdir / name)
            det.append({"tree_id": tid, "photo": name, "offset": o})
    labels = pd.DataFrame(
        {
            "tree_id": ["010122a901", "010122a902"],
            "label_source": ["protocol", "picture"],
            "defect_max_pct": [35.0, 2.0],
            "y30": [1, 0],
            "layers_height_m_pct": ["1.5m:35.0", "1m:2.0"],
        }
    )
    labels.to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame(det).to_csv(tmp_path / "det.csv", index=False)
    return src, tmp_path / "labels.csv", tmp_path / "det.csv"


def test_build_with_manual_anchors_fills_the_missing_tree(two_tree_source, tmp_path):
    src, labels, det = two_tree_source
    manual = tmp_path / "manual.csv"
    manual.write_text("tree_id,north_frames,direction\n010122a902,1;64,1\n", encoding="utf-8")
    out = tmp_path / "root"
    rep = build_dataset(src, labels, out, detections_csv=det, manual_anchors_csv=manual)
    assert rep.trees_with_views == 2 and rep.views_available == 12
    assert validate_dataset(out).status == "VALID"
    views = pd.read_csv(out / "metadata" / "views.csv")
    flags = views.groupby("tree_id").image_quality_flag.first()
    assert flags["010122a901"] == "azimuth_from_backpack_ring0"
    assert flags["010122a902"] == "azimuth_from_manual_ring0"


def test_select_views_skips_excluded_photos():
    _, off = orbit_offsets(27, 3, 1)
    ra = assign_azimuths(off)
    picks = select_views(ra.azimuth_deg, ra.ring)
    again = select_views(ra.azimuth_deg, ra.ring, exclude={picks[0]})
    assert again[0] is not None and again[0] != picks[0] and again[1:] == picks[1:]


def test_build_excludes_photos_and_trees_sharing_a_photo_set(two_tree_source, tmp_path):
    src, labels, det = two_tree_source
    first = build_dataset(src, labels, tmp_path / "a", detections_csv=det)
    v = pd.read_csv(tmp_path / "a" / "metadata" / "views.csv", dtype=str)
    slot0 = v[(v.tree_id == "010122a901") & (v.view_slot == "0")].capture_timestamp_rgb.iloc[0]
    photos = sorted((src / "01-Photo-iPhone12Pro" / "010122a901" / "010122a901_Pred").iterdir())
    prefix = f"IMG_2022_01_01-08_{slot0[14:16]}_{slot0[17:19]}_"
    name = next(p.name for p in photos if p.name.startswith(prefix))
    ex = tmp_path / "exclude.csv"
    pd.DataFrame({"tree_id": ["010122a901"], "photo": [name], "reason": ["id sheet"]}).to_csv(
        ex, index=False
    )
    build_dataset(src, labels, tmp_path / "b", detections_csv=det, exclude_photos_csv=ex)
    v2 = pd.read_csv(tmp_path / "b" / "metadata" / "views.csv", dtype=str)
    assert first.trees_with_views == 1
    new0 = v2[(v2.tree_id == "010122a901") & (v2.view_slot == "0")]
    assert new0.view_available.iloc[0] == "True" and new0.capture_timestamp_rgb.iloc[0] != slot0

    # a second tree whose photo folder is a copy of the first one's: neither gets views
    pred = src / "01-Photo-iPhone12Pro"
    shutil.rmtree(pred / "010122a902" / "010122a902_Pred")
    shutil.copytree(
        pred / "010122a901" / "010122a901_Pred", pred / "010122a902" / "010122a902_Pred"
    )
    rep = build_dataset(src, labels, tmp_path / "c", detections_csv=det)
    v3 = pd.read_csv(tmp_path / "c" / "metadata" / "views.csv")
    assert rep.trees_with_views == 0
    assert set(v3.unusable_reason) == {"photos_shared_with_another_tree"}


def test_review_and_pack_scripts(two_tree_source, tmp_path):
    src, labels, det = two_tree_source
    review = tmp_path / "review"
    r = _run(
        "20_photo_review_sheets.py",
        "anchors",
        "--src",
        str(src),
        "--detections",
        str(det),
        "--out",
        str(review),
    )
    assert r.returncode == 0, r.stderr
    template = pd.read_csv(review / "manual_anchors_template.csv", dtype=str)
    assert list(template.tree_id) == ["010122a902"]
    assert (review / "010122a902_frames.jpg").exists()
    assert not (review / "010122a901_frames.jpg").exists()

    r = _run(
        "20_photo_review_sheets.py",
        "anchors",
        "--src",
        str(src),
        "--detections",
        str(det),
        "--out",
        str(tmp_path / "review_min"),
        "--min-detections",
        "5",
    )
    assert r.returncode == 0, r.stderr
    t2 = pd.read_csv(tmp_path / "review_min" / "manual_anchors_template.csv", dtype=str)
    assert list(t2.tree_id) == ["010122a902"] and "no sheet drawn" in t2.note[0]
    assert not list((tmp_path / "review_min").glob("*_frames.jpg"))

    filled = template.assign(north_frames="1;64", direction="1")
    filled.to_csv(tmp_path / "manual.csv", index=False)
    out = tmp_path / "root"
    r = _run(
        "15_ingest_hrdina.py",
        "--src",
        str(src),
        "--labels",
        str(labels),
        "--detections",
        str(det),
        "--manual-anchors",
        str(tmp_path / "manual.csv"),
        "--out",
        str(out),
    )
    assert r.returncode in (0, 1), r.stderr
    summary = json.loads(r.stdout)
    assert summary["views_by_azimuth_source"] == {
        "azimuth_from_backpack_ring0": 6,
        "azimuth_from_manual_ring0": 6,
    }

    r = _run(
        "20_photo_review_sheets.py",
        "views",
        "--root",
        str(out),
        "--out",
        str(tmp_path / "qc"),
        "--sample",
        "1",
    )
    assert r.returncode == 0, r.stderr
    assert len(list((tmp_path / "qc").glob("*_views.jpg"))) == 1

    trees = tmp_path / "trees.csv"
    trees.write_text("tree_id\n010122a901\n010122a902\n", encoding="utf-8")
    r = _run(
        "21_outline_pack.py",
        "--root",
        str(out),
        "--trees",
        str(trees),
        "--out",
        str(tmp_path / "pack"),
    )
    assert r.returncode == 0, r.stderr
    pack = pd.read_csv(tmp_path / "pack" / "pack.csv")
    assert len(pack) == 6 and set(pack.view_slot) == {0, 2, 4}
    assert all((tmp_path / "pack" / f).exists() for f in pack.file)

    r = _run("22_dataset_counts.py", "--root", str(out))
    assert r.returncode == 0, r.stderr
    c = json.loads(r.stdout)
    assert c["trees_with_6_views"] == 2 and c["usable_decayed"] == 1
    assert c["labelled_without_3_views"] == 0 and c["labelled_without_3_views_by_site"] == {}
    assert "010122a90" not in r.stdout  # counts only, no tree IDs
