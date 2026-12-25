"""Tests for the AiDecayData adapter, using a tiny fake source folder (no real data)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from treescreen.data.hrdina import (
    assign_azimuths,
    build_dataset,
    find_anchors,
    photo_timestamp,
    read_xlsx_sheet,
    select_views,
    walking_direction,
)
from treescreen.data.validate import validate_dataset


def orbit_offsets(n_per_ring: int, rings: int, direction: int, start_deg: float = 150.0):
    """Backpack offset seen while walking around a tree; NaN when out of view."""
    bearings = (start_deg + direction * 360.0 * np.arange(n_per_ring * rings) / n_per_ring) % 360
    delta = np.radians(bearings - 180.0)
    off = -0.45 * np.sin(delta)
    off[np.cos(delta) < np.cos(np.radians(40))] = np.nan  # bag hidden / out of frame
    return bearings, off


@pytest.mark.parametrize("direction", [1, -1])
def test_azimuths_follow_the_orbit(direction):
    true_az, off = orbit_offsets(27, 3, direction)
    ra = assign_azimuths(off)
    assert ra.direction == direction
    assert len(ra.anchors) == 3
    inside = ra.ring >= 0
    err = np.abs((ra.azimuth_deg[inside] - true_az[inside] + 180) % 360 - 180)
    assert err.max() < 8.0  # within half the photo spacing plus anchor jitter


def test_views_land_on_slots_within_tolerance():
    _, off = orbit_offsets(27, 3, 1)
    ra = assign_azimuths(off)
    picks = select_views(ra.azimuth_deg, ra.ring, ring_index=0)
    assert all(p is not None for p in picks)
    for slot, idx in zip((0, 60, 120, 180, 240, 300), picks, strict=True):
        assert abs((ra.azimuth_deg[idx] - slot + 180) % 360 - 180) <= 15
        assert ra.ring[idx] == 0


def test_no_ring_without_two_anchors():
    off = np.full(30, np.nan)
    off[5] = 0.01
    ra = assign_azimuths(off)
    assert ra.anchors == [5] and (ra.ring == -1).all() and np.isnan(ra.azimuth_deg).all()
    assert select_views(ra.azimuth_deg, ra.ring) == [None] * 6


def test_anchor_runs_merge_and_direction_vote():
    off = np.array([np.nan, 0.05, 0.01, 0.04, -0.1, -0.2] + [np.nan] * 10 + [0.0, -0.1])
    assert find_anchors(off, min_separation=10) == [2, 16]
    assert walking_direction(off, [2, 16]) == 1


def test_photo_timestamp():
    t = photo_timestamp("IMG_2022_01_01-08_15_30_8590_E313E0B1.jpeg")
    assert (t.hour, t.minute, t.second) == (8, 15, 30)
    assert photo_timestamp("random.jpg") is None


# ----------------------------------------------------------------- end-to-end fixture --


def _write_xlsx(path: Path, rows: list[list[str]]) -> None:
    """Minimal workbook with inline strings (enough for read_xlsx_sheet)."""

    def col(i):
        s = ""
        i += 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        return s

    cells = "".join(
        f'<row r="{ri + 1}">'
        + "".join(
            f'<c r="{col(ci)}{ri + 1}" t="inlineStr"><is><t>{v}</t></is></c>'
            for ci, v in enumerate(row)
        )
        + "</row>"
        for ri, row in enumerate(rows)
    )
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            f'<sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            "</Relationships>",
        )
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{main}"><sheetData>{cells}</sheetData></worksheet>',
        )


@pytest.fixture()
def fake_source(tmp_path):
    src = tmp_path / "AiDecayData"
    header = ["No.", "TreeID", "Genus", "Species", "TreeType", "Height", "Locality"]
    trees = [
        ["1", "010122a901", "Picea", "abies", "coniferous", "20.0", "lanovy-park"],
        ["2", "010122a902", "Picea", "abies", "coniferous", "25.0", "lanovy-park"],
        ["3", "020122a903", "Aesculus", "hippocastanum", "broadleaved", "15.0", "Mastov"],
    ]
    _write_xlsx_dir = src
    _write_xlsx_dir.mkdir()
    _write_xlsx(src / "Trees-info.xlsx", [header] + trees)
    # photos + detections for the first tree only
    tid = "010122a901"
    pdir = src / "01-Photo-iPhone12Pro" / tid / f"{tid}_Pred"
    pdir.mkdir(parents=True)
    _, off = orbit_offsets(27, 3, 1)
    det = []
    for i, o in enumerate(off):
        name = f"IMG_2022_01_01-08_{15 + i // 30:02d}_{(2 * i) % 60:02d}_0000_{i:08X}.jpeg"
        Image.new("RGB", (8, 12), (90, 70, 50)).save(pdir / name)
        det.append({"tree_id": tid, "photo": name, "offset": o})
    (src / "01-Photo-iPhone12Pro" / "010122a902" / "010122a902_Pred").mkdir(parents=True)
    tomo = src / "02-Tomography" / "01-Improved" / "Tomograf-lanovy-park" / "Tomograf-vysoky-okruh"
    tomo.mkdir(parents=True)
    (tomo / "010122A901.f3d").write_bytes(b"x")
    labels = pd.DataFrame(
        {
            "tree_id": ["010122a901", "010122a902", "020122a903", "hs1"],
            "label_source": ["protocol", "image_est", "protocol", "image_est"],
            "defect_max_pct": [35.0, 2.0, 70.0, 3.0],
            "y30": [1, 0, 1, 0],
            "layers_height_m_pct": ["1.5m:35.0 0.5m:10.0", "1m:2.0", "1.5m:69.0 0.5m:70.0", ""],
            "pred_photos": [81, 0, 0, None],
        }
    )
    labels.to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame(det).to_csv(tmp_path / "det.csv", index=False)
    return src, tmp_path / "labels.csv", tmp_path / "det.csv"


def test_xlsx_reader(fake_source):
    df = read_xlsx_sheet(fake_source[0] / "Trees-info.xlsx")
    assert list(df["TreeID"]) == ["010122a901", "010122a902", "020122a903"]


def test_build_dataset_validates(fake_source, tmp_path):
    src, labels, det = fake_source
    out = tmp_path / "root"
    rep = build_dataset(src, labels, out, detections_csv=det)
    assert rep.trees == 3 and rep.tomographed == 3
    assert rep.trees_with_views == 1 and rep.views_available == 6
    assert rep.skipped_labels == ["hs1"]
    report = validate_dataset(out)
    assert report.status == "VALID", report.errors

    trees = pd.read_csv(out / "metadata" / "trees.csv")
    assert trees.set_index("tree_id").loc["010122a901", "street_block_id"] == (
        "lanovy-park:Tomograf-vysoky-okruh"
    )
    assert trees.set_index("tree_id").loc["020122a903", "street_block_id"] == "Mastov:020122"
    tomo = pd.read_csv(out / "metadata" / "tomography.csv").set_index("tree_id")
    assert tomo.loc["010122a901", "y_30"] == 1 and tomo.loc["010122a902", "y_30"] == 0
    views = pd.read_csv(out / "metadata" / "views.csv")
    avail = views[views.view_available]
    assert set(avail.tree_id) == {"010122a901"}
    assert all((out / p).exists() for p in avail.rgb_path)
    assert set(views[~views.view_available].unusable_reason) == {"no_photos"}


def test_label_near_dbh(fake_source, tmp_path):
    src, labels, det = fake_source
    out = tmp_path / "root2"
    build_dataset(src, labels, out, detections_csv=det, label_aggregation="near_1.3m")
    tomo = pd.read_csv(out / "metadata" / "tomography.csv").set_index("tree_id")
    assert tomo.loc["010122a901", "compromised_pct"] == 35.0
    assert tomo.loc["020122a903", "compromised_pct"] == 69.0


def test_refuses_nonempty_output(fake_source, tmp_path):
    src, labels, _ = fake_source
    out = tmp_path / "busy"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(FileExistsError):
        build_dataset(src, labels, out)
