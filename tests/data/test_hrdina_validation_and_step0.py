"""Synthetic tests for Hrdina tooling adaptations, Step 0 tables (T7/T8), and Step 0 review."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from tests.data.test_arborsonic import _xml as f3d_layer_xml
from tests.data.test_arborsonic import ellipse, travel_rows
from tests.data.test_hrdina import _write_xlsx, orbit_offsets
from tests.data.test_protocols import report as docx_report
from tests.data.test_protocols import write_docx
from tests.data.test_tomogram_pictures import BLUE, GREEN, RED, canvas, slice_

from treescreen.data.hrdina import (
    before_marking_photos,
    build_dataset,
    build_step0_tables,
    extract_scan_dbh,
)
from treescreen.data.preprocess import load_and_normalize_rgb
from treescreen.data.tomogram_pictures import picture_labels
from treescreen.interfaces import formats as F

pytestmark = pytest.mark.synthetic
REPO = Path(__file__).resolve().parents[2]


def _write_f3d(
    path: Path, height_cm: float, *, scheme: str = "Circle", circ: float = 157.08
) -> None:
    p = ellipse()
    raw = [circ, 2.5] if scheme == "Circle" else None
    xml = (
        "<o>"
        + f3d_layer_xml(
            p, travel_rows(p, 27.5), int(height_cm), scheme=scheme, raw=raw, y_first=True
        )
        + '<Name t="s" v="LayerContent1" />'
        + '<MinT0 t="i" v="20" /><MaxT0 t="i" v="35" /></o>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.f3d", xml)


def _make_step0_synthetic_inputs(tmp_path: Path):
    header = [
        "No.",
        "TreeID",
        "Genus",
        "Species",
        "TreeType",
        "Height",
        "Locality",
        "TomographLevels",
        "StemShape",
    ]
    rows = [
        ["1", "010122A901", "Picea", "abies", "coniferous", "22.5", "lanovy-park", "4", "regular"],
        [
            "2",
            "010122a902",
            "Picea",
            "abies",
            "coniferous",
            "20,0",
            "lanovy-park",
            "excluded",
            "excluded",
        ],
        ["3", "020122a903", "Quercus", "robur", "broadleaved", "", "Mastov", "4", "excluded"],
        [
            "4",
            "030122a904",
            "Acer",
            "platanoides",
            "broadleaved",
            "18.0",
            "Karlovy-Vary",
            "3",
            "regular",
        ],
        ["5", "040122a905", "Fagus", "sylvatica", "broadleaved", "24.0", "Hory", "3", "irregular"],
    ]
    xlsx = tmp_path / "Trees-info.xlsx"
    _write_xlsx(xlsx, [header] + rows)

    labels = pd.DataFrame(
        {
            "tree_id": [
                "010122a901",
                "010122a902",
                "020122a903",
                "030122a904",
                "040122a905",
                "hs1",
            ],
            "label_source": [
                "protocol",
                "protocol",
                "picture",
                "image_est",
                "uncertain",
                "protocol",
            ],
            "defect_max_pct": [30.0, 29.9, 45.0, 10.0, np.nan, 80.0],
            "y30": [1.0, 0.0, 1.0, 0.0, np.nan, 1.0],
            "layers_height_m_pct": [
                "1.5m:30.0",
                "1.5m:29.9",
                "1.5m:45.0",
                "1m:10.0",
                "",
                "1m:80.0",
            ],
        }
    )
    labels_csv = tmp_path / "labels_v3.csv"
    labels.to_csv(labels_csv, index=False)

    ppt = pd.DataFrame(
        {
            "tree_id": ["010122a901", "020122a903", "030122a904", "040122a905"],
            "n_pred": [50, 42, 60, 55],
        }
    )
    ppt_csv = tmp_path / "photos_per_tree.csv"
    ppt.to_csv(ppt_csv, index=False)

    tomo = tmp_path / "tomo" / "02-Tomography" / "01-Improved"
    _write_f3d(tomo / "Tomograf-lanovy-park" / "Tomograf-vysoky-okruh" / "010122A901.f3d", 150.0)
    _write_f3d(tomo / "Tomograf-lanovy-park" / "Tomograf-detsky-okruh" / "010122a902.f3d", 100.0)
    _write_f3d(tomo / "Tomograf-Mastov" / "020122a903.f3d", 150.0, scheme="Irregular")
    _write_f3d(tomo / "Naplavka" / "030122a904.f3d", 150.0)
    _write_f3d(tomo / "Tomograf-Hory" / "040122a905.f3d", 150.0)

    tomo_zip = tmp_path / "tomography_f3d.zip"
    with zipfile.ZipFile(tomo_zip, "w") as z:
        for f in sorted(tomo.rglob("*.f3d")):
            z.write(f, arcname=f.relative_to(tmp_path / "tomo").as_posix())

    return xlsx, labels_csv, ppt_csv, tmp_path / "tomo", tomo_zip


def test_before_marking_photos_matches_tree_and_folder_case(tmp_path: Path) -> None:
    folder = tmp_path / "01-Photo-iPhone12Pro" / "010122A901" / "010122A901_Pred"
    folder.mkdir(parents=True)
    image = folder / "IMG_2022_01_01-08_15_30_8590_FAKE.jpeg"
    image.write_bytes(b"fake image")

    assert before_marking_photos(tmp_path, "010122a901") == [image.resolve()]


def test_before_marking_photos_rejects_ambiguous_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "01-Photo-iPhone12Pro"
    base.mkdir()
    original_iterdir = Path.iterdir

    class FakeDirectory:
        def __init__(self, name: str) -> None:
            self.name = name

        def is_dir(self) -> bool:
            return True

    def ambiguous_entries(path: Path):
        if path == base:
            return iter([FakeDirectory("010122a901"), FakeDirectory("010122A901")])
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", ambiguous_entries)

    with pytest.raises(ValueError, match="Ambiguous photo directories"):
        before_marking_photos(tmp_path, "010122a901")


def test_path_safety_rejects_traversal(tmp_path: Path) -> None:
    (tmp_path / "01-Photo-iPhone12Pro").mkdir()
    with pytest.raises(ValueError, match="Unsafe or invalid tree_id"):
        before_marking_photos(tmp_path, "../secret")
    with pytest.raises(ValueError, match="Unsafe or invalid tree_id"):
        before_marking_photos(tmp_path, "010122a901/sub")

    r = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "14_detect_backpack.py"),
            "--src",
            str(tmp_path),
            "--out",
            str(tmp_path / "det.csv"),
            "--trees",
            "../secret",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # Either ultralytics missing (2) or unsafe tree_id error (non-zero)
    assert r.returncode != 0


def test_extract_scan_dbh_from_zip_and_dir(tmp_path: Path) -> None:
    _, _, _, tomo_dir, tomo_zip = _make_step0_synthetic_inputs(tmp_path)
    dbh_d, meta_d, grp_d = extract_scan_dbh(tomo_dir)
    dbh_z, meta_z, grp_z = extract_scan_dbh(tomo_zip)
    assert dbh_d == dbh_z
    assert grp_d == grp_z
    assert dbh_d["010122a901"] == pytest.approx(157.08 / math.pi, abs=0.02)
    assert meta_d["010122a901"]["scan_height_cm"] == 150.0
    assert meta_d["020122a903"]["scheme"] == "Irregular"
    assert grp_d["010122a901"] == "Tomograf-vysoky-okruh"


def test_build_step0_tables_inclusion_exclusion_and_no_leakage(tmp_path: Path) -> None:
    xlsx, labels_csv, ppt_csv, _, tomo_zip = _make_step0_synthetic_inputs(tmp_path)

    ctx, grp, lab, summary = build_step0_tables(
        xlsx, labels_csv, tomo_source=tomo_zip, photos_per_tree_csv=ppt_csv
    )
    assert len(ctx) == 5
    assert summary["n_labelled"] == 4 and summary["n_uncertain"] == 1 and summary["n_decayed"] == 2
    assert summary["excluded_counts"]["non_sheet_label_rows_ignored"] == 1
    assert summary["excluded_counts"]["no_pred_photos"] == 1
    assert summary["excluded_counts"]["stem_shape_excluded"] == 2
    assert summary["missingness_context"]["height_m"] == 1
    assert summary["missingness_context"]["dbh_cm"] == 0
    assert (
        grp.set_index("tree_id").loc["010122a901", "group_id"]
        == "lanovy-park_Tomograf-vysoky-okruh"
    )
    assert grp.set_index("tree_id").loc["020122a903", "group_id"] == "Mastov_020122"
    assert lab.set_index("tree_id").loc["040122a905", "label_status"] == "uncertain"
    assert pd.isna(lab.set_index("tree_id").loc["040122a905", "decayed"])
    # Cutoff >= 30.0 exact boundary: 30.0 -> 1, 29.9 -> 0
    assert lab.set_index("tree_id").loc["010122a901", "decayed"] == 1
    assert lab.set_index("tree_id").loc["010122a902", "decayed"] == 0

    ctx_p, grp_p, lab_p, sum_p = build_step0_tables(
        xlsx,
        labels_csv,
        tomo_source=tomo_zip,
        photos_per_tree_csv=ppt_csv,
        exclude_no_photos=True,
        exclude_stem_excluded=True,
    )
    assert len(ctx_p) == 3
    assert set(ctx_p["tree_id"]) == {"010122a901", "030122a904", "040122a905"}
    assert sum_p["n_uncertain"] == 1 and sum_p["n_labelled"] == 2


def test_build_step0_tables_fails_on_unresolved_rope_park_circuit(tmp_path: Path) -> None:
    xlsx, labels_csv, ppt_csv, _, _ = _make_step0_synthetic_inputs(tmp_path)
    with pytest.raises(ValueError, match="unresolved group_id"):
        build_step0_tables(xlsx, labels_csv, tomo_source=None, photos_per_tree_csv=ppt_csv)


def test_cli_19_build_step0_tables_reproducible(tmp_path: Path) -> None:
    xlsx, labels_csv, ppt_csv, _, tomo_zip = _make_step0_synthetic_inputs(tmp_path)
    out1, out2 = tmp_path / "run1", tmp_path / "run2"
    for out in (out1, out2):
        r = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "19_build_step0_tables.py"),
                "--trees-info",
                str(xlsx),
                "--labels",
                str(labels_csv),
                "--tomo",
                str(tomo_zip),
                "--photos-per-tree",
                str(ppt_csv),
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr

    for name in ("context.csv", "groups.csv", "labels.csv"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()


def test_script_16_source_precedence_and_uncertain(tmp_path: Path) -> None:
    """End-to-end synthetic check of scripts/16_tof_labels.py extract + label precedence."""
    tomo = tmp_path / "02-Tomography" / "01-Improved"
    # Build enough training + target trees across >= 6 distinct spatial blocks
    tree_specs = []
    for i in range(15):
        day = f"{(i % 7) + 1:02d}0122"
        tid = f"{day}a{900 + i:03d}"
        is_mastov = i >= 2
        folder = tomo / ("Tomograf-Mastov" if is_mastov else f"Tomograf-lanovy-park/Tomograf-c{i}")
        _write_f3d(folder / f"{tid}.f3d", 150.0, scheme="Irregular")
        tree_specs.append((i, tid, "Mastov" if is_mastov else "lanovy-park"))

    header = [
        "No.",
        "TreeID",
        "Genus",
        "Species",
        "TreeType",
        "Height",
        "Locality",
        "DecaySeveritySubjectivelyBasedOnTomo",
    ]
    sheet_rows = []
    for i, tid, loc in tree_specs:
        sev = "3" if i % 2 == 0 else "0"
        sheet_rows.append([str(i + 1), tid, "Picea", "abies", "coniferous", "20", loc, sev])
    xlsx = tmp_path / "Trees-info.xlsx"
    _write_xlsx(xlsx, [header] + sheet_rows)

    # Seed labels: first 8 protocol/image_est across >= 6 blocks, rest uncertain
    lab_rows = []
    for i, tid, _ in tree_specs:
        if i < 6:
            pct = 40.0 if i % 2 == 0 else 5.0
            lab_rows.append(
                {
                    "tree_id": tid,
                    "label_source": "protocol",
                    "defect_max_pct": pct,
                    "y30": float(i % 2 == 0),
                    "layers_height_m_pct": f"1.5m:{pct}",
                }
            )
        elif i < 8:
            pct = 45.0 if i % 2 == 0 else 4.0
            lab_rows.append(
                {
                    "tree_id": tid,
                    "label_source": "image_est",
                    "defect_max_pct": pct,
                    "y30": float(i % 2 == 0),
                    "layers_height_m_pct": f"1.5m:{pct}",
                }
            )
        else:
            lab_rows.append(
                {
                    "tree_id": tid,
                    "label_source": "uncertain",
                    "defect_max_pct": np.nan,
                    "y30": np.nan,
                    "layers_height_m_pct": "",
                }
            )
    lab_rows.append(
        {
            "tree_id": "hs1",
            "label_source": "protocol",
            "defect_max_pct": 90.0,
            "y30": 1.0,
            "layers_height_m_pct": "1.5m:90.0",
        }
    )
    labels_in = tmp_path / "labels_in.csv"
    pd.DataFrame(lab_rows).to_csv(labels_in, index=False)

    # Protocol report overrides one image_est tree (index 6)
    override_tid = tree_specs[6][1]
    img_est_tid = tree_specs[7][1]
    pic_tid = tree_specs[8][1]
    rep_dir = tmp_path / "reports"
    write_docx(
        rep_dir / "override.docx",
        docx_report(override_tid.upper(), override_tid.upper(), [("1,5 m", "150 cm", "12 %")]),
    )
    # Picture overrides one tof tree (index 8, No.=9), keeps image_est (index 7, No.=8) untouched
    pic_dir = tmp_path / "pics"
    pic_dir.mkdir()
    img = canvas()
    slice_(img, (250, 300), (180, 70), GREEN, defect=BLUE, defect_frac=0.5)
    Image.fromarray(img).save(pic_dir / "009.png")
    Image.fromarray(img).save(pic_dir / "008.png")

    layers_csv = tmp_path / "layers.csv"
    out_csv = tmp_path / "labels_out.csv"
    r1 = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "16_tof_labels.py"),
            "extract",
            "--tomography",
            str(tomo),
            "--out",
            str(layers_csv),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "16_tof_labels.py"),
            "label",
            "--layers",
            str(layers_csv),
            "--labels",
            str(labels_in),
            "--trees-info",
            str(xlsx),
            "--tomography",
            str(tomo),
            "--reports",
            str(rep_dir),
            "--pictures",
            str(pic_dir),
            "--repeats",
            "1",
            "--out",
            str(out_csv),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr
    out = pd.read_csv(out_csv).set_index("tree_id")
    assert "hs1" not in out.index
    assert out.loc[override_tid, "label_source"] == "protocol"  # protocol > image_est
    assert out.loc[img_est_tid, "label_source"] == "image_est"  # image_est > picture
    assert out.loc[pic_tid, "label_source"] == "picture"  # picture > tof_severity


def test_picture_errors_and_missing_heights(tmp_path: Path) -> None:
    img = canvas()
    slice_(img, (250, 300), (180, 70), RED)
    Image.fromarray(img).save(tmp_path / "001.png")
    lab, _, probs = picture_labels(tmp_path, {"t1": 1}, {"t1": []})
    assert lab.empty and probs == ["t1: picture 001.png but no scan heights"]

    # Too many slices or mismatched count with split
    img2 = canvas()
    slice_(img2, (250, 220), (170, 60), GREEN)
    slice_(img2, (250, 335), (170, 60), GREEN)
    Image.fromarray(img2).save(tmp_path / "002.png")
    lab2, _, probs2 = picture_labels(tmp_path, {"t2": 2}, {"t2": [50.0, 100.0, 150.0]})
    assert lab2.empty and "2 slices in 002.png, 3 heights" in probs2[0]


def test_build_dataset_reproducibility(tmp_path: Path) -> None:
    src = tmp_path / "AiDecayData"
    src.mkdir()
    _write_xlsx(
        src / "Trees-info.xlsx",
        [
            ["No.", "TreeID", "Genus", "Species", "TreeType", "Height", "Locality"],
            ["1", "010122a901", "Picea", "abies", "coniferous", "20.0", "lanovy-park"],
        ],
    )
    pdir = src / "01-Photo-iPhone12Pro" / "010122a901" / "010122a901_Pred"
    pdir.mkdir(parents=True)
    _, off = orbit_offsets(27, 3, 1)
    det = []
    for i, o in enumerate(off):
        name = f"IMG_2022_01_01-08_{15 + i // 30:02d}_{(2 * i) % 60:02d}_0000_{i:08X}.jpeg"
        Image.new("RGB", (8, 12), (90, 70, 50)).save(pdir / name)
        det.append({"tree_id": "010122a901", "photo": name, "offset": o})
    _write_f3d(
        src
        / "02-Tomography"
        / "01-Improved"
        / "Tomograf-lanovy-park"
        / "Tomograf-do"
        / "010122A901.f3d",
        150.0,
    )
    labels = pd.DataFrame(
        {
            "tree_id": ["010122a901"],
            "label_source": ["protocol"],
            "defect_max_pct": [35.0],
            "y30": [1.0],
            "layers_height_m_pct": ["1.5m:35.0"],
        }
    )
    labels.to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame(det).to_csv(tmp_path / "det.csv", index=False)

    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    build_dataset(src, tmp_path / "labels.csv", out1, detections_csv=tmp_path / "det.csv")
    build_dataset(src, tmp_path / "labels.csv", out2, detections_csv=tmp_path / "det.csv")
    for rel in (
        "metadata/trees.csv",
        "metadata/views.csv",
        "metadata/tomography.csv",
        "metadata/checksums.sha256",
    ):
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()


def test_step0_review_exif_and_documented_defects(tmp_path: Path) -> None:
    """Verify EXIF orientation parity and document Step 0 defects D1-D4 on synthetic inputs."""
    # 1. EXIF orientation 6 (90 CW): stored 40x30 -> transposed 30x40
    img_path = tmp_path / "root" / "raw" / "rgb" / "FAKE001" / "sess01" / "FAKE001_sess01_s0.jpg"
    img_path.parent.mkdir(parents=True)
    im = Image.new("RGB", (40, 30), (10, 20, 30))
    exif = im.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    im.save(img_path, exif=exif)
    arr = load_and_normalize_rgb(img_path)
    assert arr.shape[:2] == (40, 30)  # height=40, width=30 after EXIF transpose

    # Outline matching EXIF-transposed (40, 30) converts cleanly
    outlines = tmp_path / "outlines" / "FAKE001"
    outlines.mkdir(parents=True)
    lm = {
        "version": "5.5.0",
        "imagePath": "FAKE001_sess01_s0.jpg",
        "imageHeight": 40,
        "imageWidth": 30,
        "shapes": [
            {
                "label": "trunk",
                "points": [[5, 0], [25, 0], [25, 39], [5, 39]],
                "shape_type": "polygon",
            }
        ],
    }
    (outlines / "FAKE001_sess01_s0.json").write_text(json.dumps(lm), encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "17_outlines_to_masks.py"),
            "--outlines",
            str(tmp_path / "outlines"),
            "--root",
            str(tmp_path / "root"),
            "--annotator",
            "tanish",
            "--provenance",
            "synthetic",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr

    # 2. Defect D1 evidence: y_30 / defect_max_pct not in BANNED_INPUT_COLUMNS
    assert "y_30" not in F.BANNED_INPUT_COLUMNS
    assert "defect_max_pct" not in F.BANNED_INPUT_COLUMNS

    # 3. Defect D3 evidence: empty context passes validate_context
    empty_ctx = pd.DataFrame(columns=F.CONTEXT.column_names())
    assert F.validate_context(empty_ctx) == []

    # 4. Defect D4 evidence: non-numeric 'abc' in nullable int 'decayed' coerces to NA on read_csv
    bad_lab = tmp_path / "bad_labels.csv"
    bad_lab.write_text(
        "tree_id,label_status,decayed,threshold_pct,data_provenance\n"
        "FAKE001,uncertain,abc,30,synthetic\n",
        encoding="utf-8",
    )
    parsed = F.read_csv(bad_lab, F.LABELS)
    assert F.validate_labels(parsed) == []
