"""Unit tests for dataset validation error classes (P1-T04)."""

from __future__ import annotations

import pandas as pd
import pytest

from treescreen.data.validate import validate_dataset


@pytest.mark.synthetic
def test_valid_synthetic_root_passes(tmp_synthetic_root) -> None:
    report = validate_dataset(tmp_synthetic_root)
    assert report.is_valid, f"Unexpected errors: {report.errors}"
    assert report.summary["data_provenance"] == "synthetic"


@pytest.mark.synthetic
def test_duplicate_tree_id_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "trees.csv"
    df = pd.read_csv(p)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("duplicate tree_id" in e for e in report.errors)


@pytest.mark.synthetic
def test_orphan_tomography_row_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "tomography.csv"
    df = pd.read_csv(p)
    df.loc[0, "tree_id"] = "NONEXISTENT_TREE"
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("orphan tree_id" in e for e in report.errors)


@pytest.mark.synthetic
@pytest.mark.parametrize("bad_p", [0.0, -0.1, 1.2])
def test_invalid_sampling_probability_fails(tmp_synthetic_root, bad_p: float) -> None:
    p = tmp_synthetic_root / "metadata" / "tomography.csv"
    df = pd.read_csv(p)
    df.loc[0, "sampling_probability"] = bad_p
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("sampling_probability" in e for e in report.errors)


@pytest.mark.synthetic
def test_derived_label_mismatch_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "tomography.csv"
    df = pd.read_csv(p)
    df.loc[0, "compromised_pct"] = 30.0
    df.loc[0, "y_30"] = 0  # inconsistent with >= 30.0
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("inconsistent with compromised_pct" in e for e in report.errors)


@pytest.mark.synthetic
def test_azimuth_out_of_range_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "views.csv"
    df = pd.read_csv(p)
    df.loc[0, "azimuth_deg"] = 360.0
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("azimuth_deg" in e for e in report.errors)


@pytest.mark.synthetic
def test_mixed_provenance_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "trees.csv"
    df = pd.read_csv(p)
    df.loc[0, "data_provenance"] = "real"
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("Mixed data_provenance" in e for e in report.errors)


@pytest.mark.synthetic
def test_path_escaping_data_root_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "views.csv"
    df = pd.read_csv(p)
    idx = df.index[df["view_available"] == True][0]  # noqa: E712
    df.loc[idx, "rgb_path"] = "../outside.png"
    df.to_csv(p, index=False)
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("escapes data root" in e for e in report.errors)


@pytest.mark.synthetic
def test_unreadable_corrupt_image_fails(tmp_synthetic_root) -> None:
    p = tmp_synthetic_root / "metadata" / "views.csv"
    df = pd.read_csv(p)
    idx = df.index[df["view_available"] == True][0]  # noqa: E712
    img_file = tmp_synthetic_root / str(df.loc[idx, "rgb_path"])
    img_file.write_bytes(b"not_an_image_at_all")
    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("Unreadable or corrupt" in e for e in report.errors)


@pytest.mark.synthetic
def test_duplicate_view_and_tomography_keys_fail(tmp_synthetic_root) -> None:
    vp = tmp_synthetic_root / "metadata" / "views.csv"
    vdf = pd.read_csv(vp)
    vdf = pd.concat([vdf, vdf.iloc[[0]]], ignore_index=True)
    vdf.to_csv(vp, index=False)

    tp = tmp_synthetic_root / "metadata" / "tomography.csv"
    tdf = pd.read_csv(tp)
    tdf = pd.concat([tdf, tdf.iloc[[0]]], ignore_index=True)
    tdf.to_csv(tp, index=False)

    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("duplicate view_id" in e for e in report.errors)
    assert any("duplicate (tree_id, session_id, view_slot)" in e for e in report.errors)
    assert any("tomography.csv: duplicate tree_id" in e for e in report.errors)


@pytest.mark.synthetic
def test_orphan_view_missing_rgb_and_bad_slot_fail(tmp_synthetic_root) -> None:
    vp = tmp_synthetic_root / "metadata" / "views.csv"
    vdf = pd.read_csv(vp)
    vdf.loc[0, "tree_id"] = "ORPHAN_TREE"
    vdf.loc[1, "view_slot"] = 99
    idx_avail = vdf.index[vdf["view_available"] == True][2]  # noqa: E712
    vdf.loc[idx_avail, "rgb_path"] = None
    vdf.to_csv(vp, index=False)

    report = validate_dataset(tmp_synthetic_root)
    assert report.has_errors
    assert any("views.csv: orphan tree_id" in e for e in report.errors)
    assert any("view_slot=99" in e for e in report.errors)
    assert any("requires non-null rgb_path" in e for e in report.errors)


@pytest.mark.synthetic
def test_azimuth_deviation_warning_and_raw_tomography_ignored(tmp_synthetic_root) -> None:
    # Putting an arbitrary file in raw/tomography must be ignored by validator (F5)
    (tmp_synthetic_root / "raw" / "tomography" / "unparsed_placeholder.bin").write_bytes(b"123")

    vp = tmp_synthetic_root / "metadata" / "views.csv"
    vdf = pd.read_csv(vp)
    vdf.loc[0, "azimuth_deg"] = 30.0  # nominal slot 0 is 0 deg -> 30 deg deviation > 15 deg tol
    vdf.to_csv(vp, index=False)
    # Update checksums for views.csv so checksum verification passes
    import hashlib

    cs_path = tmp_synthetic_root / "metadata" / "checksums.sha256"
    lines = cs_path.read_text(encoding="utf-8").splitlines()
    new_digest = hashlib.sha256(vp.read_bytes()).hexdigest()
    updated = [
        f"{new_digest}  metadata/views.csv" if ln.endswith("metadata/views.csv") else ln
        for ln in lines
    ]
    cs_path.write_text("\n".join(updated) + "\n", encoding="utf-8")

    report = validate_dataset(tmp_synthetic_root)
    assert report.is_valid, f"Unexpected errors: {report.errors}"
    assert any("deviates from nominal" in w for w in report.warnings)
