"""Unit tests for TreeDataset loaders and image preprocessing (P1-T05, P1-T06)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from treescreen.common.config import load_config
from treescreen.data.loaders import ThermalFrame, TreeDataset
from treescreen.data.preprocess import read_thermal_raw


@pytest.mark.synthetic
def test_loader_from_config_and_shapes(monkeypatch: pytest.MonkeyPatch, tmp_synthetic_root) -> None:
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_synthetic_root))
    cfg = load_config("configs/paths.yaml")
    ds = TreeDataset.from_config(cfg)

    assert len(ds.trees) == 12
    assert len(ds.labels) < len(ds.trees)  # unlabelled trees absent from labels
    assert ds.ratings is None

    # EXIF-rotated first available view (24x16 rotated 90 deg -> 24x16 -> (24, 16, 3))
    avail_mask = ds.views["view_available"].fillna(False).astype(bool)
    first_vid = str(ds.views.loc[avail_mask, "view_id"].iloc[0])
    rgb = ds.load_rgb(first_vid)
    assert rgb.dtype == np.uint8
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert rgb.shape[:2] == (24, 16)

    # Thermal load returns ThermalFrame with temperature_c=None (DR-32 pending)
    th_row = ds.views.loc[ds.views["thermal_am_path"].notna()].iloc[0]
    tf_am = ds.load_thermal(str(th_row["view_id"]), "am")
    tf_pm = ds.load_thermal(str(th_row["view_id"]), "pm")
    assert isinstance(tf_am, ThermalFrame)
    assert isinstance(tf_pm, ThermalFrame)
    assert tf_am.temperature_c is None
    assert tf_pm.temperature_c is None
    assert tf_am.is_radiometric is None

    # Unlabelled trees absent from .labels and nullable columns remain NA/NaN
    unlabelled_ids = set(ds.trees["tree_id"]) - set(ds.labels["tree_id"])
    assert len(unlabelled_ids) > 0
    assert ds.trees["latitude"].isna().all()
    assert pd.api.types.is_integer_dtype(ds.views["view_slot"].dtype)


@pytest.mark.synthetic
def test_loader_sorts_views_and_handles_tiff_thermal(tmp_synthetic_root, tmp_path) -> None:
    # Reverse rows in views.csv and confirm loader sorts by view_slot
    vp = tmp_synthetic_root / "metadata" / "views.csv"
    vdf = pd.read_csv(vp).iloc[::-1].reset_index(drop=True)
    vdf.to_csv(vp, index=False)

    ds = TreeDataset.from_root(tmp_synthetic_root)
    first_tree_sess = ds.views[
        (ds.views["tree_id"] == "SYN_0001") & (ds.views["session_id"] == "sess01")
    ]
    assert list(first_tree_sess["view_slot"]) == [0, 1, 2, 3, 4, 5]

    tiff_path = tmp_path / "thermal_raw.tiff"
    arr = np.arange(64, dtype=np.uint16).reshape(8, 8)
    tifffile.imwrite(tiff_path, arr)
    raw, meta = read_thermal_raw(tiff_path)
    assert raw.dtype == np.uint16
    assert raw.shape == (8, 8)
    assert meta["calibration_claimed"] is False

    with pytest.raises(ValueError, match="must be 'am' or 'pm'"):
        ds.load_thermal(str(ds.views["view_id"].iloc[0]), "noon")  # type: ignore[arg-type]


@pytest.mark.synthetic
def test_loader_missing_file_raises(tmp_synthetic_root) -> None:
    ds = TreeDataset.from_root(tmp_synthetic_root)
    unavail = ds.views.loc[ds.views["view_available"] == False].iloc[0]  # noqa: E712
    with pytest.raises(FileNotFoundError):
        ds.load_rgb(str(unavail["view_id"]))

    with pytest.raises(KeyError):
        ds.load_rgb("UNKNOWN_VIEW_ID")
