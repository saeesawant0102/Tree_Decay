"""Step 0 model interface, local CV loop and LabelMe outline conversion."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from treescreen.interfaces import (
    RandomScoreModel,
    TestData,
    TrainData,
    TreeModel,
    build_fold,
    check_scores,
    load_bundle,
    run_local_cv,
)
from treescreen.interfaces import formats as F
from treescreen.interfaces.masks import labelme_to_masks, read_mask, write_mask

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(FIXTURE)


def test_fold_has_no_test_labels_and_no_overlap(bundle) -> None:
    train, test = build_fold(bundle, 0, 1)
    assert not set(train.tree_ids) & set(test.tree_ids)
    assert not hasattr(test, "y") and not hasattr(test, "groups")
    assert set(train.y.index) == set(train.tree_ids) and set(train.y) <= {0, 1}
    assert set(train.inner_folds) == {0, 1}
    assert set(test.context.index) == set(test.tree_ids)
    assert set(test.feature_views.tree_id) == set(test.tree_ids)
    assert len(test.feature_views) == 6 * len(test.tree_ids)
    assert set(test.embeddings.tree_id) <= set(test.tree_ids)
    for df in (train.context, test.context, train.feature_views, test.embeddings):
        assert F.banned_columns(df.columns) == []
    assert train.cue_order == ("a", "beta", "lambda", "omega") and train.seed == 11
    with pytest.raises(KeyError):
        build_fold(bundle, 9, 0)


def test_random_model_follows_interface_and_cv_loop(bundle) -> None:
    assert isinstance(RandomScoreModel(), TreeModel)
    pred = run_local_cv(RandomScoreModel, bundle, run_id="t")
    assert F.validate_predictions(pred, bundle.folds) == []
    assert len(pred) == bundle.folds[bundle.folds.split == "test"].shape[0]
    again = run_local_cv(RandomScoreModel, bundle, run_id="t")
    pd.testing.assert_frame_equal(pred, again)


class _CovariateLogistic:
    """Example model written to the interface (no tuning; DBH filled by training median)."""

    model_id = "example_covariates"

    def fit(self, train: TrainData) -> _CovariateLogistic:
        self.fill_ = train.context["dbh_cm"].astype(float).median()
        x = self._x(train.context)
        self.lr_ = LogisticRegression().fit(x, train.y.loc[list(train.tree_ids)])
        return self

    def _x(self, ctx: pd.DataFrame) -> np.ndarray:
        dbh = ctx["dbh_cm"].astype(float).fillna(self.fill_)
        return np.column_stack([dbh, ctx["height_m"].astype(float), ctx["leaf_type"].eq("conifer")])

    def score(self, test: TestData) -> pd.Series:
        return pd.Series(
            self.lr_.predict_proba(self._x(test.context.loc[list(test.tree_ids)]))[:, 1],
            index=list(test.tree_ids),
        )


def test_example_model_learns_injected_fake_signal(bundle) -> None:
    pred = run_local_cv(_CovariateLogistic, bundle, run_id="t", repeats=[0])
    y = bundle.labels.set_index("tree_id").loc[pred.tree_id, "decayed"].astype(int)
    assert roc_auc_score(y, pred.score) > 0.6  # weak injected signal; software check only


def test_fresh_model_per_fold(bundle) -> None:
    seen: list[int] = []

    class Counter(RandomScoreModel):
        def fit(self, train):
            assert not hasattr(self, "_rng"), "factory must give a fresh model each fold"
            seen.append(train.outer_fold)
            return super().fit(train)

    run_local_cv(Counter, bundle, repeats=[0])
    assert seen == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "bad,match",
    [
        (lambda ids: [0.5] * len(ids), "pandas Series"),
        (lambda ids: pd.Series([0.5] * (len(ids) - 1), index=ids[:-1]), "exactly the test trees"),
        (lambda ids: pd.Series([np.nan] * len(ids), index=ids), "finite"),
        (lambda ids: pd.Series([0.1] * (len(ids) + 1), index=[*ids, ids[0]]), "duplicate"),
    ],
)
def test_check_scores_rejects_bad_output(bundle, bad, match) -> None:
    _, test = build_fold(bundle, 0, 0)
    with pytest.raises((TypeError, ValueError), match=match):
        check_scores(bad(list(test.tree_ids)), test)


def _labelme(h: int, w: int, shapes: list[dict]) -> dict:
    return {
        "version": "5.5.0",
        "imagePath": "x.jpg",
        "imageHeight": h,
        "imageWidth": w,
        "shapes": shapes,
        "imageData": None,
    }


def _poly(label: str, pts: list[list[float]], kind: str = "polygon") -> dict:
    return {"label": label, "points": pts, "shape_type": kind, "group_id": None, "flags": {}}


def test_labelme_trunk_minus_occluder_and_defect_inside() -> None:
    data = _labelme(
        40,
        30,
        [
            _poly("trunk", [[10, 0], [20, 0], [20, 39], [10, 39]]),
            _poly("occluder", [[0, 10], [29, 10], [29, 14], [0, 14]]),
            _poly("defect", [[5, 20], [25, 20], [25, 25], [5, 25]]),
            _poly("rope", [[1, 1], [2, 2], [3, 1]]),
            _poly("trunk", [[0, 0], [1, 1]], kind="line"),
        ],
    )
    out = labelme_to_masks(data)
    assert out.trunk.shape == (40, 30)
    assert out.trunk[30, 15] and not out.trunk[12, 15] and not out.trunk[30, 5]
    assert out.defect[22, 15] and not out.defect[22, 6], "defect must be clipped to the trunk"
    assert len(out.warnings) == 2
    with pytest.raises(ValueError, match="no 'trunk'"):
        labelme_to_masks(_labelme(10, 10, [_poly("defect", [[1, 1], [5, 1], [5, 5]])]))
    with pytest.raises(ValueError, match="imageHeight"):
        labelme_to_masks({"shapes": []})


def test_mask_png_round_trip(tmp_path: Path) -> None:
    m = np.zeros((7, 5), bool)
    m[2:5, 1:3] = True
    p = write_mask(tmp_path / "a" / "m.png", m)
    assert Image.open(p).mode == "L" and (read_mask(p) == m).all()
    with pytest.raises(ValueError):
        write_mask(tmp_path / "x.png", np.zeros((2, 2, 3)))


def test_outlines_cli(tmp_path: Path) -> None:
    outlines, root = tmp_path / "outlines", tmp_path / "root"
    (outlines / "FAKE001").mkdir(parents=True)
    (outlines / "FAKE002").mkdir(parents=True)
    root.mkdir()
    photo_dir = root / "raw" / "rgb" / "FAKE001" / "sess01"
    photo_dir.mkdir(parents=True)
    Image.new("RGB", (30, 40)).save(photo_dir / "FAKE001_sess01_s0.png")
    good = _labelme(
        40,
        30,
        [
            _poly("trunk", [[10, 0], [20, 0], [20, 39], [10, 39]]),
            _poly("defect", [[12, 5], [18, 5], [18, 9]]),
        ],
    )
    (outlines / "FAKE001" / "FAKE001_sess01_s0.json").write_text(json.dumps(good), encoding="utf-8")
    wrong_size = _labelme(20, 30, [_poly("trunk", [[1, 1], [9, 1], [9, 9]])])
    photo_dir2 = root / "raw" / "rgb" / "FAKE001" / "sess01"
    Image.new("RGB", (30, 40)).save(photo_dir2 / "FAKE001_sess01_s2.png")
    (outlines / "FAKE001" / "FAKE001_sess01_s2.json").write_text(
        json.dumps(wrong_size), encoding="utf-8"
    )
    (outlines / "FAKE002" / "OTHER_sess01_s0.json").write_text(json.dumps(good), encoding="utf-8")
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "17_outlines_to_masks.py"),
        "--outlines",
        str(outlines),
        "--root",
        str(root),
        "--annotator",
        "tester",
        "--provenance",
        "synthetic",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 1, r.stderr  # two bad files reported, the good one still converted
    assert "photo is (40, 30)" in r.stderr and "must be <view_id>.json" in r.stderr
    idx = F.read_csv(root / "masks.csv", F.MASKS)
    assert idx.view_id.tolist() == ["FAKE001_sess01_s0"] and idx.source.tolist() == [
        "manual:tester"
    ]
    assert F.validate_masks_index(idx, root=root) == []
    assert (root / "annotations/masks/FAKE001/FAKE001_sess01_s0_cue.png").exists()
    bad_name = subprocess.run(
        [*cmd[:-4], "--annotator", "bad name!", "--provenance", "synthetic"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_name.returncode == 2


def test_manual_masks_are_readable_by_phase2_manual_backend(tmp_path: Path) -> None:
    """Outline masks land where Phase 2's ManualMaskSegmenter (and IoU scoring) read them."""
    from treescreen.features.segmentation.manual import ManualMaskSegmenter

    seg = ManualMaskSegmenter(FIXTURE, "annotations/masks")
    m = seg.segment(np.zeros((24, 16, 3), np.uint8), tree_id="FAKE001", view_id="FAKE001_sess01_s0")
    assert m.trunk.any() and m.trunk.shape == (24, 16)


def test_fake_files_cli_refuses_non_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "keep.txt").write_text("x", encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "18_make_fake_files.py"),
            "--out",
            str(tmp_path / "x"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 2 and (tmp_path / "x" / "keep.txt").exists()
