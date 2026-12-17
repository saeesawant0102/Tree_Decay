"""V4 cue repeatability and V5 embeddings + baseline B3."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from treescreen.baselines import B3EmbeddingCovariates
from treescreen.features.cue_repeatability import cue_repeatability, icc1, tree_level_cues
from treescreen.features.embeddings import (
    FILL_RGB,
    EmbeddingExtractor,
    ViewItem,
    normalise,
    trunk_crop,
    write_embeddings,
)
from treescreen.interfaces import TreeModel, build_fold, load_bundle, run_local_cv
from treescreen.interfaces import formats as F

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


# ---------------------------------------------------------------- V4
def test_icc_extremes_and_known_value() -> None:
    same = np.repeat(np.arange(10.0)[:, None], 3, axis=1)
    icc, wsd, bsd = icc1(same)
    assert icc == pytest.approx(1.0) and wsd == 0 and bsd > 0
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(400, 3))
    assert abs(icc1(noise)[0]) < 0.1
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])  # hand-computed: MSB=13/2*... see below
    tm, g = x.mean(1), x.mean()
    msb = 2 * ((tm - g) ** 2).sum() / 2
    msw = ((x - tm[:, None]) ** 2).sum() / 3
    assert icc1(x)[0] == pytest.approx((msb - msw) / (msb + msw))
    assert math.isnan(icc1(np.ones((1, 3)))[0])


def test_tree_level_cues_weighting() -> None:
    fv = pd.DataFrame(
        {"tree_id": ["t", "t", "t"], "cue_a": [0.1, 0.3, np.nan], "q_a": [1.0, 3.0, 0.0]}
    )
    assert tree_level_cues(fv, ("a",)).loc[0, "a"] == pytest.approx(0.25)


def test_cue_repeatability_on_fake_draws(tmp_path: Path) -> None:
    b = load_bundle(FIXTURE)
    rng = np.random.default_rng(1)
    draws = {}
    for k in range(3):
        fv = b.feature_views.copy()
        for c in ("a", "beta", "omega"):
            fv[f"cue_{c}"] = fv[f"cue_{c}"] + np.where(
                fv[f"cue_{c}"].notna(), rng.normal(0, 0.01, len(fv)), 0
            )
        draws[f"ring{k}"] = fv
    rep = cue_repeatability(draws, F.CUE_SETS["park_rgb_v1"]).set_index("cue")
    assert rep.loc["lambda", "icc1"] == pytest.approx(1.0)  # untouched cue
    assert 0 < rep.loc["omega", "icc1"] < 1 and rep.loc["omega", "n_draws"] == 3
    with pytest.raises(ValueError):
        cue_repeatability({"one": b.feature_views}, ("a",))


def test_cue_repeatability_cli(tmp_path: Path) -> None:
    import subprocess
    import sys

    d1 = Path(shutil.copytree(FIXTURE / "features", tmp_path / "r0"))
    d2 = Path(shutil.copytree(FIXTURE / "features", tmp_path / "r1"))
    out = tmp_path / "rep.csv"
    script = Path(__file__).resolve().parents[2] / "scripts" / "21_cue_repeatability.py"
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--draw",
            f"ring0={d1}",
            "--draw",
            f"ring1={d2}",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert (pd.read_csv(out)["icc1"].round(6) == 1.0).all()
    bad = subprocess.run(
        [sys.executable, str(script), "--draw", f"ring0={d1}", "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2


# ---------------------------------------------------------------- V5
def test_trunk_crop_masks_background_and_keeps_aspect() -> None:
    rgb = np.zeros((100, 80, 3), np.uint8)
    rgb[:] = (10, 200, 30)  # green background (would be a site cue)
    trunk = np.zeros((100, 80), bool)
    trunk[10:90, 35:45] = True
    rgb[trunk] = (120, 80, 40)
    crop = trunk_crop(rgb, trunk, size=64)
    assert crop.shape == (64, 64, 3) and crop.dtype == np.uint8
    assert tuple(crop[2, 2]) == FILL_RGB and tuple(crop[32, 32]) == (120, 80, 40)
    assert not ((crop == (10, 200, 30)).all(axis=2)).any(), "background must be painted over"
    with pytest.raises(ValueError):
        trunk_crop(rgb, np.zeros_like(trunk))
    with pytest.raises(ValueError):
        trunk_crop(rgb, trunk[:50])
    assert normalise([crop, crop]).shape == (2, 3, 64, 64)


class MeanStd:
    name, dim = "meanstd", 6

    def __init__(self) -> None:
        self.seen = 0

    def __call__(self, b: np.ndarray) -> np.ndarray:
        self.seen += len(b)
        return np.concatenate([b.mean(axis=(2, 3)), b.std(axis=(2, 3))], axis=1)


def _items(n: int) -> list[ViewItem]:
    out = []
    for i in range(n):
        rgb = np.full((60, 40, 3), 20 * i, np.uint8)
        trunk = np.zeros((60, 40), bool)
        if i != 3:  # view 3 has an empty mask
            trunk[5:55, 15:25] = True
        out.append(
            ViewItem(f"T{i // 2}", f"T{i // 2}_s{i % 2}", i % 2, lambda r=rgb, t=trunk: (r, t))
        )
    return out


def test_extractor_batches_caches_and_validates(tmp_path: Path) -> None:
    bb = MeanStd()
    ex = EmbeddingExtractor(bb, cache_dir=tmp_path / "cache", batch_size=2, size=28)
    df = ex.extract(_items(5), "synthetic")
    assert len(df) == 4 and ex.stats.computed == 4 and ex.stats.skipped == 1 and bb.seen == 4
    man = ex.manifest("synthetic", "none")
    assert F.validate_embeddings(df, man) == []
    write_embeddings(tmp_path / "emb", df, man)
    bb2 = MeanStd()
    ex2 = EmbeddingExtractor(bb2, cache_dir=tmp_path / "cache", batch_size=2, size=28)
    df2 = ex2.extract(_items(5), "synthetic")
    assert bb2.seen == 0 and ex2.stats.cached == 4
    pd.testing.assert_frame_equal(df, df2)

    class Broken(MeanStd):
        def __call__(self, b):
            return np.zeros((len(b), 2))

    with pytest.raises(ValueError, match="backbone returned"):
        EmbeddingExtractor(Broken(), batch_size=2, size=28).extract(_items(2), "synthetic")


def test_b3_follows_interface_and_learns_fake_signal() -> None:
    b = load_bundle(FIXTURE)
    assert isinstance(B3EmbeddingCovariates(), TreeModel)
    pred = run_local_cv(B3EmbeddingCovariates, b, run_id="t")
    assert F.validate_predictions(pred, b.folds) == []
    y = b.labels.set_index("tree_id").loc[pred.tree_id, "decayed"].astype(int).to_numpy()
    assert roc_auc_score(y, pred.score) > 0.6  # weak injected signal; software check only


def test_b3_fit_ignores_test_trees_and_handles_missing_embeddings() -> None:
    b = load_bundle(FIXTURE)
    train, test = build_fold(b, 0, 0)
    m1 = B3EmbeddingCovariates().fit(train)
    b.embeddings.loc[b.embeddings.tree_id.isin(test.tree_ids), "emb_000"] += 100.0
    m2 = B3EmbeddingCovariates().fit(build_fold(b, 0, 0)[0])
    assert m1.c_ == m2.c_ and np.allclose(m1.core_[3].coef_, m2.core_[3].coef_)
    b.embeddings = None
    tr, te = build_fold(b, 0, 0)
    s = B3EmbeddingCovariates().fit(tr).score(te)
    assert np.isfinite(s).all() and list(s.index) == list(te.tree_ids)
