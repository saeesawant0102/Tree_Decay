"""Integration (V6 readiness): the I1 order of Avani's scripts on synthetic scenes.

19 segment -> 20 score against outlines -> 03 park cues -> 22 embeddings, then everything is
loaded as one Step 0 bundle. SYNTHETIC DATA ONLY: software check, not a scientific result.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.interfaces import formats as F
from treescreen.interfaces.masks import manual_mask_relpath, read_mask

pytestmark = pytest.mark.synthetic
REPO = Path(__file__).resolve().parents[2]


def _run(args: list[str], env_root: Path, out: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(env_root))
    monkeypatch.setenv("TREESCREEN_OUTPUT_ROOT", str(out))
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, check=False, cwd=REPO
    )


class MeanStd:
    name, dim = "meanstd", 6

    def __call__(self, b: np.ndarray) -> np.ndarray:
        return np.concatenate([b.mean(axis=(2, 3)), b.std(axis=(2, 3))], axis=1)


def test_i1_order_on_synthetic_scenes(scene_root: Path, tmp_path: Path, monkeypatch) -> None:
    root = Path(shutil.copytree(scene_root, tmp_path / "root"))
    # the scenes' ground-truth masks play the role of Tanish's outlines (normally made by script 17)
    rows = []
    for p in sorted((root / "annotations" / "masks").glob("*/*_trunk.png")):
        tid, vid = p.parent.name, p.name[: -len("_trunk.png")]
        if "_sess01_" not in vid or int(vid[-1]) % 2:
            continue  # outline slots 0, 2, 4 of the primary session, as the guide says
        m = read_mask(p)
        rows.append(
            {
                "tree_id": tid,
                "view_id": vid,
                "source": "manual:truth",
                "mask_path": manual_mask_relpath(tid, vid),
                "height": m.shape[0],
                "width": m.shape[1],
                "data_provenance": "synthetic",
            }
        )
    F.write_csv(pd.DataFrame(rows), root / "masks.csv")
    cfg = tmp_path / "park.yaml"
    cfg.write_text(
        'cue_set: "park_rgb_v1"\nsegmentation:\n  backend: "color_threshold"\n'
        'park:\n  masks_dir: "interim/masks/color_threshold"\n',
        encoding="utf-8",
    )

    seg = _run(
        ["scripts/19_segment_trunks.py", "--root", str(root), "--config", str(cfg)],
        root,
        tmp_path / "o",
        monkeypatch,
    )
    assert seg.returncode == 0, seg.stderr

    score = _run(
        [
            "scripts/20_score_segmentation.py",
            "--root",
            str(root),
            "--candidate",
            "auto:color_threshold",
            "--out",
            str(tmp_path / "rep"),
        ],
        root,
        tmp_path / "o",
        monkeypatch,
    )
    assert score.returncode == 0, score.stderr
    summary = pd.read_csv(tmp_path / "rep" / "segmentation_scores_summary.csv")
    overall = summary[summary.level == "overall"].iloc[0]
    assert overall.n_views == len(rows) and overall.iou_mean > 0.97
    assert set(summary.level) == {"overall", "view_slot"}  # no groups.csv in a Phase 1 data root

    feats = _run(
        [
            "scripts/03_extract_features.py",
            "--config",
            str(cfg),
            "--out-dir",
            str(root / "bundle/features"),
        ],
        root,
        tmp_path / "o",
        monkeypatch,
    )
    assert feats.returncode == 0, feats.stderr
    assert "a measured: False" in feats.stdout  # mask files carry no defect masks

    spec = importlib.util.spec_from_file_location(
        "s22", REPO / "scripts" / "22_extract_embeddings.py"
    )
    s22 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s22)
    assert (
        s22.run(
            root,
            "interim/masks/color_threshold",
            root / "bundle/embeddings",
            MeanStd(),
            8,
            None,
            weights="stand-in",
        )
        == 0
    )

    fv = pd.read_parquet(root / "bundle/features/features_views.parquet")
    emb = pd.read_parquet(root / "bundle/embeddings/embeddings.parquet")
    assert (
        F.validate_feature_views(fv, F.read_json(root / "bundle/features/feature_manifest.json"))
        == []
    )
    assert (
        F.validate_embeddings(emb, F.read_json(root / "bundle/embeddings/embedding_manifest.json"))
        == []
    )
    assert set(emb.view_id) == set(fv.loc[fv["mask"], "view_id"])
