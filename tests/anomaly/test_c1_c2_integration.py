import json
import subprocess
import sys

import pandas as pd

from treescreen.features.store import write_feature_tables


def test_c1_c2_fold_cli_and_ambiguous_exclusion(scene_root, scene_extraction, tmp_path):
    trees = scene_extraction.trees.copy()
    trees["street_block_id"] = trees.tree_id
    trees["ward_id"] = trees.tree_id
    write_feature_tables(
        tmp_path / "features",
        scene_extraction.views,
        trees,
        scene_extraction.manifest,
    )
    labels = pd.read_csv(scene_root / "metadata" / "tomography.csv")
    assert len(labels) >= 4
    labels.loc[0, "ambiguous_flag"] = True
    labels.to_csv(tmp_path / "labels.csv", index=False)
    test_id = labels.tree_id.iloc[-1]
    train_ids = labels.tree_id.iloc[:-1].tolist()
    split = {
        "block5": {"folds": [{"fold": 0, "train_tree_ids": train_ids, "test_tree_ids": [test_id]}]}
    }
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    args = [
        sys.executable,
        "scripts/04_run_classical_anomaly.py",
        "--features-dir",
        str(tmp_path / "features"),
        "--labels",
        str(tmp_path / "labels.csv"),
        "--c1-labels",
        "--accept-quality",
        "ok",
        "--splits",
        str(tmp_path / "split.json"),
        "--split-kind",
        "block5",
        "--fold",
        "0",
        "--threshold",
        "1",
        "--out",
        str(tmp_path / "out"),
        "--provenance",
        "synthetic",
    ]
    run = subprocess.run(args, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    used = manifest["fit_tree_ids"] + manifest["heldback_tree_ids"]
    assert test_id not in used and labels.tree_id.iloc[0] not in used
    assert manifest["accepted_quality_flags"] == ["ok"]
    assert len(manifest["split_sha256"]) == 64
    assert len(manifest["trees_sha256"]) == 64
    assert len(manifest["feature_manifest_sha256"]) == 64
    assert manifest["labels_provenance_verified"] is True
    scores = pd.read_csv(tmp_path / "out" / "mahalanobis_scores.csv")
    assert set(scores.loc[scores.tree_id == test_id, "partition"]) == {"test"}
    assert set(scores.loc[scores.tree_id.isin(train_ids), "partition"]) == {"train"}
    assert "unassigned" in set(scores.partition)

    trees.loc[trees.tree_id == test_id, "street_block_id"] = train_ids[0]
    write_feature_tables(
        tmp_path / "bad_features", scene_extraction.views, trees, scene_extraction.manifest
    )
    bad_args = args.copy()
    bad_args[bad_args.index("--features-dir") + 1] = str(tmp_path / "bad_features")
    bad_args[bad_args.index("--out") + 1] = str(tmp_path / "bad_out")
    bad = subprocess.run(bad_args, capture_output=True, text=True, check=False)
    assert bad.returncode != 0
    assert "street_block_id groups must be disjoint" in bad.stderr

    trees["street_block_id"] = trees.tree_id
    trees.loc[trees.tree_id == test_id, "ward_id"] = train_ids[0]
    write_feature_tables(
        tmp_path / "bad_ward", scene_extraction.views, trees, scene_extraction.manifest
    )
    (tmp_path / "split.json").write_text(json.dumps({"lowo": split["block5"]}), encoding="utf-8")
    bad_args[bad_args.index("--features-dir") + 1] = str(tmp_path / "bad_ward")
    bad_args[bad_args.index("--split-kind") + 1] = "lowo"
    bad = subprocess.run(bad_args, capture_output=True, text=True, check=False)
    assert bad.returncode != 0
    assert "ward_id groups must be disjoint" in bad.stderr

    labels["data_provenance"] = "real"
    labels.to_csv(tmp_path / "labels.csv", index=False)
    mismatch_args = args.copy()
    mismatch_args[mismatch_args.index("--out") + 1] = str(tmp_path / "mismatch_out")
    mismatch = subprocess.run(mismatch_args, capture_output=True, text=True, check=False)
    assert mismatch.returncode != 0
    assert "tomography provenance must match" in mismatch.stderr
