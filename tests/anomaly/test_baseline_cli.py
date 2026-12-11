import json
import subprocess
import sys

import pandas as pd

from treescreen.features.store import write_feature_tables


def test_c2_baseline_command_emits_only_heldout_predictions(scene_extraction, tmp_path):
    result = scene_extraction
    features_dir = tmp_path / "features"
    write_feature_tables(features_dir, result.views, result.trees, result.manifest)
    usable = result.views.loc[
        result.views["mask"]
        & result.views[["cue_a", "cue_s", "cue_lambda", "cue_tau"]].notna().all(axis=1),
        "tree_id",
    ].unique()
    trees = result.trees.loc[result.trees.tree_id.isin(usable)]
    blocks = sorted(trees.street_block_id.unique())
    assert len(blocks) >= 2
    test_block = blocks[-1]
    train = trees.loc[trees.street_block_id != test_block, "tree_id"].tolist()
    test = trees.loc[trees.street_block_id == test_block, "tree_id"].tolist()
    assert len(train) >= 2 and test
    tomography = pd.DataFrame(
        {
            "tree_id": train,
            "compromised_pct": [10 if i % 2 else 60 for i in range(len(train))],
            "quality_flag": "ok",
            "ambiguous_flag": False,
            "sampling_probability": 0.5,
            "data_provenance": "synthetic",
        }
    )
    tomography.to_csv(tmp_path / "tomo.csv", index=False)
    (tmp_path / "splits.json").write_text(
        json.dumps(
            {"block5": {"folds": [{"fold": 0, "train_tree_ids": train, "test_tree_ids": test}]}}
        )
    )
    args = [
        sys.executable,
        "scripts/06_run_baselines.py",
        "--features-dir",
        str(features_dir),
        "--tomography",
        str(tmp_path / "tomo.csv"),
        "--splits",
        str(tmp_path / "splits.json"),
        "--split-kind",
        "block5",
        "--fold",
        "0",
        "--accept-quality",
        "ok",
        "--covariate",
        "dbh_cm",
        "--provenance",
        "synthetic",
        "--out",
        str(tmp_path / "output"),
    ]
    run = subprocess.run(args, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    predictions = pd.read_csv(tmp_path / "output" / "baseline_predictions.csv")
    assert set(predictions.tree_id) <= set(test)
    assert predictions.notice.str.contains("NOT A SCIENTIFIC RESULT").all()
    manifest = json.loads((tmp_path / "output" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["train_used"]).isdisjoint(manifest["test_used"])
    assert subprocess.run(args, capture_output=True, check=False).returncode != 0
    tomography.loc[0, "data_provenance"] = "real"
    tomography.to_csv(tmp_path / "tomo.csv", index=False)
    args[args.index(str(tmp_path / "output"))] = str(tmp_path / "mismatch")
    rejected = subprocess.run(args, capture_output=True, text=True, check=False)
    assert rejected.returncode != 0 and "tomography provenance" in rejected.stderr
    assert not (tmp_path / "mismatch").exists()
