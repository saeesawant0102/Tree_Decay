import json
import subprocess
import sys

import numpy as np
import pandas as pd


def test_single_fold_cli_preserves_provenance_and_rejects_overwrite(tmp_path):
    rng = np.random.default_rng(14)
    views = pd.DataFrame(
        rng.normal(size=(18, 4)), columns=["cue_a", "cue_s", "cue_lambda", "cue_tau"]
    )
    views["tree_id"] = [f"t{i // 3}" for i in range(18)]
    views["view_id"] = [f"v{i}" for i in range(18)]
    views["mask"] = True
    views["data_provenance"] = "synthetic"
    labels = pd.DataFrame(
        {
            "tree_id": [f"t{i}" for i in range(6)],
            "compromised_fraction": [0.1] * 5 + [0.6],
            "quality_ok": True,
        }
    )
    views.to_parquet(tmp_path / "views.parquet")
    labels.to_csv(tmp_path / "labels.csv", index=False)
    (tmp_path / "ids.json").write_text(json.dumps([f"t{i}" for i in range(5)]))
    args = [
        sys.executable,
        "scripts/04_run_classical_anomaly.py",
        "--views",
        str(tmp_path / "views.parquet"),
        "--labels",
        str(tmp_path / "labels.csv"),
        "--train-ids",
        str(tmp_path / "ids.json"),
        "--out",
        str(tmp_path / "out"),
        "--provenance",
        "synthetic",
    ]
    run = subprocess.run(args, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert "NOT A SCIENTIFIC RESULT" in manifest["notice"]
    assert len(pd.read_csv(tmp_path / "out" / "mahalanobis_scores.csv")) == 18
    assert subprocess.run(args, capture_output=True, check=False).returncode != 0
