"""Fit B1/B2 on one specified C1 split; no model selection or calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from treescreen.anomaly.baselines import run_baseline_fold
from treescreen.features.store import load_feature_tables, validate_feature_tables


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True, help="C2 feature tables and manifest")
    parser.add_argument("--tomography", required=True, help="C1 tomography.csv")
    parser.add_argument("--splits", required=True, help="C1 split JSON")
    parser.add_argument("--split-kind", required=True, choices=["block5", "lowo"])
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--accept-quality", action="append", required=True)
    parser.add_argument("--covariate", action="append", default=[])
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--provenance", required=True, choices=["synthetic", "real"])
    parser.add_argument("--out", required=True, help="New or empty output directory")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("output must be a new or empty directory")
    features = load_feature_tables(args.features_dir)
    errors = validate_feature_tables(features)
    if errors:
        parser.error("invalid C2 feature tables: " + "; ".join(errors))
    for frame in (features.views, features.trees):
        if "data_provenance" not in frame or not frame.data_provenance.eq(args.provenance).all():
            parser.error("C2 provenance must match --provenance")
    split_path = Path(args.splits)
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    folds = payload[args.split_kind]["folds"]
    matches = [fold for fold in folds if fold["fold"] == args.fold]
    if len(matches) != 1:
        parser.error("fold must uniquely identify one C1 split")
    split = matches[0]
    tomography = pd.read_csv(args.tomography)
    if (
        tomography.empty
        or "data_provenance" not in tomography.columns
        or not tomography.data_provenance.eq(args.provenance).all()
    ):
        parser.error("C1 tomography provenance must match --provenance for every row")
    result = run_baseline_fold(
        features.views,
        features.trees,
        tomography,
        train_tree_ids=split["train_tree_ids"],
        test_tree_ids=split["test_tree_ids"],
        covariates=args.covariate,
        accepted_quality_flags=set(args.accept_quality),
        threshold=args.threshold,
        seed=args.seed,
        split_kind=args.split_kind,
    )
    notice = (
        "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        if args.provenance == "synthetic"
        else "Inspection prioritisation only; not a safety certification."
    )
    predictions = result["predictions"]
    predictions["data_provenance"] = args.provenance
    predictions["notice"] = notice
    manifest = {
        k: result[k]
        for k in ("train_used", "test_used", "train_omitted", "test_omitted", "feature_columns")
    }
    manifest.update(
        {
            "seed": args.seed,
            "threshold": args.threshold,
            "data_provenance": args.provenance,
            "notice": notice,
            "quality_flags": sorted(set(args.accept_quality)),
            "split_kind": args.split_kind,
            "fold": args.fold,
            "splits_sha256": _sha256(split_path),
            "tomography_sha256": _sha256(args.tomography),
            "feature_hashes_sha256": {
                name: _sha256(Path(args.features_dir) / name)
                for name in (
                    "features_views.parquet",
                    "features_trees.parquet",
                    "feature_manifest.json",
                )
            },
            "status": "fixed defaults; uncalibrated; no nested tuning or performance claim",
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "baseline_predictions.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
