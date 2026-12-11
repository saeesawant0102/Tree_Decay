"""Run one explicit fold; not a substitute for nested cross-validation."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from treescreen.anomaly.pipeline import run_classical_fold
from treescreen.anomaly.sound import prepare_tomography_labels
from treescreen.features.store import load_feature_tables, validate_feature_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    features = parser.add_mutually_exclusive_group(required=True)
    features.add_argument("--views", help="Contract C2 features_views.parquet")
    features.add_argument("--features-dir", help="Validated C2 feature tables and manifest")
    parser.add_argument("--labels", required=True, help="Prepared label CSV or C1 tomography CSV")
    parser.add_argument(
        "--c1-labels", action="store_true", help="Interpret labels as C1 tomography"
    )
    parser.add_argument(
        "--accept-quality",
        action="append",
        default=[],
        help="Explicit accepted C1 quality flag; repeat as needed",
    )
    splits = parser.add_mutually_exclusive_group(required=True)
    splits.add_argument("--train-ids", help="JSON array of training tree IDs")
    splits.add_argument("--splits", help="C1 splits JSON; requires --split-kind and --fold")
    parser.add_argument("--split-kind", choices=["block5", "lowo"])
    parser.add_argument("--fold", type=int)
    parser.add_argument("--out", required=True, help="New or empty output directory")
    parser.add_argument("--provenance", required=True, choices=["synthetic", "real"])
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--heldback-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty to avoid overwriting a previous run")
    if args.features_dir:
        feature_tables = load_feature_tables(args.features_dir)
        errors = validate_feature_tables(feature_tables)
        if errors:
            parser.error("invalid C2 feature tables: " + "; ".join(errors))
        views = feature_tables.views
    else:
        views = pd.read_parquet(args.views)
    if "data_provenance" not in views or not views.data_provenance.eq(args.provenance).all():
        parser.error("view provenance must match the requested provenance")
    labels = pd.read_csv(args.labels)
    if args.c1_labels:
        if "data_provenance" not in labels or not labels.data_provenance.eq(args.provenance).all():
            parser.error("C1 tomography provenance must match --provenance")
        labels = prepare_tomography_labels(labels, accepted_quality_flags=set(args.accept_quality))
    elif args.accept_quality:
        parser.error("--accept-quality requires --c1-labels")
    split_path = Path(args.splits or args.train_ids)
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    if args.splits:
        if args.split_kind is None or args.fold is None:
            parser.error("--splits requires --split-kind and --fold")
        if not args.features_dir:
            parser.error("--splits requires --features-dir to validate spatial separation")
        folds = split_data[args.split_kind]["folds"]
        matches = [f for f in folds if f["fold"] == args.fold]
        if len(matches) != 1:
            parser.error("fold must uniquely identify a C1 split")
        split = matches[0]
        train_ids = split["train_tree_ids"]
        test_ids = split["test_tree_ids"]
        if not test_ids or len(test_ids) != len(set(test_ids)) or set(train_ids) & set(test_ids):
            parser.error("train and test IDs must be unique, disjoint and test nonempty")
        tree_table = feature_tables.trees.set_index("tree_id")
        all_ids = set(train_ids) | set(test_ids)
        if not all_ids.issubset(set(tree_table.index)):
            parser.error("split contains unknown tree IDs")
        for group in (
            ["street_block_id", "ward_id"] if args.split_kind == "lowo" else ["street_block_id"]
        ):
            values = tree_table.loc[list(all_ids), group]
            if values.isna().any() or values.astype(str).str.strip().eq("").any():
                parser.error(f"split trees must have valid {group}")
            if set(tree_table.loc[train_ids, group]) & set(tree_table.loc[test_ids, group]):
                parser.error(f"train and test {group} groups must be disjoint")
            if group == "ward_id" and len(set(tree_table.loc[test_ids, group])) != 1:
                parser.error("LOWO test IDs must belong to exactly one ward")
    else:
        if args.split_kind is not None or args.fold is not None:
            parser.error("--split-kind and --fold require --splits")
        train_ids = split_data
        test_ids = []
    if not isinstance(train_ids, list) or not all(isinstance(x, str) for x in train_ids):
        parser.error("train IDs must be a JSON array of strings")
    result = run_classical_fold(
        views,
        labels,
        train_ids,
        threshold=args.threshold,
        heldback_fraction=args.heldback_fraction,
        seed=args.seed,
    )
    output.mkdir(parents=True, exist_ok=True)
    notice = (
        "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        if args.provenance == "synthetic"
        else "Inspection prioritisation only; not a safety certification."
    )
    train_set, test_set = set(train_ids), set(test_ids)
    for name, frame in result["scores"].items():
        frame.insert(0, "tree_id", views["tree_id"].to_numpy())
        frame["partition"] = (
            views["tree_id"]
            .map(
                lambda tid: (
                    "train" if tid in train_set else "test" if tid in test_set else "unassigned"
                )
            )
            .to_numpy()
        )
        frame["data_provenance"] = args.provenance
        frame["notice"] = notice
        result["audits"][name]["data_provenance"] = args.provenance
        result["audits"][name]["notice"] = notice
        frame.to_csv(output / f"{name}_scores.csv", index=False)
        result["audits"][name].to_csv(output / f"{name}_audit.csv", index=False)
    manifest = {
        k: result[k]
        for k in ("fit_tree_ids", "heldback_tree_ids", "seed", "threshold", "heldback_fraction")
    }
    manifest.update(
        {
            "data_provenance": args.provenance,
            "notice": notice,
            "split_kind": args.split_kind,
            "fold": args.fold,
            "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(Path(args.labels).read_bytes()).hexdigest(),
            "views_sha256": hashlib.sha256(
                (
                    Path(args.features_dir) / "features_views.parquet"
                    if args.features_dir
                    else Path(args.views)
                ).read_bytes()
            ).hexdigest(),
            "accepted_quality_flags": sorted(args.accept_quality) if args.c1_labels else None,
            "labels_provenance_verified": bool(args.c1_labels),
        }
    )
    if args.features_dir:
        for filename, key in (
            ("features_trees.parquet", "trees_sha256"),
            ("feature_manifest.json", "feature_manifest_sha256"),
        ):
            manifest[key] = hashlib.sha256(
                (Path(args.features_dir) / filename).read_bytes()
            ).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
