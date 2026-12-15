"""Run fold-local quantum anomaly control or QAE (refuses QAE if DR-31 is unapproved)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from treescreen.anomaly.classical import PercentileScorer, UnentangledDetector
from treescreen.anomaly.scoring import score_views, sensitivity_audit
from treescreen.anomaly.sound import CUES, SoundViewSet, prepare_tomography_labels
from treescreen.features.store import load_feature_tables, validate_feature_tables
from treescreen.quantum.circuit import DR31_BLOCK_MESSAGE, is_circuit_approved
from treescreen.quantum.qae import QuantumAutoencoder, load_quantum_config
from treescreen.quantum.unentangled_circuit import (
    UnentangledCircuitDetector,
    compare_analytic_vs_closed_form,
    quantify_finite_shot_deviations,
)


def _check_dependencies() -> list[str]:
    missing: list[str] = []
    for mod in ("pennylane", "torch", "numpy", "pandas"):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/quantum.yaml",
        help="Path to quantum YAML configuration",
    )
    parser.add_argument(
        "--mode",
        choices=["qae", "unentangled_control"],
        default="qae",
        help="Execution mode: 'qae' (blocked by DR-31) or 'unentangled_control'",
    )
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
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    missing = _check_dependencies()
    if missing:
        print(f"ERROR: Missing required dependencies: {', '.join(missing)}", file=sys.stderr)
        return 2

    cfg = load_quantum_config(args.config)
    seed = cfg.seed if args.seed is None else int(args.seed)

    if args.mode == "qae" and (not is_circuit_approved() or not cfg.dr31_approved):
        print(
            f"REFUSED: Cannot run QAE mode — {DR31_BLOCK_MESSAGE}. "
            "See docs/design/qae_circuit_spec.md for approval status, or run with "
            "--mode unentangled_control.",
            file=sys.stderr,
        )
        return 3

    output = Path(args.out)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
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

    fit_set = SoundViewSet.from_tables(
        views,
        labels,
        train_ids,
        threshold=args.threshold,
        seed=seed,
        heldback_fraction=args.heldback_fraction,
    )

    if args.mode == "qae":
        qae = QuantumAutoencoder(config=cfg, shots=None)
        qae.fit(fit_set, seed=seed)
        return 0

    # Unentangled four-qubit circuit control (DR-06 / DR-24)
    analytic_ctrl = UnentangledCircuitDetector(shots=None, seed=seed).fit(fit_set, seed=seed)
    calibrator = PercentileScorer().fit(analytic_ctrl.distance(fit_set.heldback_views))
    analytic_scores = score_views(analytic_ctrl, calibrator, views)
    analytic_audit = sensitivity_audit(analytic_ctrl, fit_set.heldback_views)

    # Analytic equivalence vs Phase 3 closed-form detector on held-back sound views
    equiv = compare_analytic_vs_closed_form(fit_set, fit_set.heldback_views, seed=seed)
    # Also verify closed-form detector explicitly
    _ = UnentangledDetector().fit(fit_set, seed=seed)

    # Finite-shot evaluations (1,000 / 5,000 sensitivity + 10,000 primary)
    shot_counts = (
        *cfg.evaluation.sensitivity_shots,
        cfg.evaluation.primary_shots,
    )
    shot_deviations = quantify_finite_shot_deviations(
        fit_set,
        fit_set.heldback_views,
        shot_counts=shot_counts,
        seed=seed,
    )
    # Also score valid rows at primary shot count separately
    primary_shot_det = UnentangledCircuitDetector(
        shots=cfg.evaluation.primary_shots, seed=seed
    ).fit(fit_set, seed=seed)
    primary_shot_cal = PercentileScorer().fit(primary_shot_det.distance(fit_set.heldback_views))
    primary_shot_scores = score_views(primary_shot_det, primary_shot_cal, views)

    output.mkdir(parents=True, exist_ok=True)
    notice = (
        "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        if args.provenance == "synthetic"
        else "Inspection prioritisation only; not a safety certification."
    )
    train_set, test_set = set(train_ids), set(test_ids)
    partition = (
        views["tree_id"]
        .map(
            lambda tid: (
                "train" if tid in train_set else "test" if tid in test_set else "unassigned"
            )
        )
        .to_numpy()
    )

    for fname, frame in (
        ("unentangled_circuit_analytic_scores.csv", analytic_scores),
        ("unentangled_circuit_primary_shots_scores.csv", primary_shot_scores),
    ):
        out_df = frame.copy()
        out_df.insert(0, "tree_id", views["tree_id"].to_numpy())
        out_df["partition"] = partition
        out_df["data_provenance"] = args.provenance
        out_df["notice"] = notice
        out_df.to_csv(output / fname, index=False)

    analytic_audit["data_provenance"] = args.provenance
    analytic_audit["notice"] = notice
    analytic_audit.to_csv(output / "unentangled_circuit_audit.csv", index=False)

    shot_summary = [
        {
            k: v
            for k, v in rec.items()
            if k not in ("analytic_distances", "shot_distances")
        }
        for rec in shot_deviations
    ]
    manifest = {
        "mode": args.mode,
        "dr31_approved": is_circuit_approved(),
        "qae_status": DR31_BLOCK_MESSAGE,
        "simulator": cfg.device,
        "is_hardware_result": False,
        "analytic_meta": analytic_ctrl.metadata(),
        "primary_shots_meta": primary_shot_det.metadata(),
        "analytic_vs_closed_form": {
            "max_abs_diff": equiv["max_abs_diff"],
            "mean_abs_diff": equiv["mean_abs_diff"],
            "analytic_equivalent": equiv["analytic_equivalent"],
            "atol": equiv["atol"],
        },
        "finite_shot_deviations": shot_summary,
        "fit_tree_ids": list(fit_set.fit_tree_ids),
        "heldback_tree_ids": list(fit_set.heldback_tree_ids),
        "n_valid_views_scored": int(
            (views["mask"].eq(True) & np.isfinite(views[list(CUES)]).all(axis=1)).sum()
        ),
        "seed": seed,
        "threshold": args.threshold,
        "heldback_fraction": args.heldback_fraction,
        "data_provenance": args.provenance,
        "notice": notice,
        "split_kind": args.split_kind,
        "fold": args.fold,
        "split_sha256": _sha256(split_path),
        "labels_sha256": _sha256(Path(args.labels)),
        "views_sha256": _sha256(
            Path(args.features_dir) / "features_views.parquet"
            if args.features_dir
            else Path(args.views)
        ),
    }
    if args.features_dir:
        for filename, key in (
            ("features_trees.parquet", "trees_sha256"),
            ("feature_manifest.json", "feature_manifest_sha256"),
        ):
            manifest[key] = _sha256(Path(args.features_dir) / filename)

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
