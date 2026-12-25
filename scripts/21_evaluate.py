"""CLI wrapper to score and compare out-of-fold predictions.csv (S4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from treescreen.evaluation.bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_NON_INFERIORITY_MARGIN,
    evaluate_bundle_predictions,
    write_evaluation_outputs,
)
from treescreen.evaluation.metrics import DEFAULT_BUDGET
from treescreen.interfaces import formats as F


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Step 0 predictions.csv (S4).")
    parser.add_argument("--predictions", required=True, type=Path, help="Path to predictions.csv.")
    parser.add_argument("--labels", required=True, type=Path, help="Path to labels.csv.")
    parser.add_argument("--groups", required=True, type=Path, help="Path to groups.csv.")
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for summary tables.",
    )
    parser.add_argument(
        "--group-metadata",
        type=Path,
        default=None,
        help="Optional CSV mapping tree_id or group_id to reporting columns (e.g. survey_period).",
    )
    parser.add_argument(
        "--subset-trees",
        type=Path,
        default=None,
        help="Optional text or CSV file containing tree_id subset for sensitivity re-scoring.",
    )
    parser.add_argument(
        "--label-col",
        default="decayed",
        help="Binary label column (default: decayed).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=DEFAULT_BUDGET,
        help="Inspection budget fraction (default: 0.30).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOT,
        help="Bootstrap resamples (default: 2000).",
    )
    parser.add_argument("--seed", type=int, default=12345, help="Bootstrap seed (default: 12345).")
    parser.add_argument(
        "--ni-margin",
        type=float,
        default=DEFAULT_NON_INFERIORITY_MARGIN,
        help="M4 vs M2 AUC non-inferiority margin (default: -0.05).",
    )
    parser.add_argument(
        "--probability-model",
        action="append",
        default=[],
        help="Model ID outputting calibrated/valid probabilities in [0, 1] (repeatable).",
    )
    parser.add_argument(
        "--contrast",
        action="append",
        default=[],
        help="Paired contrast as MODEL_A:MODEL_B (repeatable; default M0:B1cov if both present).",
    )
    return parser.parse_args(argv)


def _load_subset(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if "tree_id" not in df.columns:
            raise ValueError(f"Subset CSV {path} must have a 'tree_id' column.")
        return df["tree_id"].dropna().astype(str).tolist()
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for p, name in (
        (args.predictions, "predictions"),
        (args.labels, "labels"),
        (args.groups, "groups"),
    ):
        if not p.exists():
            print(f"ERROR: {name} file not found: {p}", file=sys.stderr)
            return 2

    predictions = F.read_csv(args.predictions, F.PREDICTIONS)
    labels = pd.read_csv(args.labels, dtype={"tree_id": str})
    groups = F.read_csv(args.groups, F.GROUPS)
    group_meta = pd.read_csv(args.group_metadata) if args.group_metadata is not None else None
    subset = _load_subset(args.subset_trees) if args.subset_trees is not None else None

    contrasts: list[tuple[str, str]] = [("M0", "B1cov")]
    if args.contrast:
        contrasts = []
        for item in args.contrast:
            if ":" not in item:
                print(f"ERROR: --contrast must be MODEL_A:MODEL_B, got {item!r}", file=sys.stderr)
                return 2
            a, b = item.split(":", 1)
            contrasts.append((a.strip(), b.strip()))

    try:
        res = evaluate_bundle_predictions(
            predictions,
            labels,
            groups,
            budget=args.budget,
            n_boot=args.n_boot,
            seed=args.seed,
            non_inferiority_margin=args.ni_margin,
            probability_models=args.probability_model,
            paired_contrasts=contrasts,
            group_metadata=group_meta,
            tree_subset=subset,
            label_col=args.label_col,
        )
    except ValueError as exc:
        print(f"EVALUATION FAILED: {exc}", file=sys.stderr)
        return 1

    out_dir = write_evaluation_outputs(res, args.out)
    print(f"[{res['notice']}] Evaluation written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
