"""Single CLI entry point for nested grouped CV and I2 shuffled dry runs (S3, S5)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from treescreen.evaluation.bootstrap import (
    DEFAULT_N_BOOT,
    evaluate_bundle_predictions,
    write_evaluation_outputs,
)
from treescreen.evaluation.metrics import DEFAULT_BUDGET
from treescreen.interfaces import BundleError, load_bundle
from treescreen.interfaces import formats as F
from treescreen.pipeline.cv_runner import SHUFFLE_MODES, resolve_model_entry, run_cv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run repeated nested grouped CV for any Step 0 TreeModel."
    )
    parser.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="Path to Step 0 bundle directory (context/groups/labels/folds CSVs, etc.).",
    )
    parser.add_argument(
        "--folds",
        type=Path,
        default=None,
        help="Optional override path to folds.csv (defaults to <bundle>/folds.csv).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New or empty git-ignored output directory (e.g. outputs/i2_dry_run).",
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help=(
            "Model to run: built-in ('random', 'dummy_cov', 'dummy_cue') or "
            "'module.path:FactoryOrModelSpec'. Repeat for multiple models."
        ),
    )
    parser.add_argument(
        "--run-id",
        default="cv_run",
        help="Identifier written to predictions.csv and run_metadata.json (default: cv_run).",
    )
    parser.add_argument(
        "--shuffle",
        choices=list(SHUFFLE_MODES),
        default="none",
        help=(
            "Label shuffle mode applied once before training/selection: "
            "'none' (default), 'global' (I2 null check), or 'within_group' (diagnostic)."
        ),
    )
    parser.add_argument("--seed", type=int, default=12345, help="Base seed (default: 12345).")
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="Seed for label shuffling when --shuffle != none (defaults to --seed).",
    )
    parser.add_argument(
        "--tuning-budget",
        type=int,
        default=None,
        help="Maximum inner-fold candidate budget per model (DR-17).",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["pr_auc", "recall_at_budget", "roc_auc"],
        default="pr_auc",
        help="Inner-fold selection metric (default: pr_auc).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=DEFAULT_BUDGET,
        help="Inspection budget fraction for recall_at_budget (default: 0.30).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of repeat indices to run.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Also run S4 evaluation (summary tables, bootstrap CIs, subgroups) into <out>/eval/.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOT,
        help="Bootstrap resamples when --evaluate is passed (default: 2000).",
    )
    parser.add_argument(
        "--group-metadata",
        type=Path,
        default=None,
        help="Optional CSV with reporting metadata (e.g. survey_period) used with --evaluate.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.bundle.exists():
        print(f"ERROR: bundle directory not found: {args.bundle}", file=sys.stderr)
        return 2
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        print(
            f"ERROR: output directory {args.out} must be new or empty to protect prior runs.",
            file=sys.stderr,
        )
        return 2

    try:
        bundle = load_bundle(args.bundle, validate=True)
        if args.folds is not None:
            if not args.folds.exists():
                print(f"ERROR: folds file not found: {args.folds}", file=sys.stderr)
                return 2
            folds_df = F.read_csv(args.folds, F.FOLDS)
            errs = F.validate_folds(folds_df, groups=bundle.groups, labels=bundle.labels)
            if errs:
                raise BundleError("override folds invalid:\n  " + "\n  ".join(errs))
            bundle.folds = folds_df
        models = [resolve_model_entry(m) for m in args.model]
    except (BundleError, ValueError, TypeError, ImportError, AttributeError) as exc:
        print(f"CONFIGURATION / BUNDLE ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        res = run_cv(
            bundle,
            models,
            run_id=args.run_id,
            repeats=args.repeats,
            shuffle_mode=args.shuffle,
            shuffle_seed=args.shuffle_seed,
            base_seed=args.seed,
            tuning_budget=args.tuning_budget,
            selection_metric=args.selection_metric,
            selection_budget=args.budget,
            out_dir=args.out,
            config={"bundle_dir": str(args.bundle.name)},
        )
    except (ValueError, TypeError) as exc:
        print(f"CV RUN FAILED: {exc}", file=sys.stderr)
        return 1

    if args.evaluate:
        prob_models = [m["model_id"] for m in res["metadata"]["models"] if m["is_probability"]]
        group_meta = pd.read_csv(args.group_metadata) if args.group_metadata is not None else None
        eval_res = evaluate_bundle_predictions(
            res["predictions"],
            res["effective_labels"],
            bundle.groups,
            budget=args.budget,
            n_boot=args.n_boot,
            seed=args.seed,
            probability_models=prob_models,
            group_metadata=group_meta,
        )
        write_evaluation_outputs(eval_res, args.out / "eval")

    print(
        f"[{res['metadata']['notice']}] Wrote {len(res['predictions'])} prediction rows "
        f"(shuffle={args.shuffle}) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
