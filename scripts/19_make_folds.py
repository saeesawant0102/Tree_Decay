"""CLI to generate Step 0 nested grouped folds (folds.csv) from groups.csv (S2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from treescreen.data.splits import make_repeated_grouped_folds
from treescreen.interfaces import formats as F


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic repeated nested grouped folds (folds.csv)."
    )
    parser.add_argument("--groups", required=True, type=Path, help="Path to groups.csv.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional labels.csv used only to exclude 'uncertain' trees (decayed values ignored).",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output path for folds.csv.")
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeats (default: 5).")
    parser.add_argument(
        "--outer-folds", type=int, default=5, help="Number of outer folds (default: 5)."
    )
    parser.add_argument(
        "--inner-folds", type=int, default=4, help="Number of inner folds (default: 4)."
    )
    parser.add_argument("--seed", type=int, default=12345, help="Base seed (default: 12345).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.groups.exists():
        print(f"ERROR: groups file not found: {args.groups}", file=sys.stderr)
        return 2
    if args.labels is not None and not args.labels.exists():
        print(f"ERROR: labels file not found: {args.labels}", file=sys.stderr)
        return 2

    groups = F.read_csv(args.groups, F.GROUPS)
    labels = F.read_csv(args.labels, F.LABELS) if args.labels is not None else None
    try:
        folds = make_repeated_grouped_folds(
            groups,
            labels=labels,
            n_repeats=args.repeats,
            n_outer_folds=args.outer_folds,
            n_inner_folds=args.inner_folds,
            base_seed=args.seed,
        )
    except ValueError as exc:
        print(f"FOLD GENERATION FAILED: {exc}", file=sys.stderr)
        return 1

    F.write_csv(folds, args.out)
    n_trees = folds["tree_id"].nunique()
    n_groups = folds["group_id"].nunique()
    print(
        f"Wrote {len(folds)} fold rows ({args.repeats}x{args.outer_folds} outer, "
        f"{args.inner_folds} inner; {n_trees} trees, {n_groups} groups) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
