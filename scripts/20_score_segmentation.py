"""CLI (V2): IoU/Dice of automatic trunk masks against the check outlines, by site and view.

Usage:
    python scripts/20_score_segmentation.py --root <bundle or data root> --candidate auto:sam
        [--reference manual] [--groups <groups.csv>] [--out <folder>]

Writes ``segmentation_scores_summary.csv`` (aggregates only, safe to share) and
``segmentation_scores_per_view.csv`` (per view: keep with the real data in Drive).
Exit 0 ok; 1 no view has both masks; 2 bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from treescreen.features.segmentation_scoring import score_masks, summarise_scores
from treescreen.interfaces import formats as F


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score automatic trunk masks against outlines.")
    ap.add_argument("--root", required=True, type=Path, help="folder holding masks.csv")
    ap.add_argument("--candidate", default="auto:sam")
    ap.add_argument("--reference", default="manual")
    ap.add_argument(
        "--groups", type=Path, default=None, help="groups.csv (default: <root>/groups.csv)"
    )
    ap.add_argument(
        "--out", type=Path, default=None, help="output folder (default: <root>/reports)"
    )
    args = ap.parse_args(argv)
    idx_path = args.root / F.MASKS.file
    if not idx_path.exists():
        print(f"ERROR: {idx_path} not found", file=sys.stderr)
        return 2
    idx = F.read_csv(idx_path, F.MASKS)
    errs = F.validate_masks_index(idx, root=args.root)
    if errs:
        print("ERROR: masks.csv invalid:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 2
    gpath = args.groups or args.root / F.GROUPS.file
    groups = F.read_csv(gpath, F.GROUPS) if gpath.exists() else None
    try:
        per_view = score_masks(
            idx, args.root, reference=args.reference, candidate=args.candidate, groups=groups
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if per_view.empty:
        print(
            f"No view has both a '{args.reference}' and a '{args.candidate}' mask.", file=sys.stderr
        )
        return 1
    out = args.out or args.root / "reports"
    summary = summarise_scores(per_view)
    F.write_csv(summary, out / "segmentation_scores_summary.csv")
    F.write_csv(per_view, out / "segmentation_scores_per_view.csv")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
