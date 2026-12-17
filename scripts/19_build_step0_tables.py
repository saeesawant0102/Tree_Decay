"""Build and validate private Step 0 tables: context.csv, groups.csv, labels.csv (T7/T8).

Reads the private workbook (``Trees-info.xlsx``), v3 labels CSV, and optional
``01-Improved`` tomography ``.f3d`` folder or zip (for scan-derived DBH and rope-park
circuits) plus ``photos_per_tree.csv``. Writes validated Step 0 CSVs and an aggregate-only
summary JSON into a separate private output directory.

Usage:
    python scripts/19_build_step0_tables.py --trees-info Trees-info.xlsx \
        --labels hrdina_tree_labels_v3.csv --tomo tomography_f3d.zip \
        --photos-per-tree photos_per_tree.csv --out <private_work_dir>

Exit codes: 0 ok; 2 configuration or validation error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from treescreen.data.hrdina import build_step0_tables  # noqa: E402
from treescreen.interfaces import formats as F  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trees-info", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--tomo", type=Path, help="01-Improved .f3d folder or tomography_f3d.zip")
    ap.add_argument("--photos-per-tree", type=Path, help="photos_per_tree.csv for photo filtering")
    ap.add_argument("--exclude-no-photos", action="store_true")
    ap.add_argument("--exclude-stem-excluded", action="store_true")
    ap.add_argument("--threshold-pct", type=float, default=30.0)
    ap.add_argument("--provenance", default="real", choices=F.PROVENANCE_VALUES)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    for p in (args.trees_info, args.labels, args.tomo, args.photos_per_tree):
        if p is not None and not p.exists():
            print(f"not found: {p}", file=sys.stderr)
            return 2

    try:
        ctx, grp, lab, summary = build_step0_tables(
            args.trees_info,
            args.labels,
            tomo_source=args.tomo,
            photos_per_tree_csv=args.photos_per_tree,
            exclude_no_photos=args.exclude_no_photos,
            exclude_stem_excluded=args.exclude_stem_excluded,
            threshold_pct=args.threshold_pct,
            provenance=args.provenance,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    F.write_csv(ctx, args.out / F.CONTEXT.file)
    F.write_csv(grp, args.out / F.GROUPS.file)
    F.write_csv(lab, args.out / F.LABELS.file)
    F.write_json(summary, args.out / "step0_tables_summary.json")
    print(f"Wrote context.csv, groups.csv, labels.csv ({len(ctx)} trees) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
