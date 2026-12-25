"""Copy the photos to outline (T11) out of a built dataset into one folder per tree.

The annotation guide (docs/annotation_guide.md) asks for view slots 0, 2 and 4 of 40 trees;
when one of those views is missing, the next slot (1, 3 or 5) is used and noted. The copies
keep the dataset file name (= view_id) and the original pixels, so the LabelMe files match
the dataset photos in ``scripts/17_outlines_to_masks.py``.

    python scripts/21_outline_pack.py --root <dataset root> --trees outline_candidates_40.csv \
        --out <private folder>/outline_pack

Writes ``<out>/<tree_id>/<view_id>.jpg``, ``<out>/pack.csv`` and ``<out>/README.txt``.
Never commit the pack: it holds real photos.
Exit codes: 0 ok, 1 some trees have fewer than three usable views, 2 configuration error.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PRIMARY_SLOTS = (0, 2, 4)


def pick_slots(available: set[int], primary: tuple[int, ...] = PRIMARY_SLOTS) -> list[int]:
    """Primary slots, each replaced by the next slot when it is not available."""
    out = []
    for s in primary:
        if s in available:
            out.append(s)
        elif s + 1 in available:
            out.append(s + 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path, help="dataset root (script 15 output)")
    ap.add_argument("--trees", required=True, type=Path, help="CSV with a tree_id column")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    views_csv = args.root / "metadata" / "views.csv"
    if not views_csv.exists() or not args.trees.exists():
        print("dataset views.csv or the tree list was not found", file=sys.stderr)
        return 2
    if args.out.exists() and any(args.out.iterdir()):
        print(f"output folder must be empty: {args.out}", file=sys.stderr)
        return 2
    views = pd.read_csv(views_csv, dtype={"tree_id": str})
    views = views[views.view_available.astype(str).str.lower() == "true"]
    wanted = pd.read_csv(args.trees, dtype=str)["tree_id"].str.lower().tolist()
    rows, short = [], []
    for tid in wanted:
        v = views[views.tree_id == tid].set_index("view_slot")
        slots = pick_slots(set(int(s) for s in v.index))
        for s in slots:
            r = v.loc[s]
            src = args.root / r.rgb_path
            dest = args.out / tid / f"{r.view_id}{src.suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            rows.append(
                {
                    "tree_id": tid,
                    "view_id": r.view_id,
                    "view_slot": s,
                    "substitute_for": "" if s in PRIMARY_SLOTS else s - 1,
                    "file": dest.relative_to(args.out).as_posix(),
                    "outline_status": "not_started",
                }
            )
        if len(slots) < 3:
            short.append(tid)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "pack.csv", index=False)
    (args.out / "README.txt").write_text(
        "Outline pack for T11 (rules: docs/annotation_guide.md).\n"
        "One folder per tree. For each folder:\n"
        "  labelme <tree folder> --output <outlines>\\<tree_id> --nodata --autosave "
        "--labels trunk,occluder,defect\n"
        "Draw polygons only. Do not open labels, tomograms or notes while drawing.\n"
        "Then: python scripts/17_outlines_to_masks.py --outlines <outlines> "
        "--root <dataset root> --annotator <name>\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} photos for {len(wanted)} trees; {len(short)} trees with < 3 views")
    for t in short:
        print(f"  short: {t}")
    return 1 if short else 0


if __name__ == "__main__":
    raise SystemExit(main())
