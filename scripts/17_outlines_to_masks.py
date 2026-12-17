"""CLI: convert LabelMe trunk outlines into mask PNGs and masks.csv (Step 0.3, T11).

Input layout (docs/annotation_guide.md):

    <outlines>/<tree_id>/<view_id>.json        one LabelMe file per outlined view

Output (inside --root, normally the dataset root in Drive):

    annotations/masks/<tree_id>/<view_id>_trunk.png    (+ _cue.png when "defect" polygons exist)
    masks.csv                                           rows for source manual:<annotator>

Usage:
    python scripts/17_outlines_to_masks.py --outlines <dir> --root <data_root> --annotator tanish
Exit codes: 0 ok; 1 some outline files failed (no mask written for them); 2 bad arguments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from treescreen.interfaces import formats as F
from treescreen.interfaces.masks import labelme_to_masks, manual_mask_relpath, write_mask


def _photo_size(root: Path, tree_id: str, view_id: str) -> tuple[int, int] | None:
    """(height, width) of the dataset photo for this view, EXIF-corrected, if it can be found."""
    for p in sorted((root / "raw" / "rgb" / tree_id).glob(f"*/{view_id}.*")):
        with Image.open(p) as img:
            w, h = ImageOps.exif_transpose(img).size
        return h, w
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outlines", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--annotator", required=True, help="short name, e.g. tanish")
    ap.add_argument("--provenance", default="real", choices=F.PROVENANCE_VALUES)
    args = ap.parse_args(argv)
    if not args.outlines.is_dir() or not args.root.is_dir():
        print("ERROR: --outlines and --root must be existing folders", file=sys.stderr)
        return 2
    source = f"manual:{args.annotator}"
    if not F._MASK_SOURCE.match(source):
        print(
            "ERROR: --annotator may contain only letters, digits, '.', '_' and '-'", file=sys.stderr
        )
        return 2

    rows, failures = [], 0
    for js in sorted(args.outlines.glob("*/*.json")):
        tree_id, view_id = js.parent.name, js.stem
        try:
            if not view_id.startswith(f"{tree_id}_"):
                raise ValueError(
                    f"file name must be <view_id>.json with view_id starting '{tree_id}_'"
                )
            out = labelme_to_masks(js)
            size = _photo_size(args.root, tree_id, view_id)
            if size is not None and size != out.trunk.shape:
                raise ValueError(f"outline is {out.trunk.shape} but the photo is {size}")
            rel = manual_mask_relpath(tree_id, view_id, "trunk")
            write_mask(args.root / rel, out.trunk)
            if out.defect.any():
                write_mask(args.root / manual_mask_relpath(tree_id, view_id, "cue"), out.defect)
            rows.append(
                {
                    "tree_id": tree_id,
                    "view_id": view_id,
                    "source": source,
                    "mask_path": rel,
                    "height": out.trunk.shape[0],
                    "width": out.trunk.shape[1],
                    "data_provenance": args.provenance,
                }
            )
            for w in out.warnings:
                print(f"  [warn] {js.name}: {w}")
        except (ValueError, OSError) as exc:
            failures += 1
            print(f"  [FAIL] {js}: {exc}", file=sys.stderr)

    index_path = args.root / F.MASKS.file
    new = pd.DataFrame(rows, columns=F.MASKS.column_names())
    if index_path.exists():
        old = F.read_csv(index_path, F.MASKS)
        keep = ~old.set_index(["view_id", "source"]).index.isin(
            new.set_index(["view_id", "source"]).index
        )
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["tree_id", "view_id", "source"]).reset_index(drop=True)
    errors = F.validate_masks_index(new, root=args.root)
    if errors:
        print("masks.csv would be invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    F.write_csv(new, index_path)
    print(f"Converted {len(rows)} outline(s); {failures} failed. Index: {index_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
