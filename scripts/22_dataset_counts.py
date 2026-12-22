"""Aggregate counts of a built dataset for the analysis plan (T9). Counts only, no tree IDs.

    python scripts/22_dataset_counts.py --root <dataset root> --out dataset_counts.json

The JSON is safe to share with the team: it holds totals per site and label, never a
tree ID or a per-tree value.
Exit codes: 0 ok, 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def counts(root: Path) -> dict:
    meta = root / "metadata"
    trees = pd.read_csv(meta / "trees.csv", dtype={"tree_id": str})
    views = pd.read_csv(meta / "views.csv", dtype={"tree_id": str})
    tomo = pd.read_csv(meta / "tomography.csv", dtype={"tree_id": str})
    views["available"] = views.view_available.astype(str).str.lower() == "true"
    per_tree = views.groupby("tree_id")["available"].sum()
    df = trees[["tree_id", "ward_id"]].copy()
    df["n_views"] = df.tree_id.map(per_tree).fillna(0).astype(int)
    label_col = next((c for c in ("y_30", "y_compromised_30", "y") if c in tomo.columns), None)
    if label_col:
        lab = tomo.set_index("tree_id")[label_col]
        df["label"] = df.tree_id.map(lab)
    else:
        df["label"] = pd.NA
    usable = df[(df.n_views >= 3) & df.label.notna()]
    # labelled trees left out for lack of views: if decay is more (or less) common among
    # them than among the usable trees, the photo step has biased the sample
    left_out = df[(df.n_views < 3) & df.label.notna()]

    def by(frame: pd.DataFrame) -> dict:
        return {
            str(site): {
                "trees": int(len(g)),
                "decayed": int((g.label.astype(float) == 1).sum()) if g.label.notna().any() else 0,
            }
            for site, g in frame.groupby("ward_id")
        }

    flags = views.loc[views.available, "image_quality_flag"].fillna("none")
    return {
        "trees_in_workbook": int(len(trees)),
        "trees_with_label": int(df.label.notna().sum()),
        "trees_with_any_view": int((df.n_views >= 1).sum()),
        "trees_with_3plus_views": int((df.n_views >= 3).sum()),
        "trees_with_6_views": int((df.n_views >= 6).sum()),
        "views_available": int(views.available.sum()),
        "views_by_azimuth_source": {k: int(v) for k, v in flags.value_counts().items()},
        "usable_trees_3plus_views_and_label": int(len(usable)),
        "usable_decayed": int((usable.label.astype(float) == 1).sum()),
        "usable_by_site": by(usable),
        "labelled_without_3_views": int(len(left_out)),
        "labelled_without_3_views_decayed": int((left_out.label.astype(float) == 1).sum()),
        "labelled_without_3_views_by_site": by(left_out),
        "label_column": label_col,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if not (args.root / "metadata" / "views.csv").exists():
        print(f"not a dataset root: {args.root}", file=sys.stderr)
        return 2
    result = counts(args.root)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
