"""Audit model cue coverage without writing tree IDs or treating missing cues as zero.

Run on private feature tables; keep the aggregate output private until reviewed. This
preflight checks availability only, not whether a cue or segmentation is accurate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from treescreen.common.constants import V_MAX


def coverage_report(views: pd.DataFrame, cue_order: list[str]) -> dict:
    if len(cue_order) != 4 or len(set(cue_order)) != 4:
        raise ValueError("exactly four distinct cue names are required")
    cue_cols = [f"cue_{name}" for name in cue_order]
    required = {"tree_id", "view_slot", "mask", *cue_cols}
    if not required.issubset(views.columns) or views.empty:
        raise ValueError("nonempty views with IDs, slots, masks and all cue columns required")
    if views.tree_id.isna().any() or views.duplicated(["tree_id", "view_slot"]).any():
        raise ValueError("tree IDs must exist and tree/view slots must be unique")
    slots = pd.to_numeric(views.view_slot, errors="raise")
    if slots.isna().any() or not slots.isin(range(V_MAX)).all():
        raise ValueError("view slots must be valid integer slots")
    if not views["mask"].isin([True, False]).all():
        raise ValueError("view masks must be boolean")
    x = views[cue_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    available = np.isfinite(x)
    visible = views["mask"].eq(True).to_numpy()
    complete = visible & available.all(axis=1)
    by_tree = pd.DataFrame({"tree_id": views.tree_id, "complete": complete}).groupby("tree_id")
    complete_counts = by_tree.complete.sum()
    return {
        "scope": "availability preflight only; not segmentation or cue accuracy",
        "trees": int(len(complete_counts)),
        "view_rows": int(len(views)),
        "mask_true_views": int(visible.sum()),
        "complete_cue_views": int(complete.sum()),
        "trees_without_complete_view": int(complete_counts.eq(0).sum()),
        "available_per_cue_on_mask_true_views": {
            name: int((visible & available[:, j]).sum()) for j, name in enumerate(cue_order)
        },
        "model_input_coverage_possible": bool(complete.any()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("refusing to overwrite an existing report")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = coverage_report(pd.read_parquet(args.views), manifest["cue_order"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
