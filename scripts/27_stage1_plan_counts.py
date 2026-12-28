"""Generate aggregate-only Stage 1 analysis-plan counts from private tables.

Requires the v3 views table, matching Step 0 context/groups/labels tables and
the original v3 label-source table. Output contains no tree IDs. Survey period
and sensitivity counts require separately verified inputs and are not inferred.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def _read(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"tree_id": str})
    if "tree_id" not in data or data.tree_id.isna().any():
        raise ValueError(f"{path.name}: missing tree IDs")
    return data


def _unique(data: pd.DataFrame, name: str) -> None:
    if data.tree_id.duplicated().any():
        raise ValueError(f"{name}: duplicate tree IDs")


def plan_counts(views, context, groups, labels, sources, *, expected_usable=None):
    for name, frame in (
        ("context", context),
        ("groups", groups),
        ("labels", labels),
        ("sources", sources),
    ):
        _unique(frame, name)
    if views.duplicated(["tree_id", "view_slot"]).any():
        raise ValueError("duplicate tree/view slot")
    states = views.view_available.astype(str).str.lower()
    if not states.isin(["true", "false"]).all():
        raise ValueError("invalid view availability")
    available = views.loc[states.eq("true")].groupby("tree_id").view_slot.agg(list)
    six_ids = set(available[available.map(lambda slots: sorted(slots) == list(range(6)))].index)
    eligible = labels.loc[labels.label_status.eq("labelled"), ["tree_id", "decayed"]].copy()
    eligible = eligible.loc[eligible.tree_id.isin(six_ids)]
    eligible["decayed"] = pd.to_numeric(eligible.decayed, errors="raise")
    if not eligible.decayed.isin([0, 1]).all():
        raise ValueError("eligible labels must be binary")
    frame = eligible.merge(
        context[["tree_id", "genus", "leaf_type"]], on="tree_id", how="left", validate="one_to_one"
    )
    frame = frame.merge(
        groups[["tree_id", "group_id"]], on="tree_id", how="left", validate="one_to_one"
    )
    frame = frame.merge(
        sources[["tree_id", "label_source", "y30"]], on="tree_id", how="left", validate="one_to_one"
    )
    if frame[["genus", "leaf_type", "group_id", "label_source", "y30"]].isna().any().any():
        raise ValueError("eligible trees are missing a required join value")
    if not frame.decayed.eq(pd.to_numeric(frame.y30, errors="raise")).all():
        raise ValueError("source and Step 0 labels disagree")
    if expected_usable is not None and len(frame) != expected_usable:
        raise ValueError(f"usable count {len(frame)} != expected {expected_usable}")
    if frame.empty:
        raise ValueError("no eligible trees with six views and a label")
    group_sizes = frame.groupby("group_id").size()

    def breakdown(col):
        grouped = frame.groupby(col, dropna=False).decayed.agg(["size", "sum"])
        return {
            str(k): {"n": int(v["size"]), "decayed": int(v["sum"])} for k, v in grouped.iterrows()
        }

    return {
        "eligible_trees": len(frame),
        "decayed": int(frame.decayed.sum()),
        "groups": {
            "populated": len(group_sizes),
            "min_size": int(group_sizes.min()),
            "median_size": float(group_sizes.median()),
            "max_size": int(group_sizes.max()),
            "sorted_sizes": sorted(int(size) for size in group_sizes),
        },
        "genus": breakdown("genus"),
        "leaf_type": breakdown("leaf_type"),
        "label_source": breakdown("label_source"),
        "pending": [
            "survey period breakdown",
            "20% and 40% thresholds",
            "report-only and slice/height sensitivity subsets",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("views", "context", "groups", "labels", "sources"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-usable", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = [getattr(args, name) for name in ("views", "context", "groups", "labels", "sources")]
    if args.out.exists():
        raise FileExistsError("refusing to overwrite an existing output")
    result = plan_counts(*[_read(path) for path in paths], expected_usable=args.expected_usable)
    result["input_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
