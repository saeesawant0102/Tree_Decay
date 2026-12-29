"""Run a grouped shortcut probe and write only aggregate synthetic/research outputs.

Inputs are a one-row-per-tree numeric image feature table and an independently
prepared metadata table with group and target columns. Never place real inputs
or per-tree results in Git. The analysis-plan decision rule remains open.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from treescreen.anomaly.season_probe import grouped_shortcut_probe
from treescreen.interfaces.formats import check_no_banned_inputs


def aggregate_views(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate usable per-view cues or embeddings into one row per tree."""
    if "tree_id" not in table or table.tree_id.isna().any():
        raise ValueError("features: tree_id is required and cannot be missing")
    check_no_banned_inputs(table, "shortcut-probe view inputs")
    cols = [c for c in table.columns if str(c).startswith(("cue_", "emb_"))]
    if not cols or any(not pd.api.types.is_numeric_dtype(table[c]) for c in cols):
        raise ValueError("at least one numeric cue_* or emb_* column is required")
    if any(str(c).startswith("cue_") for c in cols) and any(
        str(c).startswith("emb_") for c in cols
    ):
        raise ValueError("use separate cue and embedding probes")
    rows = table
    if "mask" in rows.columns:
        if not rows["mask"].isin([True, False]).all():
            raise ValueError("mask must be boolean")
        rows = rows.loc[rows["mask"].eq(True)]
    aggregation = "median" if str(cols[0]).startswith("cue_") else "mean"
    return rows.groupby("tree_id", as_index=False)[cols].agg(aggregation)


def probe_report(
    features: pd.DataFrame, metadata: pd.DataFrame, *, target: str, splits: int, seed: int
) -> dict:
    """Validate exact coverage and calculate an aggregate-only probe report."""
    for name, table in (("features", features), ("metadata", metadata)):
        if "tree_id" not in table or table.tree_id.isna().any() or table.tree_id.duplicated().any():
            raise ValueError(f"{name}: tree IDs must exist and be non-null and unique")
    if target not in {"site_id", "survey_period"}:
        raise ValueError("target must be site_id or survey_period")
    if not {"group_id", target}.issubset(metadata.columns):
        raise ValueError("metadata is missing the selected target or group_id")
    if set(features.tree_id) != set(metadata.tree_id):
        raise ValueError("feature and metadata tree IDs must match exactly")
    x = features.set_index("tree_id").sort_index()
    m = metadata.set_index("tree_id").loc[x.index]
    result = grouped_shortcut_probe(x, m[target], m["group_id"], n_splits=splits, seed=seed)
    return {
        "scope": "group-held-out shortcut probe; not a decay model or a quality decision",
        "target": target,
        "tree_count": len(x),
        "group_count": int(m.group_id.nunique()),
        "target_counts": {str(k): int(v) for k, v in m[target].value_counts().items()},
        "accuracy": result["accuracy"],
        "balanced_accuracy": result["balanced_accuracy"],
        "n_splits": result["n_splits"],
        "seed": result["seed"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--target", choices=["site_id", "survey_period"], required=True)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("refusing to overwrite an existing output")
    if args.features.suffix.lower() == ".parquet":
        features = pd.read_parquet(args.features)
    else:
        features = pd.read_csv(args.features, dtype={"tree_id": str})
    features = aggregate_views(features)
    metadata = pd.read_csv(args.metadata, dtype={"tree_id": str})
    report = probe_report(
        features, metadata, target=args.target, splits=args.splits, seed=args.seed
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
