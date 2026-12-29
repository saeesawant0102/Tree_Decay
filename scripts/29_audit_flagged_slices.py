"""Audit the 30% labels of all picture-derived trees without publishing IDs.

This audit checks whether dropping thin/odd slices changes the threshold result.
The source percentages are rounded, so maxima near 30% are flagged as uncertain.
It does not establish image, tomography or label accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def audit(labels: pd.DataFrame, slices: pd.DataFrame) -> dict:
    required_labels = {"tree_id", "label_source", "y30"}
    required_slices = {"tree_id", "pct", "thin", "odd_shape"}
    if not required_labels.issubset(labels.columns) or not required_slices.issubset(slices.columns):
        raise ValueError("missing required label or slice columns")
    if (
        labels.tree_id.isna().any()
        or labels.tree_id.duplicated().any()
        or slices.tree_id.isna().any()
    ):
        raise ValueError("invalid label or slice tree IDs")
    picture = labels.loc[labels.label_source.eq("picture"), ["tree_id", "y30"]].copy()
    if picture.empty or not picture.y30.isin([0, 1]).all():
        raise ValueError("picture labels must be nonempty and binary")
    slices = slices.copy()
    for col in ("thin", "odd_shape"):
        values = slices[col].astype(str).str.lower()
        if not values.isin(["true", "false"]).all():
            raise ValueError(f"invalid {col} flag")
        slices[col] = values.eq("true")
    slices["pct"] = pd.to_numeric(slices.pct, errors="raise")
    if slices.pct.isna().any() or not slices.pct.between(0, 100).all():
        raise ValueError("invalid slice percentages")
    clean = slices.loc[~(slices.thin | slices.odd_shape)].groupby("tree_id").pct.max()
    allmax = slices.groupby("tree_id").pct.max()
    picture["clean_max"] = picture.tree_id.map(clean)
    picture["all_max"] = picture.tree_id.map(allmax)
    return {
        "picture_label_trees": len(picture),
        "missing_all_slices": int(picture.all_max.isna().sum()),
        "missing_clean_slices": int(picture.clean_max.isna().sum()),
        "clean_threshold_disagreements": int(
            (picture.clean_max.notna() & picture.clean_max.ge(30).ne(picture.y30.eq(1))).sum()
        ),
        "all_threshold_disagreements": int(
            (picture.all_max.notna() & picture.all_max.ge(30).ne(picture.y30.eq(1))).sum()
        ),
        "clean_max_within_rounding_uncertainty": int(
            picture.clean_max.sub(30).abs().le(0.05).sum()
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--slices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError("refusing to overwrite an existing audit")
    result = audit(
        pd.read_csv(a.labels, dtype={"tree_id": str}), pd.read_csv(a.slices, dtype={"tree_id": str})
    )
    result["input_sha256"] = {
        k: hashlib.sha256(path.read_bytes()).hexdigest()
        for k, path in (("labels", a.labels), ("slices", a.slices))
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
