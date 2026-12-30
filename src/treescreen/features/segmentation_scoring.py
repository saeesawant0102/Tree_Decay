"""Segmentation scoring (task V2): overlap of automatic masks with the check outlines.

Pairs, for every view in ``masks.csv``, the reference mask (default ``manual:*``) with the
candidate (e.g. ``auto:sam``) and reports IoU and Dice per view, then aggregates by site
(``groups.csv``) and by view slot. Only the aggregate table is meant to leave Drive; the
per-view table stays with the real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from treescreen.features.repeatability import dice, iou
from treescreen.interfaces.masks import read_mask

SUMMARY_COLUMNS = [
    "level",
    "key",
    "n_views",
    "iou_mean",
    "iou_median",
    "iou_p10",
    "dice_mean",
    "share_iou_ge_0_8",
]


def _slot(view_id: str) -> int | None:
    tail = view_id.rsplit("_s", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else None


def _matches(source: pd.Series, spec: str) -> pd.Series:
    """'manual' matches every manual:<name>; 'auto:sam' matches exactly."""
    return source.str.startswith(spec + ":") if ":" not in spec else source.eq(spec)


def score_masks(
    masks_index: pd.DataFrame,
    root: Path | str,
    *,
    reference: str = "manual",
    candidate: str = "auto:sam",
    groups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-view IoU/Dice for views that have both a reference and a candidate mask."""
    root = Path(root)
    ref = masks_index[_matches(masks_index["source"], reference)]
    cand = masks_index[_matches(masks_index["source"], candidate)]
    if ref["view_id"].duplicated().any() or cand["view_id"].duplicated().any():
        raise ValueError("more than one reference or candidate mask for a view; narrow the source")
    pairs = ref.merge(cand, on=["tree_id", "view_id"], suffixes=("_ref", "_cand"))
    rows = []
    for p in pairs.itertuples(index=False):
        a, b = read_mask(root / p.mask_path_cand), read_mask(root / p.mask_path_ref)
        if a.shape != b.shape:
            raise ValueError(
                f"{p.view_id}: candidate {a.shape} and reference {b.shape} differ in size"
            )
        rows.append(
            {
                "tree_id": p.tree_id,
                "view_id": p.view_id,
                "view_slot": _slot(p.view_id),
                "iou": iou(a, b),
                "dice": dice(a, b),
            }
        )
    out = pd.DataFrame(rows, columns=["tree_id", "view_id", "view_slot", "iou", "dice"])
    if groups is not None:
        out = out.merge(groups[["tree_id", "site_id"]], on="tree_id", how="left")
    else:
        out["site_id"] = None
    return out


def summarise_scores(per_view: pd.DataFrame) -> pd.DataFrame:
    """Aggregate table: overall, by site and by view slot (no per-tree values)."""

    def agg(df: pd.DataFrame, level: str, key: str) -> dict:
        v = df["iou"].dropna().to_numpy(dtype=float)
        d = df["dice"].dropna().to_numpy(dtype=float)
        return {
            "level": level,
            "key": key,
            "n_views": int(v.size),
            "iou_mean": float(v.mean()) if v.size else np.nan,
            "iou_median": float(np.median(v)) if v.size else np.nan,
            "iou_p10": float(np.percentile(v, 10)) if v.size else np.nan,
            "dice_mean": float(d.mean()) if d.size else np.nan,
            "share_iou_ge_0_8": float((v >= 0.8).mean()) if v.size else np.nan,
        }

    rows = [agg(per_view, "overall", "all")]
    if per_view["site_id"].notna().any():
        rows += [agg(g, "site", str(k)) for k, g in per_view.groupby("site_id")]
    rows += [
        agg(g, "view_slot", str(int(k)))
        for k, g in per_view.dropna(subset=["view_slot"]).groupby("view_slot")
    ]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
