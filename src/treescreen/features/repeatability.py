"""Pilot repeatability (P2-T10; DR-45, DR-65, DR-71).

* Test-retest SD of tau: views of the same (tree, view_slot) captured in two or more sessions.
  Pooled within-view SD  = sqrt( sum_g sum_i (tau_gi - mean_g)^2 / sum_g (n_g - 1) ).
* Segmentation overlap: IoU and Dice of automatic trunk/cue/sealed masks against manual
  reference masks (annotations/masks, DR-45 proposal).

Decision helper for DR-14: tau is *recommended* for exclusion when the pooled SD exceeds
a tolerance fixed in advance (DR-65). If no tolerance has been set, the result is
"undecided" — this module never changes the model configuration by itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TauRepeatability:
    pooled_sd: float
    n_groups: int  # (tree, slot) groups with >= 2 valid sessions
    n_measurements: int
    units: str
    per_group: pd.DataFrame


def tau_test_retest(all_session_views: pd.DataFrame) -> TauRepeatability:
    """Pooled within-(tree, view_slot) SD of tau across sessions."""
    v = all_session_views[
        all_session_views["thermal_valid"].astype(bool) & all_session_views["cue_tau"].notna()
    ]
    groups = v.groupby([v["tree_id"].astype(str), v["view_slot"].astype(int)])["cue_tau"]
    stats = groups.agg(["count", "mean", "std"]).reset_index()
    stats = stats[stats["count"] >= 2]
    calibrated = bool(v["tau_is_calibrated"].astype(bool).all()) if not v.empty else False
    units = "K" if calibrated else "relative raw thermal units"
    if stats.empty:
        return TauRepeatability(float("nan"), 0, 0, units, stats)
    ss = ((stats["count"] - 1) * stats["std"] ** 2).sum()
    dof = (stats["count"] - 1).sum()
    return TauRepeatability(
        float(math.sqrt(ss / dof)), int(len(stats)), int(stats["count"].sum()), units, stats
    )


def tau_repeatability_decision(
    pooled_sd: float, tolerance: float | None
) -> Literal[
    "include_tau", "recommend_exclude_tau", "undecided_tolerance_not_set", "undecided_no_data"
]:
    """DR-14 helper. The tolerance must be fixed BEFORE looking at pilot results (DR-65)."""
    if not math.isfinite(pooled_sd):
        return "undecided_no_data"
    if tolerance is None:
        return "undecided_tolerance_not_set"
    return "include_tau" if pooled_sd <= tolerance else "recommend_exclude_tau"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = np.count_nonzero(a | b)
    return float("nan") if union == 0 else float(np.count_nonzero(a & b)) / union


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    total = np.count_nonzero(a) + np.count_nonzero(b)
    return float("nan") if total == 0 else 2.0 * np.count_nonzero(a & b) / total


def segmentation_overlap(
    auto: dict[str, dict[str, np.ndarray]], manual: dict[str, dict[str, np.ndarray]]
) -> pd.DataFrame:
    """IoU/Dice per (view_id, kind) for views present in both dicts.

    Both dicts map view_id -> {kind: bool mask}. Kinds: trunk, cue, sealed.
    """
    rows = []
    for vid in sorted(set(auto) & set(manual)):
        for kind in sorted(set(auto[vid]) & set(manual[vid])):
            a, m = auto[vid][kind], manual[vid][kind]
            if a.shape != m.shape:
                rows.append(
                    {
                        "view_id": vid,
                        "kind": kind,
                        "iou": np.nan,
                        "dice": np.nan,
                        "note": "shape_mismatch",
                    }
                )
                continue
            rows.append(
                {"view_id": vid, "kind": kind, "iou": iou(a, m), "dice": dice(a, m), "note": ""}
            )
    return pd.DataFrame(rows, columns=["view_id", "kind", "iou", "dice", "note"])
