"""Cue repeatability across different 6-view draws of the same tree (task V4).

Hrdina's photos form ~3 rings around each tree, so the ingest step can pick a different
6-view set per ring (``scripts/15_ingest_hrdina.py --ring k``), giving several *draws* per
tree. A useful cue should give similar tree-level values in every draw.

For each cue the tree-level value in a draw is the quality-weighted mean of the finite view
values (unweighted when all q are 0 is impossible: such views carry NaN). Per cue we report,
on trees with a value in every draw (balanced design):

* ``icc1``  one-way random-effects ICC(1,1) = (MSB - MSW) / (MSB + (k - 1) MSW)
* ``within_sd`` = sqrt(MSW) (draw-to-draw noise) and ``between_sd`` (tree-to-tree spread)
* ``n_trees`` and ``n_draws``

These are label-free checks; the acceptable ICC is set in the analysis plan, not here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RESULT_COLUMNS = ["cue", "n_trees", "n_draws", "icc1", "within_sd", "between_sd", "grand_mean"]


def tree_level_cues(feature_views: pd.DataFrame, cues: tuple[str, ...]) -> pd.DataFrame:
    """One row per tree: quality-weighted mean of finite view values per cue."""
    rows = []
    for tid, g in feature_views.groupby("tree_id", sort=True):
        row = {"tree_id": tid}
        for c in cues:
            v = g[f"cue_{c}"].to_numpy(dtype=float)
            q = g[f"q_{c}"].to_numpy(dtype=float)
            ok = np.isfinite(v) & (q > 0)
            row[c] = float(np.average(v[ok], weights=q[ok])) if ok.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=["tree_id", *cues])


def icc1(values: np.ndarray) -> tuple[float, float, float]:
    """ICC(1,1), within SD, between SD for an (n_trees, k_draws) array without NaN."""
    x = np.asarray(values, dtype=float)
    n, k = x.shape
    if n < 2 or k < 2:
        return math.nan, math.nan, math.nan
    tree_means = x.mean(axis=1)
    grand = x.mean()
    msb = k * ((tree_means - grand) ** 2).sum() / (n - 1)
    msw = ((x - tree_means[:, None]) ** 2).sum() / (n * (k - 1))
    denom = msb + (k - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else math.nan
    between_var = max(0.0, (msb - msw) / k)
    return float(icc), float(math.sqrt(msw)), float(math.sqrt(between_var))


def cue_repeatability(draws: dict[str, pd.DataFrame], cues: tuple[str, ...]) -> pd.DataFrame:
    """``draws`` maps a draw name to its features_views table (same cue set)."""
    if len(draws) < 2:
        raise ValueError("need at least two draws")
    per_draw = {name: tree_level_cues(fv, cues).set_index("tree_id") for name, fv in draws.items()}
    rows = []
    for c in cues:
        wide = pd.concat({name: t[c] for name, t in per_draw.items()}, axis=1).dropna()
        icc, wsd, bsd = icc1(wide.to_numpy()) if len(wide) else (math.nan,) * 3
        rows.append(
            {
                "cue": c,
                "n_trees": int(len(wide)),
                "n_draws": len(draws),
                "icc1": icc,
                "within_sd": wsd,
                "between_sd": bsd,
                "grand_mean": float(wide.to_numpy().mean()) if len(wide) else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
