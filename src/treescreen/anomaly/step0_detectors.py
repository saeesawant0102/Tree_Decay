"""Sound-training-only detector preparation for Stage 1 (K3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from treescreen.anomaly.classical import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    PercentileScorer,
    UnentangledDetector,
)
from treescreen.anomaly.sound import SoundViewSet
from treescreen.interfaces.model import TrainData


def fit_sound_detector(train: TrainData, kind: str, *, heldback_fraction: float = 0.25):
    """Fit scaling, detector and percentile reference on disjoint sound train trees.

    Returned scorer is intended for feature/gate integration, not a tree model.
    Missing or unusable views are excluded, and never imputed for this detector.
    """
    factories = {
        "mahalanobis": MahalanobisDetector,
        "classical_ae": ClassicalAutoencoder,
        "unentangled": UnentangledDetector,
    }
    if kind not in factories:
        raise ValueError("unknown detector kind")
    if train.feature_views is None or len(train.cue_order) != 4:
        raise ValueError("four per-view cues are required")
    if not 0 < heldback_fraction < 1:
        raise ValueError("heldback_fraction must be between zero and one")
    ids = list(train.tree_ids)
    if len(set(ids)) != len(ids) or not train.y.index.is_unique:
        raise ValueError("training IDs and labels must be unique")
    y = train.y.loc[ids]
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise ValueError("training labels must be binary")
    sound_ids = sorted(y.index[y.eq(0)].astype(str))
    cols = [f"cue_{cue}" for cue in train.cue_order]
    rows = train.feature_views.loc[
        train.feature_views.tree_id.isin(sound_ids) & train.feature_views["mask"].eq(True),
        ["tree_id", *cols],
    ].copy()
    x = rows[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    rows = rows.loc[np.isfinite(x).all(axis=1)]
    available = sorted(rows.tree_id.astype(str).unique())
    if len(available) < 4:
        raise ValueError("at least four sound training trees with valid views are required")
    rng = np.random.default_rng(train.seed)
    shuffled = np.asarray(available)[rng.permutation(len(available))]
    n_hold = max(1, min(len(available) - 2, int(round(len(available) * heldback_fraction))))
    held = tuple(sorted(shuffled[:n_hold]))
    fitted = tuple(sorted(shuffled[n_hold:]))
    fit_x = rows.loc[rows.tree_id.isin(fitted), cols].to_numpy(dtype=float)
    held_x = rows.loc[rows.tree_id.isin(held), cols].to_numpy(dtype=float)
    split = SoundViewSet(fit_x, held_x, fitted, held)
    detector = factories[kind]().fit(split, seed=train.seed)
    scorer = PercentileScorer().fit(detector.distance(held_x))
    return detector, scorer, split
