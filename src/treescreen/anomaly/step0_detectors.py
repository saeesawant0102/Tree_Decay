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


def _quantum_autoencoder():
    """QAE for the fold; synthetic data only until DR-31 is approved (checked below)."""
    from treescreen.quantum.qae import QuantumAutoencoder

    return QuantumAutoencoder(allow_unapproved_circuit=True)


def fit_sound_detector(train: TrainData, kind: str, *, heldback_fraction: float = 0.25):
    """Fit scaling, detector and percentile reference on disjoint sound train trees.

    Returned scorer is intended for feature/gate integration, not a tree model.
    Missing or unusable views are excluded, and never imputed for this detector.
    """
    factories = {
        "mahalanobis": MahalanobisDetector,
        "classical_ae": ClassicalAutoencoder,
        "unentangled": UnentangledDetector,
        "quantum_ae": _quantum_autoencoder,
    }
    if kind not in factories:
        raise ValueError("unknown detector kind")
    if kind == "quantum_ae":
        from treescreen.quantum.circuit import require_circuit_approval

        synthetic = train.context["data_provenance"].eq("synthetic").all()
        require_circuit_approval(allow_unapproved=bool(synthetic))
    if train.feature_views is None or len(train.cue_order) != 4 or len(set(train.cue_order)) != 4:
        raise ValueError("four distinct per-view cues are required")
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
    detector.cue_order_ = tuple(train.cue_order)
    scorer = PercentileScorer().fit(detector.distance(held_x))
    return detector, scorer, split


def score_detector_views(
    views: pd.DataFrame,
    *,
    tree_ids: tuple[str, ...],
    cue_order: tuple[str, ...],
    detector,
    scorer,
) -> pd.DataFrame:
    """Score the requested trees' complete views without fitting or filling cues.

    The returned `effective_mask` is false when an input mask is false or any
    required cue is nonfinite. Such rows keep NaN for rho; the gate must use the
    effective mask and preserve its own masked-view behavior.
    """
    if len(cue_order) != 4 or len(set(cue_order)) != 4:
        raise ValueError("exactly four distinct cues are required")
    if getattr(detector, "cue_order_", None) != tuple(cue_order):
        raise ValueError("cue order does not match the fitted detector")
    if not tree_ids or len(set(tree_ids)) != len(tree_ids):
        raise ValueError("requested tree IDs must be nonempty and unique")
    cols = [f"cue_{cue}" for cue in cue_order]
    required = {"tree_id", "view_id", "view_slot", "mask", *cols}
    if not required.issubset(views.columns):
        raise ValueError("view table is missing required fields")
    rows = views.loc[views.tree_id.isin(tree_ids)].copy()
    if set(rows.tree_id) != set(tree_ids):
        raise ValueError("view table does not cover the requested trees")
    if rows.view_id.isna().any() or rows.view_id.duplicated().any():
        raise ValueError("requested view IDs must be non-null and unique")
    if rows.duplicated(["tree_id", "view_slot"]).any():
        raise ValueError("duplicate view slot for a tree")
    if not rows["mask"].isin([True, False]).all():
        raise ValueError("view masks must be boolean")
    x = rows[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    usable = rows["mask"].eq(True).to_numpy() & np.isfinite(x).all(axis=1)
    result = rows[["tree_id", "view_id", "view_slot"]].copy()
    result["effective_mask"] = usable
    result["rho"] = np.nan
    if usable.any():
        rho = np.asarray(scorer.transform(detector.distance(x[usable])), dtype=float)
        if rho.shape != (int(usable.sum()),) or not np.isfinite(rho).all():
            raise ValueError("detector produced invalid scores")
        if ((rho < 0) | (rho > 1)).any():
            raise ValueError("detector percentiles must lie in [0, 1]")
        result.loc[usable, "rho"] = rho
    return result.reset_index(drop=True)
