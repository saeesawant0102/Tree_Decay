"""Score feature rows without filling missing or unusable cues."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .sound import CUES


def score_views(detector, scorer, views: pd.DataFrame) -> pd.DataFrame:
    if views.view_id.isna().any() or views.view_id.duplicated().any():
        raise ValueError("view IDs must be unique and non-null")
    x = views.loc[:, list(CUES)].to_numpy(dtype=np.float64)
    valid = views["mask"].eq(True).to_numpy() & np.isfinite(x).all(axis=1)
    result = pd.DataFrame({"view_id": views.view_id.to_numpy(), "detector": detector.name})
    result["distance"] = np.nan
    result["rho"] = np.nan
    if valid.any():
        distances = detector.distance(x[valid])
        result.loc[valid, "distance"] = distances
        result.loc[valid, "rho"] = scorer.transform(distances)
    return result


def sensitivity_audit(detector, heldback_views: np.ndarray) -> pd.DataFrame:
    """Report discrimination for ±3 fitting SD shifts; no pass threshold assumed."""
    x = np.asarray(heldback_views, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected nonempty finite (N,4) heldback array")
    base = detector.distance(x)
    records = []
    for j, cue in enumerate(CUES):
        for sign in (-1, 1):
            shifted = x.copy()
            shifted[:, j] += sign * 3 * detector.scale_[j]
            scores = np.concatenate((base, detector.distance(shifted)))
            auc = roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(x))], scores)
            records.append({"cue": cue, "shift_sd": sign * 3, "auc": float(auc)})
    return pd.DataFrame(records)
