"""Grouped held-out shortcut probe; never supplies site or season to decay models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from treescreen.interfaces.formats import check_no_banned_inputs


def grouped_shortcut_probe(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> dict:
    """Predict site or season from tree-level image features using held-out groups.

    Inputs must share the same unique tree index. Labels here are site or survey
    period, never decay labels. No success threshold is implied or selected.
    """
    if features.empty or not features.index.is_unique or features.columns.duplicated().any():
        raise ValueError("features need unique tree IDs and columns")
    check_no_banned_inputs(features, "shortcut-probe features")
    if not all(str(col).startswith(("cue_", "emb_")) for col in features.columns):
        raise ValueError("probe inputs must be named cue_* or emb_* image features")
    if not target.index.equals(features.index) or not groups.index.equals(features.index):
        raise ValueError("features, target and groups must have identical ordered indexes")
    if target.isna().any() or groups.isna().any():
        raise ValueError("target and groups cannot be missing")
    if not all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes):
        raise ValueError("image features must be numeric")
    x = features.to_numpy(dtype=float)
    if np.isinf(x).any():
        raise ValueError("infinite features are not supported")
    if n_splits < 2 or groups.nunique() < n_splits:
        raise ValueError("at least n_splits distinct groups are required")
    y, g = target.astype(str).to_numpy(), groups.astype(str).to_numpy()
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, g)):
        if np.isnan(x[tr]).all(axis=0).any():
            raise ValueError("a feature is entirely missing in a training fold")
        if len(np.unique(y[tr])) < 2:
            raise ValueError("a training fold has fewer than two target classes")
        model = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ).fit(x[tr], y[tr])
        for idx, prediction in zip(te, model.predict(x[te]), strict=True):
            rows.append(
                {
                    "tree_id": features.index[idx],
                    "fold": fold,
                    "target": y[idx],
                    "prediction": prediction,
                }
            )
    predictions = pd.DataFrame(rows).set_index("tree_id").loc[features.index]
    return {
        "predictions": predictions,
        "accuracy": float(accuracy_score(predictions.target, predictions.prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(predictions.target, predictions.prediction)
        ),
        "n_splits": n_splits,
        "seed": seed,
    }
