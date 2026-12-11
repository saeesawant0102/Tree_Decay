"""Fold-local tabular baselines. Aggregation and hyperparameters are provisional."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .sound import CUES


def aggregate_tree_features(views: pd.DataFrame, trees: pd.DataFrame, *, covariates: list[str]):
    """Median valid view cues per tree and join selected numeric tree covariates.

    Trees lacking a complete view or any requested covariate are omitted and
    returned explicitly. This provisional DR-57 rule does not fit imputation.
    """
    if trees.tree_id.isna().any() or trees.tree_id.duplicated().any():
        raise ValueError("tree IDs must be unique and non-null")
    if len(set(covariates)) != len(covariates) or set(covariates) & {"tree_id", *CUES}:
        raise ValueError("covariate names must be unique and distinct from cue names")
    x = views.loc[:, list(CUES)].to_numpy(dtype=float)
    valid = views["mask"].eq(True).to_numpy() & np.isfinite(x).all(axis=1)
    medians = views.loc[valid, ["tree_id", *CUES]].groupby("tree_id", sort=True).median()
    result = trees.loc[:, ["tree_id", *covariates]].join(medians, on="tree_id", how="left")
    columns = [*CUES, *covariates]
    values = result.loc[:, columns].to_numpy(dtype=float)
    keep = np.isfinite(values).all(axis=1)
    return (
        result.loc[keep, ["tree_id", *columns]].reset_index(drop=True),
        result.loc[~keep, "tree_id"].tolist(),
    )


class TabularBaselines:
    """Fit only on caller-provided training trees; caller controls nested CV.

    Input rows must already be one per tree with finite numeric features, and
    any aggregation or imputation must be fitted inside the training fold.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, x, y, sample_weight=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        if x.ndim != 2 or y.ndim != 1 or not np.isfinite(x).all() or len(x) != len(y):
            raise ValueError("x must be finite, two-dimensional and aligned with y")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("training labels must contain both binary classes")
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float)
            if (
                sample_weight.shape != (len(y),)
                or not np.isfinite(sample_weight).all()
                or (sample_weight <= 0).any()
            ):
                raise ValueError("weights must be finite, positive and aligned")
        self.scaler_ = StandardScaler().fit(x, sample_weight=sample_weight)
        self.logistic_ = LogisticRegression(random_state=self.seed, max_iter=1000)
        self.boost_ = HistGradientBoostingClassifier(random_state=self.seed)
        self.forest_ = RandomForestClassifier(n_estimators=100, random_state=self.seed, n_jobs=1)
        self.logistic_.fit(self.scaler_.transform(x), y, sample_weight=sample_weight)
        self.boost_.fit(x, y, sample_weight=sample_weight)
        self.forest_.fit(x, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("x must be finite and two-dimensional")
        b1 = self.logistic_.predict_proba(self.scaler_.transform(x))[:, 1]
        b2 = (self.boost_.predict_proba(x)[:, 1] + self.forest_.predict_proba(x)[:, 1]) / 2
        return {"B1": b1, "B2": b2}


def run_baseline_fold(
    views: pd.DataFrame,
    trees: pd.DataFrame,
    tomography: pd.DataFrame,
    *,
    train_tree_ids: list[str],
    test_tree_ids: list[str],
    covariates: list[str],
    accepted_quality_flags: set[str],
    threshold: float = 0.3,
    seed: int = 0,
    split_kind: str = "block5",
):
    """Fit B1/B2 on eligible train trees and predict the explicit held-out trees.

    Quality and unambiguous tomography must be explicit. Rows lacking a complete
    feature vector or a usable tomography record are reported as omissions.
    This is one fixed-hyperparameter fold, not nested tuning or calibration.
    """
    if not (0 < threshold <= 1) or not accepted_quality_flags:
        raise ValueError("threshold and explicit accepted quality flags are required")
    if split_kind not in {"block5", "lowo"}:
        raise ValueError("split kind must be block5 or lowo")
    train, test = set(train_tree_ids), set(test_tree_ids)
    if (
        not train
        or not test
        or len(train) != len(train_tree_ids)
        or len(test) != len(test_tree_ids)
    ):
        raise ValueError("train and test IDs must be nonempty and unique")
    if train & test:
        raise ValueError("train and test tree IDs must be disjoint")
    all_ids = set(trees.tree_id)
    if not train.union(test).issubset(all_ids):
        raise ValueError("split contains unknown tree IDs")
    if "street_block_id" not in trees.columns:
        raise ValueError("street_block_id is required to validate the spatial split")
    grouped = trees.loc[trees.tree_id.isin(train | test), ["tree_id", "street_block_id"]]
    if (
        grouped.street_block_id.isna().any()
        or grouped.street_block_id.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("all split trees must have a street block")
    train_blocks = set(grouped.loc[grouped.tree_id.isin(train), "street_block_id"].astype(str))
    test_blocks = set(grouped.loc[grouped.tree_id.isin(test), "street_block_id"].astype(str))
    if train_blocks & test_blocks:
        raise ValueError("train and test street blocks must be disjoint")
    if split_kind == "lowo":
        if "ward_id" not in trees.columns:
            raise ValueError("ward_id is required for leave-one-ward-out")
        wards = trees.loc[trees.tree_id.isin(train | test), ["tree_id", "ward_id"]]
        if wards.ward_id.isna().any() or wards.ward_id.astype(str).str.strip().eq("").any():
            raise ValueError("all split trees must have a ward")
        train_wards = set(wards.loc[wards.tree_id.isin(train), "ward_id"].astype(str))
        test_wards = set(wards.loc[wards.tree_id.isin(test), "ward_id"].astype(str))
        if len(test_wards) != 1 or train_wards & test_wards:
            raise ValueError("leave-one-ward-out requires one test ward disjoint from train")
    required = {
        "tree_id",
        "compromised_pct",
        "quality_flag",
        "ambiguous_flag",
        "sampling_probability",
    }
    if not required.issubset(tomography.columns):
        raise ValueError("tomography is missing required eligibility fields")
    if tomography.tree_id.isna().any() or tomography.tree_id.duplicated().any():
        raise ValueError("tomography IDs must be unique and non-null")
    features, omitted = aggregate_tree_features(views, trees, covariates=covariates)
    labels = tomography.loc[tomography.tree_id.isin(train)].copy()
    pct = pd.to_numeric(labels.compromised_pct, errors="coerce")
    p = pd.to_numeric(labels.sampling_probability, errors="coerce")
    valid = (
        pct.between(0, 100)
        & p.gt(0)
        & p.le(1)
        & labels.quality_flag.isin(accepted_quality_flags)
        & labels.ambiguous_flag.eq(False)
    )
    labels = labels.loc[valid, ["tree_id"]].copy()
    labels["target"] = (pct.loc[valid] >= 100 * threshold).astype(int)
    labels["weight"] = 1 / p.loc[valid]
    train_rows = features.loc[features.tree_id.isin(train)].merge(
        labels, on="tree_id", validate="one_to_one"
    )
    test_rows = features.loc[features.tree_id.isin(test)]
    if train_rows.empty or test_rows.empty:
        raise ValueError("no eligible training or test features")
    columns = [*CUES, *covariates]
    model = TabularBaselines(seed=seed).fit(
        train_rows[columns], train_rows.target, train_rows.weight
    )
    predictions = model.predict_proba(test_rows[columns])
    result = pd.DataFrame({"tree_id": test_rows.tree_id.to_numpy(), **predictions})
    return {
        "predictions": result,
        "model": model,
        "train_used": train_rows.tree_id.tolist(),
        "test_used": test_rows.tree_id.tolist(),
        "train_omitted": sorted(train - set(train_rows.tree_id)),
        "test_omitted": sorted(test - set(test_rows.tree_id)),
        "feature_omitted": omitted,
        "feature_columns": columns,
    }
