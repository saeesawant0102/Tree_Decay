"""Fold-local Stage 1 baselines for the shared TreeModel interface.

These are fixed-configuration development models, not a registered search or a
claim of real-data validation. All preprocessing is fitted on training trees.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from treescreen.interfaces.model import TestData, TrainData

_CATEGORIES = ("genus", "leaf_type")
_NUMERIC = ("height_m", "dbh_cm")


class Stage1Baseline:
    """B1cov, B1 or B2. The runner must instantiate a fresh model per fold."""

    def __init__(
        self,
        model_id: str = "B1cov",
        *,
        c_reg: float = 1.0,
        max_leaf_nodes: int | None = None,
        class_weight: str | None = None,
    ):
        if model_id not in {"B1cov", "B1", "B2"}:
            raise ValueError("model_id must be B1cov, B1 or B2")
        if not np.isfinite(c_reg) or c_reg <= 0:
            raise ValueError("c_reg must be finite and positive")
        if max_leaf_nodes is not None and (
            isinstance(max_leaf_nodes, bool)
            or not isinstance(max_leaf_nodes, int)
            or max_leaf_nodes < 2
        ):
            raise ValueError("max_leaf_nodes must be an integer of at least two")
        if class_weight not in {None, "balanced"}:
            raise ValueError("class_weight must be None or 'balanced'")
        self.model_id, self.c_reg = model_id, c_reg
        # "balanced" gives a ranking score whose level does not follow the decay rate of the
        # training fold (docs/model_spec.md §6); it is then not a probability.
        self.class_weight = class_weight
        self.max_leaf_nodes = max_leaf_nodes

    def _frame(self, data: TrainData | TestData) -> pd.DataFrame:
        ids = list(data.tree_ids)
        if len(ids) != len(set(ids)) or not data.context.index.is_unique:
            raise ValueError("tree IDs and context index must be unique")
        frame = data.context.loc[ids, [*_CATEGORIES, *_NUMERIC]].copy()
        for col in _CATEGORIES:
            frame[col] = frame[col].where(frame[col].notna(), np.nan)
        for col in _NUMERIC:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        if self.model_id != "B1cov":
            if data.feature_views is None or not data.cue_order:
                raise ValueError("B1 and B2 require per-view cues and a cue order")
            if tuple(data.cue_order) != self.cue_order_:
                raise ValueError("cue order differs from training")
            cols = [f"cue_{cue}" for cue in data.cue_order]
            views = data.feature_views
            selected = views.loc[
                views.tree_id.isin(ids) & views["mask"].eq(True), ["tree_id", *cols]
            ].copy()
            for col in cols:
                selected[col] = pd.to_numeric(selected[col], errors="raise")
            agg = selected.groupby("tree_id", sort=False)[cols].median()
            frame = frame.join(agg, how="left")
        numbers = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if np.isinf(numbers).any():
            raise ValueError("infinite input values are not allowed")
        return frame

    def fit(self, train: TrainData) -> Stage1Baseline:
        self.cue_order_ = tuple(train.cue_order)
        frame = self._frame(train)
        y = train.y.loc[list(train.tree_ids)].to_numpy()
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("training fold must contain both binary classes")
        numeric = [*_NUMERIC]
        if self.model_id != "B1cov":
            numeric += [f"cue_{cue}" for cue in self.cue_order_]
        # Refuse an entirely empty training column: its imputation is not defined.
        if frame.loc[:, numeric].isna().all().any():
            raise ValueError("a numeric feature is missing for all training trees")
        self.preprocessor_ = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                    ),
                    numeric,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    list(_CATEGORIES),
                ),
            ],
            sparse_threshold=0,
        )
        x = self.preprocessor_.fit_transform(frame)
        if self.model_id == "B2":
            self.models_ = [
                HistGradientBoostingClassifier(
                    random_state=train.seed,
                    max_leaf_nodes=self.max_leaf_nodes or 31,
                    class_weight=self.class_weight,
                ),
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=train.seed,
                    n_jobs=1,
                    max_leaf_nodes=self.max_leaf_nodes,
                    class_weight=self.class_weight,
                ),
            ]
        else:
            self.models_ = [
                LogisticRegression(
                    C=self.c_reg,
                    random_state=train.seed,
                    max_iter=1000,
                    class_weight=self.class_weight,
                )
            ]
        for model in self.models_:
            model.fit(x, y)
        return self

    def score(self, test: TestData) -> pd.Series:
        x = self.preprocessor_.transform(self._frame(test))
        values = np.mean([model.predict_proba(x)[:, 1] for model in self.models_], axis=0)
        return pd.Series(values, index=list(test.tree_ids), dtype=float)


def make_baseline_spec(model_id: str, candidates: list[dict], *, class_weight: str | None = None):
    """Create explicit candidates for Saee's nested runner; no grid is pre-approved.

    The runner enforces equal candidate budgets and selects on inner folds. Callers
    must supply the choices agreed for the analysis instead of guessing defaults.
    """
    from treescreen.pipeline.cv_runner import ModelSpec

    if model_id not in {"B1cov", "B1", "B2"} or not candidates:
        raise ValueError("a known model and at least one candidate are required")
    allowed = {"max_leaf_nodes"} if model_id == "B2" else {"c_reg"}
    if any(not isinstance(cfg, dict) or set(cfg) != allowed for cfg in candidates):
        raise ValueError(f"each {model_id} candidate must contain exactly {sorted(allowed)}")
    for cfg in candidates:
        Stage1Baseline(
            model_id, class_weight=class_weight, **cfg
        )  # validate values before passing to the runner
    return ModelSpec(
        model_id=model_id,
        candidates=tuple(
            partial(Stage1Baseline, model_id, class_weight=class_weight, **cfg)
            for cfg in candidates
        ),
        candidate_configs=tuple(dict(cfg) for cfg in candidates),
        is_probability=class_weight is None,
    )
