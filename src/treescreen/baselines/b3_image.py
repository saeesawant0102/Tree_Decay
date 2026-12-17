"""Baseline B3 (task V5): frozen image embeddings + covariates, written to the Step 0 interface.

Per training fold (everything learned from training trees only):

1. tree embedding = mean of its view embeddings; trees without a usable view get the training
   mean plus a ``no_image`` indicator;
2. covariates: DBH and height (training median + missing indicator), conifer 0/1;
3. standardise, PCA on the embedding block (``n = min(max_components, n_train - 1, D)``),
   logistic regression;
4. ``C`` chosen from ``c_grid`` by mean inner-fold ROC-AUC (inner folds from ``folds.csv``);
   ties go to the smaller C (stronger regularisation). Then refit on all training trees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from treescreen.interfaces.model import TestData, TrainData


class B3EmbeddingCovariates:
    model_id = "B3"

    def __init__(
        self, c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0), max_components: int = 16
    ) -> None:
        self.c_grid = c_grid
        self.max_components = max_components

    # ---- feature building (statistics learned in _learn_stats, from training trees only)
    def _emb_cols(self, emb: pd.DataFrame | None) -> list[str]:
        return [] if emb is None else [c for c in emb.columns if c.startswith("emb_")]

    def _tree_embeddings(self, emb: pd.DataFrame | None, ids: list[str]) -> pd.DataFrame:
        cols = self.emb_cols_
        if emb is None or not cols:
            return pd.DataFrame(np.nan, index=ids, columns=cols)
        return emb.groupby("tree_id")[cols].mean().reindex(ids)

    def _learn_stats(self, ctx: pd.DataFrame, temb: pd.DataFrame) -> None:
        self.emb_mean_ = temb.mean().fillna(0.0)
        self.dbh_fill_ = float(pd.to_numeric(ctx["dbh_cm"], errors="coerce").median())
        self.h_fill_ = float(pd.to_numeric(ctx["height_m"], errors="coerce").median())

    def _matrix(self, ctx: pd.DataFrame, temb: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        no_img = (
            temb.isna().all(axis=1).to_numpy(dtype=float) if temb.shape[1] else np.ones(len(ctx))
        )
        e = (
            temb.fillna(self.emb_mean_).to_numpy(dtype=float)
            if temb.shape[1]
            else np.zeros((len(ctx), 0))
        )
        dbh = pd.to_numeric(ctx["dbh_cm"], errors="coerce")
        h = pd.to_numeric(ctx["height_m"], errors="coerce")
        cov = np.column_stack(
            [
                dbh.fillna(self.dbh_fill_),
                dbh.isna(),
                h.fillna(self.h_fill_),
                h.isna(),
                ctx["leaf_type"].eq("conifer"),
                no_img,
            ]
        ).astype(float)
        return e, cov

    def _fit_core(self, e: np.ndarray, cov: np.ndarray, y: np.ndarray, c: float, seed: int):
        sc_e = StandardScaler().fit(e) if e.shape[1] else None
        n_comp = int(min(self.max_components, max(1, len(y) - 1), e.shape[1])) if e.shape[1] else 0
        pca = PCA(n_components=n_comp, random_state=seed).fit(sc_e.transform(e)) if n_comp else None
        z = self._transform(e, sc_e, pca)
        sc_all = StandardScaler().fit(np.column_stack([z, cov]))
        lr = LogisticRegression(C=c, max_iter=2000).fit(
            sc_all.transform(np.column_stack([z, cov])), y
        )
        return sc_e, pca, sc_all, lr

    @staticmethod
    def _transform(e, sc_e, pca) -> np.ndarray:
        if pca is None:
            return np.zeros((len(e), 0))
        return pca.transform(sc_e.transform(e))

    def _predict(self, core, e, cov) -> np.ndarray:
        sc_e, pca, sc_all, lr = core
        x = sc_all.transform(np.column_stack([self._transform(e, sc_e, pca), cov]))
        return lr.predict_proba(x)[:, 1]

    # ---- interface
    def fit(self, train: TrainData) -> B3EmbeddingCovariates:
        ids = list(train.tree_ids)
        self.emb_cols_ = self._emb_cols(train.embeddings)
        ctx = train.context.loc[ids]
        temb = self._tree_embeddings(train.embeddings, ids)
        y = train.y.loc[ids].to_numpy(dtype=int)
        folds = train.inner_folds.loc[ids].to_numpy(dtype=int)

        best_c, best_auc = self.c_grid[0], -np.inf
        for c in self.c_grid:
            aucs = []
            for j in np.unique(folds):
                tr, va = folds != j, folds == j
                if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
                    continue
                self._learn_stats(ctx.iloc[tr], temb.iloc[tr])
                e_tr, cov_tr = self._matrix(ctx.iloc[tr], temb.iloc[tr])
                e_va, cov_va = self._matrix(ctx.iloc[va], temb.iloc[va])
                core = self._fit_core(e_tr, cov_tr, y[tr], c, train.seed)
                aucs.append(roc_auc_score(y[va], self._predict(core, e_va, cov_va)))
            score = float(np.mean(aucs)) if aucs else -np.inf
            if score > best_auc + 1e-12:
                best_c, best_auc = c, score
        self.c_ = best_c
        self.inner_auc_ = best_auc
        self._learn_stats(ctx, temb)
        e, cov = self._matrix(ctx, temb)
        self.core_ = self._fit_core(e, cov, y, best_c, train.seed)
        return self

    def score(self, test: TestData) -> pd.Series:
        ids = list(test.tree_ids)
        e, cov = self._matrix(test.context.loc[ids], self._tree_embeddings(test.embeddings, ids))
        return pd.Series(self._predict(self.core_, e, cov), index=ids)
