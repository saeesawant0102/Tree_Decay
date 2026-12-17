"""Estimate ArborSonic defect area (%) from time-of-flight features, and label trees.

Used for trees whose projects have raw measurements but no defect-area value (Mašťov).
Method (developed and checked on 14 Dec 2026; see docs/datasets/hrdina_aidecay.md):

1. Layer model: ridge regression on the time-of-flight features and their squares,
   features standardised on the training data, penalty chosen by inner grouped CV.
2. Tree value: maximum predicted % over scanned heights (same rule as the labels).
3. Re-scaling: isotonic regression from out-of-fold tree predictions to known tree %.
   Ridge shrinks high values; this puts estimates back on the defect-area scale.
4. Label rule: ``decayed`` if the re-scaled value is >= 30 % AND the author's subjective
   severity (read from the same tomograms) is >= 2; ``sound`` if both are below;
   otherwise ``uncertain`` (kept out of the primary analysis).

All validation is grouped by spatial block, so no block is in both training and test.

Only trees in the author's sheet (``Trees-info.xlsx``) train or receive labels
(``sheet_only``). This keeps out the playground scans (``Tomograf-hriste``, 8 scan IDs),
which the author said to ignore because rain affected them, and any ID that is not in the
sheet (for example an early reading with a mistyped date).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = "fr50 fr55 fr60 fr65 fr70 fr75 fr80 fr85 fr90 q10 q25 q50 fr07 longr shortr".split()
LAMBDAS = (0.1, 1, 3, 10, 30, 100, 300, 1000)
THRESHOLD = 30.0


def sheet_only(frame: pd.DataFrame, sheet_ids) -> pd.DataFrame:
    """Rows whose ``tree_id`` is in the author's tree sheet (case-insensitive)."""
    ids = {str(s).strip().lower() for s in sheet_ids}
    return frame[frame["tree_id"].astype(str).str.strip().str.lower().isin(ids)]


def design(df: pd.DataFrame) -> np.ndarray:
    """Base features, the long/short ray ratio, and their squares."""
    x = df[list(BASE_FEATURES)].to_numpy(dtype=float)
    ratio = (df["longr"] / df["shortr"]).to_numpy(dtype=float)[:, None]
    x = np.hstack([x, ratio])
    return np.hstack([x, x**2])


def match_layers(layers: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Attach known layer % to feature rows by height (cm).

    ``labels`` needs tree_id and layers_height_m_pct ("1.5m:69.0 0.5m:70.0"). A label with an
    unknown height matches only when the tree has exactly one layer on both sides.
    """
    known: list[tuple[str, float | None, float]] = []
    for _, r in labels.iterrows():
        for part in str(r.get("layers_height_m_pct", "") or "").split():
            h, _, v = part.partition("m:")
            try:
                pct = float(v)
            except ValueError:
                continue
            try:
                height = round(float(h) * 100)
            except ValueError:
                height = None
            known.append((r.tree_id, height, pct))
    rows = []
    by_tree = {t: g for t, g in layers.groupby("tree_id")}
    k_by_tree: dict[str, list] = {}
    for t, h, p in known:
        k_by_tree.setdefault(t, []).append((h, p))
    for t, ks in k_by_tree.items():
        g = by_tree.get(t)
        if g is None:
            continue
        for h, p in ks:
            if h is None:
                hit = g if (len(g) == 1 and len(ks) == 1) else g.iloc[0:0]
            else:
                hit = g[(g.height_cm - h).abs() < 1]
            if len(hit) == 1:
                rows.append({**hit.iloc[0].to_dict(), "pct": p})
    return pd.DataFrame(rows)


def _group_folds(blocks: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.unique(blocks)
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {b: int(i % k) for b, i in zip(uniq, order, strict=True)}
    return np.array([fold_of[b] for b in blocks])


def _ridge(lam: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=lam))


def _tree_max(train: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    return (
        train.assign(pred=pred)
        .groupby("tree_id")
        .agg(y=("pct", "max"), p=("pred", "max"), block=("block", "first"))
    )


@dataclass
class FittedLabeller:
    model: object
    lam: float
    iso: IsotonicRegression

    def predict_layers(self, layers: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(design(layers)), 0, 100)

    def tree_estimates(self, layers: pd.DataFrame) -> pd.Series:
        raw = layers.assign(p=self.predict_layers(layers)).groupby("tree_id").p.max()
        return pd.Series(self.iso.predict(raw.to_numpy()), index=raw.index)


def fit_layer_model(train: pd.DataFrame, seed: int = 7):
    """Ridge with the penalty chosen by inner 4-fold grouped CV (MAE)."""
    folds = _group_folds(train.block.to_numpy(), 4, seed)
    x, y = design(train), train.pct.to_numpy()
    best = None
    for lam in LAMBDAS:
        err = 0.0
        for k in range(4):
            tr, te = folds != k, folds == k
            if not tr.any() or not te.any():
                continue
            m = _ridge(lam).fit(x[tr], y[tr])
            err += float(np.abs(np.clip(m.predict(x[te]), 0, 100) - y[te]).sum())
        if best is None or err < best[1]:
            best = (lam, err)
    return _ridge(best[0]).fit(x, y), best[0]


def out_of_fold(train: pd.DataFrame, k: int = 5, seed: int = 1) -> np.ndarray:
    folds = _group_folds(train.block.to_numpy(), k, seed)
    pred = np.full(len(train), np.nan)
    for f in range(k):
        tr, te = folds != f, folds == f
        m, _ = fit_layer_model(train[tr])
        pred[te] = np.clip(m.predict(design(train[te])), 0, 100)
    return pred


def fit_labeller(train: pd.DataFrame) -> FittedLabeller:
    """Final layer model on all rows + isotonic re-scaling learned from out-of-fold trees."""
    trees = _tree_max(train, out_of_fold(train))
    iso = IsotonicRegression(y_min=0, y_max=100, out_of_bounds="clip").fit(trees.p, trees.y)
    model, lam = fit_layer_model(train)
    return FittedLabeller(model=model, lam=lam, iso=iso)


def evaluate(train: pd.DataFrame, severity: pd.Series | None = None, repeats: int = 5) -> dict:
    """Grouped CV of the whole procedure (layer model + re-scaling fitted in training only)."""
    out = {
        "layer_mae": [],
        "tree_mae": [],
        "sens": [],
        "spec": [],
        "concordant_share": [],
        "concordant_acc": [],
    }
    for rep in range(repeats):
        folds = _group_folds(train.block.to_numpy(), 5, 100 + rep)
        rows = []
        for f in range(5):
            tr, te = train[folds != f], train[folds == f]
            lab = fit_labeller(tr)
            layer_pred = lab.predict_layers(te)
            out["layer_mae"].append(float(np.abs(layer_pred - te.pct).mean()))
            est = lab.tree_estimates(te)
            truth = te.groupby("tree_id").pct.max()
            rows.append(pd.DataFrame({"est": est, "y": truth}))
        t = pd.concat(rows)
        y, p = t.y >= THRESHOLD, t.est >= THRESHOLD
        out["tree_mae"].append(float((t.est - t.y).abs().mean()))
        out["sens"].append(float((p & y).sum() / max(1, y.sum())))
        out["spec"].append(float((~p & ~y).sum() / max(1, (~y).sum())))
        if severity is not None:
            s = severity.reindex(t.index)
            ok = s.notna()
            agree = (s[ok] >= 2) == p[ok]
            out["concordant_share"].append(float(agree.mean()))
            out["concordant_acc"].append(float((p[ok][agree] == y[ok][agree]).mean()))
    return {k: round(float(np.mean(v)), 3) for k, v in out.items() if v}


def label_trees(estimates: pd.Series, severity: pd.Series) -> pd.DataFrame:
    """Agreement rule between re-scaled estimate and severity (0–3)."""
    df = pd.DataFrame(
        {"estimate_pct": estimates.round(1), "severity": severity.reindex(estimates.index)}
    )
    est_pos = df.estimate_pct >= THRESHOLD
    sev_pos = df.severity >= 2
    df["status"] = np.where(
        df.severity.isna(), "uncertain", np.where(est_pos == sev_pos, "concordant", "uncertain")
    )
    df["y30"] = np.where(df.status == "concordant", est_pos.astype(int), np.nan)
    return df
