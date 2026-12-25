"""Per-repeat pooled OOF metrics and probability calibration checks (S4)."""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from treescreen.interfaces import formats as F

DEFAULT_BUDGET = 0.30
DEFAULT_N_BINS = 10


def _validate_binary_y(y_true: Any) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("y_true must be a non-empty 1D finite binary array.")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y_true must contain only binary values 0 and 1.")
    return y.astype(np.int64)


def _validate_scores(scores: Any, n: int) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) != n or not np.isfinite(s).all():
        raise ValueError(f"scores must be a finite 1D array of length {n}.")
    return s


def _validate_probabilities(probs: Any, n: int) -> np.ndarray:
    p = _validate_scores(probs, n)
    if (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("probability outputs must lie in [0, 1].")
    return p


def _budget_count(n: int, budget: float) -> int:
    if not math.isfinite(budget) or budget <= 0.0 or budget > 1.0:
        raise ValueError(f"budget must lie in (0, 1], got {budget!r}")
    return min(n, max(1, math.ceil(budget * n)))


def _expected_tp_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    """Expected true positives in top-k ranked items with uniform random tie breaking."""
    cut_val = float(np.partition(s, len(s) - k)[len(s) - k])
    above = s > cut_val
    tied = s == cut_val
    n_above = int(above.sum())
    tp_above = float(y[above].sum())
    n_tied = int(tied.sum())
    tp_tied = float(y[tied].sum())
    rem = k - n_above
    return tp_above + tp_tied * (rem / n_tied)


def recall_at_budget(
    y_true: Any,
    scores: Any,
    *,
    budget: float = DEFAULT_BUDGET,
) -> float:
    """Tie-aware expected recall within the top ``ceil(budget * N)`` ranked trees."""
    y = _validate_binary_y(y_true)
    s = _validate_scores(scores, len(y))
    k = _budget_count(len(y), budget)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    return float(_expected_tp_at_k(y, s, k) / n_pos)


def precision_at_budget(
    y_true: Any,
    scores: Any,
    *,
    budget: float = DEFAULT_BUDGET,
) -> float:
    """Tie-aware expected precision within the top ``ceil(budget * N)`` ranked trees."""
    y = _validate_binary_y(y_true)
    s = _validate_scores(scores, len(y))
    k = _budget_count(len(y), budget)
    return float(_expected_tp_at_k(y, s, k) / k)


def roc_auc(y_true: Any, scores: Any) -> float:
    """Exact rank-based ROC-AUC matching sklearn when both classes exist; NaN otherwise."""
    y = _validate_binary_y(y_true)
    s = _validate_scores(scores, len(y))
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s, method="average")
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(y_true: Any, scores: Any) -> float:
    """Exact step-wise average precision (PR-AUC) matching sklearn average_precision_score."""
    y = _validate_binary_y(y_true)
    s = _validate_scores(scores, len(y))
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0)
    threshold_idx = np.r_[distinct, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    recalls = tps / n_pos
    precisions = tps / (threshold_idx + 1)
    recall_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recall_prev) * precisions))


def brier_score(y_true: Any, probs: Any) -> float:
    """Brier score for probability outputs in [0, 1]."""
    y = _validate_binary_y(y_true)
    p = _validate_probabilities(probs, len(y))
    return float(np.mean((p - y) ** 2))


def calibration_intercept_and_slope(
    y_true: Any,
    probs: Any,
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Logistic recalibration intercept, slope, and calibration-in-the-large.

    Fits ``logit(P(y=1)) = intercept + slope * logit(clip(p, eps, 1 - eps))``.
    Returns NaNs when ``y_true`` is single-class or logits have zero variance.
    """
    y = _validate_binary_y(y_true)
    p = _validate_probabilities(probs, len(y))
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return {
            "calibration_intercept": float("nan"),
            "calibration_slope": float("nan"),
            "calibration_in_the_large": float("nan"),
        }

    p_clip = np.clip(p, eps, 1.0 - eps)
    lp = np.log(p_clip / (1.0 - p_clip))

    def _citl_obj(a: float) -> float:
        z = np.clip(a + lp, -40.0, 40.0)
        return float(np.mean(1.0 / (1.0 + np.exp(-z)) - y))

    try:
        citl = float(optimize.brentq(_citl_obj, -30.0, 30.0))
    except ValueError:
        citl = float("nan")

    if float(np.std(lp)) < 1e-12:
        return {
            "calibration_intercept": citl,
            "calibration_slope": float("nan"),
            "calibration_in_the_large": citl,
        }

    def _nll(params: np.ndarray) -> float:
        z = np.clip(params[0] + params[1] * lp, -40.0, 40.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = optimize.minimize(_nll, x0=np.array([0.0, 1.0]), method="BFGS")
    intercept, slope = (
        (float(res.x[0]), float(res.x[1])) if res.success else (float("nan"), float("nan"))
    )
    return {
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "calibration_in_the_large": citl,
    }


def reliability_table(
    y_true: Any,
    probs: Any,
    *,
    n_bins: int = DEFAULT_N_BINS,
) -> pd.DataFrame:
    """Uniform-bin reliability table on [0, 1] for probability outputs."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    y = _validate_binary_y(y_true)
    p = _validate_probabilities(probs, len(y))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign bin 0..n_bins-1; include p == 1.0 in last bin.
    bin_idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        mean_p = float(np.mean(p[mask])) if cnt > 0 else float("nan")
        obs = float(np.mean(y[mask])) if cnt > 0 else float("nan")
        rows.append(
            {
                "bin_idx": b,
                "bin_lower": float(edges[b]),
                "bin_upper": float(edges[b + 1]),
                "n_trees": cnt,
                "mean_pred_prob": mean_p,
                "observed_freq": obs,
                "abs_error": abs(mean_p - obs) if cnt > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: Any,
    probs: Any,
    *,
    n_bins: int = DEFAULT_N_BINS,
) -> float:
    """Expected calibration error over uniform probability bins."""
    tab = reliability_table(y_true, probs, n_bins=n_bins)
    nonempty = tab["n_trees"] > 0
    total = int(tab.loc[nonempty, "n_trees"].sum())
    if total == 0:
        return float("nan")
    return float(np.sum(tab.loc[nonempty, "n_trees"] * tab.loc[nonempty, "abs_error"]) / total)


METRIC_FUNCTIONS = {
    "recall_at_budget": recall_at_budget,
    "recall@30": recall_at_budget,
    "precision_at_budget": precision_at_budget,
    "pr_auc": pr_auc,
    "roc_auc": roc_auc,
    "brier": brier_score,
}


def compute_metric(
    metric: str,
    y_true: Any,
    scores: Any,
    *,
    budget: float = DEFAULT_BUDGET,
) -> float:
    """Compute a named scalar evaluation metric."""
    key = metric.strip().lower()
    if key not in METRIC_FUNCTIONS:
        raise ValueError(f"Unknown metric {metric!r}; known: {sorted(METRIC_FUNCTIONS)}")
    fn = METRIC_FUNCTIONS[key]
    if key in ("recall_at_budget", "recall@30", "precision_at_budget"):
        return float(fn(y_true, scores, budget=budget))
    return float(fn(y_true, scores))


def _resolve_label_series(
    labels: pd.DataFrame,
    *,
    label_col: str = "decayed",
    tree_subset: Collection[str] | None = None,
) -> pd.Series:
    """Return binary integer Series indexed by tree_id for active labelled trees."""
    if label_col not in labels.columns:
        raise ValueError(f"labels table is missing column {label_col!r}")
    df = labels.copy()
    if "label_status" in df.columns:
        df = df[df["label_status"] == "labelled"]
    df = df[df[label_col].notna()]
    if tree_subset is not None:
        sub = {str(t) for t in tree_subset}
        df = df[df["tree_id"].astype(str).isin(sub)]
    if df.empty:
        raise ValueError("No labelled trees remain for evaluation after filtering.")
    if df["tree_id"].duplicated().any():
        raise ValueError("Duplicate tree_id values in labels.")
    y = pd.to_numeric(df[label_col], errors="raise").astype(int)
    if not set(y.unique()) <= {0, 1}:
        raise ValueError(f"Label column {label_col!r} must be binary 0/1.")
    return pd.Series(y.to_numpy(), index=pd.Index(df["tree_id"].astype(str), name="tree_id"))


def score_predictions(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    model_id: str | None = None,
    budget: float = DEFAULT_BUDGET,
    is_probability: bool = False,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
    n_bins: int = DEFAULT_N_BINS,
) -> dict[str, Any]:
    """Score one model's pooled out-of-fold predictions per repeat, then average repeats.

    Never pools repeats together as extra trees. Calibration metrics and the
    reliability table are computed if and only if ``is_probability=True``.
    """
    p_errs = F.validate_predictions(predictions)
    if p_errs:
        raise ValueError("Invalid predictions table:\n  " + "\n  ".join(p_errs))

    df = predictions.copy()
    models_present = sorted(df["model_id"].astype(str).unique())
    if model_id is None:
        if len(models_present) != 1:
            raise ValueError(
                f"predictions contains multiple models {models_present}; specify model_id."
            )
        model_id = models_present[0]
    else:
        df = df[df["model_id"].astype(str) == model_id]
        if df.empty:
            raise ValueError(f"No predictions found for model_id={model_id!r}")

    y_series = _resolve_label_series(labels, label_col=label_col, tree_subset=tree_subset)
    target_ids = set(y_series.index)

    df = df[df["tree_id"].astype(str).isin(target_ids)].copy()
    if df.empty:
        raise ValueError(f"Model {model_id!r} has no predictions matching evaluation trees.")

    repeat_rows: list[dict[str, Any]] = []
    rel_tables: list[pd.DataFrame] = []
    expected_trees: set[str] | None = None

    for rep, rep_df in df.groupby("repeat", sort=True):
        if rep_df["tree_id"].duplicated().any():
            raise ValueError(f"{model_id}: repeat {rep} has duplicate tree_id entries.")
        rep_trees = set(rep_df["tree_id"].astype(str))
        if rep_trees != target_ids:
            missing = sorted(target_ids - rep_trees)
            raise ValueError(
                f"{model_id}: repeat {rep} is missing {len(missing)} evaluation tree(s), "
                f"first few: {missing[:5]}"
            )
        if expected_trees is None:
            expected_trees = rep_trees
        elif rep_trees != expected_trees:
            raise ValueError(f"{model_id}: repeats do not cover identical tree sets.")

        ordered = rep_df.sort_values("tree_id", kind="mergesort")
        tids = ordered["tree_id"].astype(str).tolist()
        y_vec = y_series.loc[tids].to_numpy(dtype=np.int64)
        s_vec = ordered["score"].to_numpy(dtype=float)

        row: dict[str, Any] = {
            "model_id": model_id,
            "repeat": int(rep),
            "n_trees": len(tids),
            "n_decayed": int(y_vec.sum()),
            "recall_at_budget": recall_at_budget(y_vec, s_vec, budget=budget),
            "precision_at_budget": precision_at_budget(y_vec, s_vec, budget=budget),
            "pr_auc": pr_auc(y_vec, s_vec),
            "roc_auc": roc_auc(y_vec, s_vec),
        }
        if is_probability:
            _validate_probabilities(s_vec, len(s_vec))
            cal = calibration_intercept_and_slope(y_vec, s_vec)
            row["brier_score"] = brier_score(y_vec, s_vec)
            row["ece"] = expected_calibration_error(y_vec, s_vec, n_bins=n_bins)
            row.update(cal)
            rel_tables.append(reliability_table(y_vec, s_vec, n_bins=n_bins))
        repeat_rows.append(row)

    per_repeat = pd.DataFrame(repeat_rows)
    metric_cols = [
        c for c in per_repeat.columns if c not in ("model_id", "repeat", "n_trees", "n_decayed")
    ]
    summary: dict[str, Any] = {
        "model_id": model_id,
        "n_repeats": int(len(per_repeat)),
        "n_trees": int(per_repeat["n_trees"].iloc[0]),
        "n_decayed": int(per_repeat["n_decayed"].iloc[0]),
        "budget": float(budget),
        "is_probability": bool(is_probability),
    }
    for col in metric_cols:
        vals = per_repeat[col].to_numpy(dtype=float)
        summary[col] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        summary[f"{col}_sd_repeats"] = (
            float(np.nanstd(vals, ddof=0)) if np.isfinite(vals).any() else float("nan")
        )

    rel_avg: pd.DataFrame | None = None
    if is_probability and rel_tables:
        stacked = pd.concat(rel_tables, ignore_index=True)
        rel_avg = (
            stacked.groupby(["bin_idx", "bin_lower", "bin_upper"], as_index=False)
            .agg(
                mean_n_per_repeat=("n_trees", "mean"),
                mean_pred_prob=("mean_pred_prob", "mean"),
                observed_freq=("observed_freq", "mean"),
                abs_error=("abs_error", "mean"),
            )
            .sort_values("bin_idx")
            .reset_index(drop=True)
        )

    return {
        "summary": summary,
        "per_repeat": per_repeat,
        "reliability_table": rel_avg,
    }
