"""Group block-bootstrap CIs, paired comparisons, M4-vs-M2 non-inferiority, and subgroups (S4)."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from treescreen.evaluation.metrics import (
    DEFAULT_BUDGET,
    _resolve_label_series,
    compute_metric,
    score_predictions,
)
from treescreen.interfaces import formats as F

DEFAULT_N_BOOT = 2000
DEFAULT_CI_LEVEL = 0.95
DEFAULT_NON_INFERIORITY_MARGIN = -0.05


@dataclass(frozen=True)
class _AlignedModelArrays:
    model_id: str
    repeats: tuple[int, ...]
    tree_ids: tuple[str, ...]
    y: np.ndarray
    group_ids: np.ndarray
    unique_groups: tuple[str, ...]
    group_to_indices: tuple[np.ndarray, ...]
    scores_by_repeat: np.ndarray  # shape (R, N)


def _prepare_aligned_arrays(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    model_id: str,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> _AlignedModelArrays:
    p_errs = F.validate_predictions(predictions)
    if p_errs:
        raise ValueError("Invalid predictions table:\n  " + "\n  ".join(p_errs))
    g_errs = F.validate_groups(groups)
    if g_errs:
        raise ValueError("Invalid groups table:\n  " + "\n  ".join(g_errs))

    y_series = _resolve_label_series(labels, label_col=label_col, tree_subset=tree_subset)
    target_ids = sorted(y_series.index.astype(str))
    target_set = set(target_ids)

    g_map = groups.set_index("tree_id")["group_id"].astype(str)
    missing_g = sorted(target_set - set(g_map.index.astype(str)))
    if missing_g:
        raise ValueError(f"Evaluation tree(s) missing from groups.csv: {missing_g[:5]}")

    df = predictions[
        (predictions["model_id"].astype(str) == model_id)
        & (predictions["tree_id"].astype(str).isin(target_set))
    ].copy()
    if df.empty:
        raise ValueError(f"No predictions found for model_id={model_id!r} on evaluation trees.")

    repeats_list: list[int] = []
    score_rows: list[np.ndarray] = []
    for rep, rep_df in df.groupby("repeat", sort=True):
        if rep_df["tree_id"].duplicated().any():
            raise ValueError(f"{model_id}: repeat {rep} has duplicate tree_id entries.")
        rep_trees = set(rep_df["tree_id"].astype(str))
        if rep_trees != target_set:
            missing = sorted(target_set - rep_trees)
            extra = sorted(rep_trees - target_set)
            raise ValueError(
                f"{model_id}: repeat {rep} tree set differs from evaluation set "
                f"(missing={len(missing)}, extra={len(extra)})."
            )
        by_tree = rep_df.set_index("tree_id")["score"]
        repeats_list.append(int(rep))
        score_rows.append(by_tree.loc[target_ids].to_numpy(dtype=float))

    y_arr = y_series.loc[target_ids].to_numpy(dtype=np.int64)
    grp_arr = g_map.loc[target_ids].to_numpy(dtype=str)
    uniq_groups = tuple(sorted(set(grp_arr.tolist())))
    grp_indices = tuple(np.flatnonzero(grp_arr == g) for g in uniq_groups)

    return _AlignedModelArrays(
        model_id=model_id,
        repeats=tuple(repeats_list),
        tree_ids=tuple(target_ids),
        y=y_arr,
        group_ids=grp_arr,
        unique_groups=uniq_groups,
        group_to_indices=grp_indices,
        scores_by_repeat=np.vstack(score_rows),
    )


def _check_paired_alignment(a: _AlignedModelArrays, b: _AlignedModelArrays) -> None:
    """Fail loudly if two models' prediction tables cover different tree sets or repeats."""
    if a.tree_ids != b.tree_ids:
        only_a = sorted(set(a.tree_ids) - set(b.tree_ids))
        only_b = sorted(set(b.tree_ids) - set(a.tree_ids))
        raise ValueError(
            f"Paired comparison requires identical tree sets for {a.model_id!r} and {b.model_id!r} "
            f"(only in {a.model_id}: {len(only_a)}, only in {b.model_id}: {len(only_b)})."
        )
    if a.repeats != b.repeats:
        raise ValueError(
            f"Paired comparison requires identical repeats for {a.model_id!r} ({a.repeats}) "
            f"and {b.model_id!r} ({b.repeats})."
        )


def _raw_tree_sets_equal(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    model_a: str,
    model_b: str,
    tree_subset: Collection[str] | None = None,
) -> None:
    """Verify raw prediction rows match between two models before label intersection."""
    sub_a = pred_a[pred_a["model_id"].astype(str) == model_a]
    sub_b = pred_b[pred_b["model_id"].astype(str) == model_b]
    if sub_a.empty:
        raise ValueError(f"No predictions found for model_id={model_a!r}")
    if sub_b.empty:
        raise ValueError(f"No predictions found for model_id={model_b!r}")
    if tree_subset is not None:
        sub_set = {str(t) for t in tree_subset}
        sub_a = sub_a[sub_a["tree_id"].astype(str).isin(sub_set)]
        sub_b = sub_b[sub_b["tree_id"].astype(str).isin(sub_set)]

    keys_a = set(zip(sub_a["repeat"].astype(int), sub_a["tree_id"].astype(str), strict=True))
    keys_b = set(zip(sub_b["repeat"].astype(int), sub_b["tree_id"].astype(str), strict=True))
    if keys_a != keys_b:
        raise ValueError(
            f"Paired comparison failed: {model_a!r} and {model_b!r} differ in (repeat, tree_id) "
            f"prediction coverage (only in {model_a}: {len(keys_a - keys_b)}, "
            f"only in {model_b}: {len(keys_b - keys_a)})."
        )


def _mean_over_repeats(
    metric: str,
    y: np.ndarray,
    scores_by_repeat: np.ndarray,
    *,
    budget: float,
) -> float:
    vals = [
        compute_metric(metric, y, scores_by_repeat[r], budget=budget)
        for r in range(scores_by_repeat.shape[0])
    ]
    arr = np.asarray(vals, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def _summarize_bootstrap_samples(
    samples: list[float],
    *,
    ci_level: float,
) -> tuple[float, float, float]:
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level!r}")
    if not samples:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(samples, dtype=float)
    alpha = 1.0 - ci_level
    low, high = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high), float(np.std(arr, ddof=0))


def bootstrap_metric(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    model_id: str,
    metric: str = "recall_at_budget",
    budget: float = DEFAULT_BUDGET,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 12345,
    ci_level: float = DEFAULT_CI_LEVEL,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> dict[str, Any]:
    """Group block-bootstrap confidence interval for one model and metric."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    arrs = _prepare_aligned_arrays(
        predictions,
        labels,
        groups,
        model_id=model_id,
        tree_subset=tree_subset,
        label_col=label_col,
    )
    estimate = _mean_over_repeats(metric, arrs.y, arrs.scores_by_repeat, budget=budget)

    rng = np.random.default_rng(seed)
    n_groups = len(arrs.group_to_indices)
    valid_samples: list[float] = []
    skipped_single_class = 0

    for _ in range(n_boot):
        drawn_groups = rng.integers(0, n_groups, size=n_groups)
        boot_idx = np.concatenate([arrs.group_to_indices[int(g)] for g in drawn_groups])
        y_boot = arrs.y[boot_idx]
        n_pos = int(y_boot.sum())
        if n_pos == 0 or n_pos == len(y_boot):
            skipped_single_class += 1
            continue
        val = _mean_over_repeats(metric, y_boot, arrs.scores_by_repeat[:, boot_idx], budget=budget)
        if np.isfinite(val):
            valid_samples.append(val)
        else:
            skipped_single_class += 1

    ci_low, ci_high, boot_sd = _summarize_bootstrap_samples(valid_samples, ci_level=ci_level)
    return {
        "model_id": model_id,
        "metric": metric,
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "boot_sd": boot_sd,
        "n_boot": int(n_boot),
        "n_valid": len(valid_samples),
        "n_skipped_single_class": skipped_single_class,
        "n_trees": len(arrs.tree_ids),
        "n_groups": n_groups,
        "n_repeats": len(arrs.repeats),
        "seed": int(seed),
    }


def paired_bootstrap_comparison(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    model_a: str,
    model_b: str,
    metric: str = "recall_at_budget",
    predictions_b: pd.DataFrame | None = None,
    budget: float = DEFAULT_BUDGET,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 12345,
    ci_level: float = DEFAULT_CI_LEVEL,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> dict[str, Any]:
    """Paired group block-bootstrap difference ``metric(model_a) - metric(model_b)``.

    Both models must cover identical ``(repeat, tree_id)`` sets and resample
    the exact same whole groups on each bootstrap replicate.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    pred_b_df = predictions if predictions_b is None else predictions_b
    _raw_tree_sets_equal(
        predictions,
        pred_b_df,
        model_a=model_a,
        model_b=model_b,
        tree_subset=tree_subset,
    )

    arr_a = _prepare_aligned_arrays(
        predictions,
        labels,
        groups,
        model_id=model_a,
        tree_subset=tree_subset,
        label_col=label_col,
    )
    arr_b = _prepare_aligned_arrays(
        pred_b_df,
        labels,
        groups,
        model_id=model_b,
        tree_subset=tree_subset,
        label_col=label_col,
    )
    _check_paired_alignment(arr_a, arr_b)

    est_a = _mean_over_repeats(metric, arr_a.y, arr_a.scores_by_repeat, budget=budget)
    est_b = _mean_over_repeats(metric, arr_b.y, arr_b.scores_by_repeat, budget=budget)
    diff_est = float(est_a - est_b)

    rng = np.random.default_rng(seed)
    n_groups = len(arr_a.group_to_indices)
    deltas: list[float] = []
    skipped_single_class = 0

    for _ in range(n_boot):
        drawn_groups = rng.integers(0, n_groups, size=n_groups)
        boot_idx = np.concatenate([arr_a.group_to_indices[int(g)] for g in drawn_groups])
        y_boot = arr_a.y[boot_idx]
        n_pos = int(y_boot.sum())
        if n_pos == 0 or n_pos == len(y_boot):
            skipped_single_class += 1
            continue
        val_a = _mean_over_repeats(
            metric, y_boot, arr_a.scores_by_repeat[:, boot_idx], budget=budget
        )
        val_b = _mean_over_repeats(
            metric, y_boot, arr_b.scores_by_repeat[:, boot_idx], budget=budget
        )
        if np.isfinite(val_a) and np.isfinite(val_b):
            deltas.append(float(val_a - val_b))
        else:
            skipped_single_class += 1

    ci_low, ci_high, boot_sd = _summarize_bootstrap_samples(deltas, ci_level=ci_level)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": metric,
        "estimate_a": est_a,
        "estimate_b": est_b,
        "diff": diff_est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "boot_sd": boot_sd,
        "n_boot": int(n_boot),
        "n_valid": len(deltas),
        "n_skipped_single_class": skipped_single_class,
        "n_trees": len(arr_a.tree_ids),
        "n_groups": n_groups,
        "n_repeats": len(arr_a.repeats),
        "seed": int(seed),
    }


def non_inferiority_test(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    model_test: str = "M4",
    model_ref: str = "M2",
    margin: float = DEFAULT_NON_INFERIORITY_MARGIN,
    predictions_ref: pd.DataFrame | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 12345,
    ci_level: float = DEFAULT_CI_LEVEL,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> dict[str, Any]:
    """M4 vs M2 non-inferiority test on ROC-AUC (passes iff lower 95% CI > margin)."""
    res = paired_bootstrap_comparison(
        predictions,
        labels,
        groups,
        model_a=model_test,
        model_b=model_ref,
        metric="roc_auc",
        predictions_b=predictions_ref,
        n_boot=n_boot,
        seed=seed,
        ci_level=ci_level,
        tree_subset=tree_subset,
        label_col=label_col,
    )
    ci_low = res["ci_low"]
    passed = bool(np.isfinite(ci_low) and ci_low > margin)
    res["margin"] = float(margin)
    res["non_inferior"] = passed
    res["comparison_type"] = "non_inferiority"
    return res


def summarize_by_subgroup(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    subgroup_cols: Sequence[str] = ("site_id",),
    group_metadata: pd.DataFrame | None = None,
    model_ids: Sequence[str] | None = None,
    budget: float = DEFAULT_BUDGET,
    probability_models: Collection[str] | None = None,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> pd.DataFrame:
    """Compute reporting-only metrics stratified by site, survey period, or metadata."""
    prob_set = set(probability_models or ())
    meta = groups[["tree_id", "group_id", "site_id"]].copy()
    meta["tree_id"] = meta["tree_id"].astype(str)
    meta["group_id"] = meta["group_id"].astype(str)

    if group_metadata is not None:
        gm = group_metadata.copy()
        join_key = "tree_id" if "tree_id" in gm.columns else "group_id"
        if join_key not in gm.columns:
            raise ValueError("group_metadata must contain 'tree_id' or 'group_id'")
        gm[join_key] = gm[join_key].astype(str)
        extra_cols = [c for c in gm.columns if c not in meta.columns or c == join_key]
        meta = meta.merge(
            gm[extra_cols].drop_duplicates(subset=[join_key]), on=join_key, how="left"
        )

    if tree_subset is not None:
        sub_set = {str(t) for t in tree_subset}
        meta = meta[meta["tree_id"].isin(sub_set)]

    active_models = (
        list(model_ids)
        if model_ids is not None
        else sorted(predictions["model_id"].astype(str).unique())
    )

    rows: list[dict[str, Any]] = []
    for col in subgroup_cols:
        if col not in meta.columns:
            continue
        vals = sorted(meta[col].dropna().astype(str).unique())
        for val in vals:
            sub_trees = set(meta.loc[meta[col].astype(str) == val, "tree_id"])
            for mid in active_models:
                scored = score_predictions(
                    predictions,
                    labels,
                    model_id=mid,
                    budget=budget,
                    is_probability=(mid in prob_set),
                    tree_subset=sub_trees,
                    label_col=label_col,
                )
                s = scored["summary"]
                rows.append(
                    {
                        "subgroup_col": col,
                        "subgroup_val": val,
                        **s,
                    }
                )
    return pd.DataFrame(rows)


def evaluate_bundle_predictions(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    budget: float = DEFAULT_BUDGET,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 12345,
    ci_level: float = DEFAULT_CI_LEVEL,
    non_inferiority_margin: float = DEFAULT_NON_INFERIORITY_MARGIN,
    probability_models: Collection[str] | None = None,
    paired_contrasts: Sequence[tuple[str, str]] = (("M0", "B1cov"),),
    non_inferiority_pair: tuple[str, str] = ("M4", "M2"),
    subgroup_cols: Sequence[str] = ("site_id", "survey_period"),
    group_metadata: pd.DataFrame | None = None,
    tree_subset: Collection[str] | None = None,
    label_col: str = "decayed",
) -> dict[str, Any]:
    """Full S4 evaluation: per-model summaries + CIs, paired contrasts, M4-vs-M2 NI, subgroups."""
    prob_set = set(probability_models or ())
    models = sorted(predictions["model_id"].astype(str).unique())

    provenance = (
        str(labels["data_provenance"].iloc[0])
        if "data_provenance" in labels.columns and len(labels)
        else "unknown"
    )
    notice = (
        "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        if provenance == "synthetic"
        else "Inspection prioritisation only; never a safety certification."
    )

    model_summaries: list[dict[str, Any]] = []
    per_repeat_tables: list[pd.DataFrame] = []
    reliability_tables: dict[str, pd.DataFrame] = {}
    bootstrap_rows: list[dict[str, Any]] = []

    for mid in models:
        scored = score_predictions(
            predictions,
            labels,
            model_id=mid,
            budget=budget,
            is_probability=(mid in prob_set),
            tree_subset=tree_subset,
            label_col=label_col,
        )
        model_summaries.append(scored["summary"])
        per_repeat_tables.append(scored["per_repeat"])
        if scored["reliability_table"] is not None:
            reliability_tables[mid] = scored["reliability_table"]

        for metric in ("recall_at_budget", "pr_auc", "roc_auc"):
            bootstrap_rows.append(
                bootstrap_metric(
                    predictions,
                    labels,
                    groups,
                    model_id=mid,
                    metric=metric,
                    budget=budget,
                    n_boot=n_boot,
                    seed=seed,
                    ci_level=ci_level,
                    tree_subset=tree_subset,
                    label_col=label_col,
                )
            )

    paired_rows: list[dict[str, Any]] = []
    for mod_a, mod_b in paired_contrasts:
        if mod_a in models and mod_b in models:
            for metric in ("recall_at_budget", "pr_auc", "roc_auc"):
                paired_rows.append(
                    paired_bootstrap_comparison(
                        predictions,
                        labels,
                        groups,
                        model_a=mod_a,
                        model_b=mod_b,
                        metric=metric,
                        budget=budget,
                        n_boot=n_boot,
                        seed=seed,
                        ci_level=ci_level,
                        tree_subset=tree_subset,
                        label_col=label_col,
                    )
                )

    ni_result: dict[str, Any] | None = None
    m_test, m_ref = non_inferiority_pair
    if m_test in models and m_ref in models:
        ni_result = non_inferiority_test(
            predictions,
            labels,
            groups,
            model_test=m_test,
            model_ref=m_ref,
            margin=non_inferiority_margin,
            n_boot=n_boot,
            seed=seed,
            ci_level=ci_level,
            tree_subset=tree_subset,
            label_col=label_col,
        )

    subgroups_df = summarize_by_subgroup(
        predictions,
        labels,
        groups,
        subgroup_cols=subgroup_cols,
        group_metadata=group_metadata,
        model_ids=models,
        budget=budget,
        probability_models=prob_set,
        tree_subset=tree_subset,
        label_col=label_col,
    )

    return {
        "data_provenance": provenance,
        "notice": notice,
        "models_summary": pd.DataFrame(model_summaries),
        "per_repeat": pd.concat(per_repeat_tables, ignore_index=True),
        "bootstrap_cis": pd.DataFrame(bootstrap_rows),
        "paired_comparisons": pd.DataFrame(paired_rows),
        "non_inferiority": ni_result,
        "subgroups": subgroups_df,
        "reliability_tables": reliability_tables,
    }


def write_evaluation_outputs(eval_res: dict[str, Any], out_dir: Path | str) -> Path:
    """Write S4 evaluation tables and JSON summary to ``out_dir``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    eval_res["models_summary"].to_csv(
        out_path / "summary_metrics.csv", index=False, lineterminator="\n"
    )
    eval_res["per_repeat"].to_csv(
        out_path / "per_repeat_metrics.csv", index=False, lineterminator="\n"
    )
    eval_res["bootstrap_cis"].to_csv(
        out_path / "bootstrap_cis.csv", index=False, lineterminator="\n"
    )
    if not eval_res["paired_comparisons"].empty:
        eval_res["paired_comparisons"].to_csv(
            out_path / "paired_comparisons.csv", index=False, lineterminator="\n"
        )
    if not eval_res["subgroups"].empty:
        eval_res["subgroups"].to_csv(
            out_path / "subgroup_metrics.csv", index=False, lineterminator="\n"
        )
    for mid, rel_df in eval_res["reliability_tables"].items():
        rel_df.to_csv(out_path / f"reliability_{mid}.csv", index=False, lineterminator="\n")

    summary_json = {
        "data_provenance": eval_res["data_provenance"],
        "notice": eval_res["notice"],
        "non_inferiority": eval_res["non_inferiority"],
    }
    (out_path / "evaluation_summary.json").write_text(
        json.dumps(summary_json, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out_path
