"""Unit tests for S4 metrics, calibration, group block-bootstrap, paired diff, and NI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from treescreen.evaluation import (
    bootstrap_metric,
    brier_score,
    calibration_intercept_and_slope,
    evaluate_bundle_predictions,
    expected_calibration_error,
    non_inferiority_test,
    paired_bootstrap_comparison,
    pr_auc,
    precision_at_budget,
    recall_at_budget,
    reliability_table,
    roc_auc,
    score_predictions,
)
from treescreen.interfaces import formats as F

pytestmark = pytest.mark.synthetic
REPO = Path(__file__).resolve().parents[2]


def test_metrics_match_sklearn_including_ties() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=80)
    # Include deliberate ties
    scores = np.round(rng.uniform(0, 1, size=80), 1)
    assert roc_auc(y, scores) == pytest.approx(roc_auc_score(y, scores), abs=1e-12)
    assert pr_auc(y, scores) == pytest.approx(average_precision_score(y, scores), abs=1e-12)
    assert brier_score(y, scores) == pytest.approx(brier_score_loss(y, scores), abs=1e-12)


def test_recall_at_budget_ceil_and_expected_ties() -> None:
    # N = 10 -> ceil(0.30 * 10) = 3 inspected
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])  # 3 positives
    # All tied at 0.5 -> expected TP = 3 * (3/10) = 0.9, recall = 0.3
    assert recall_at_budget(y, np.full(10, 0.5), budget=0.30) == pytest.approx(0.30)
    assert precision_at_budget(y, np.full(10, 0.5), budget=0.30) == pytest.approx(0.30)

    # Cut straddles a tie group: 1 strictly above (TP=1), 3 tied at cut (2 positives, 2 slots left)
    # Expected TP = 1 + 2 * (2/3) = 7/3; recall = (7/3) / 3 = 7/9
    s = np.array([0.9, 0.5, 0.2, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert recall_at_budget(y, s, budget=0.30) == pytest.approx(7.0 / 9.0)


def test_calibration_metrics_and_probability_guard() -> None:
    rng = np.random.default_rng(11)
    logits = rng.normal(0, 1.5, size=200)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(200) < probs).astype(int)

    cal = calibration_intercept_and_slope(y, probs)
    assert -0.5 < cal["calibration_intercept"] < 0.5
    assert 0.6 < cal["calibration_slope"] < 1.4
    assert -0.3 < cal["calibration_in_the_large"] < 0.3

    rel = reliability_table(y, probs, n_bins=10)
    assert len(rel) == 10
    assert rel["n_trees"].sum() == 200
    assert 0.0 <= expected_calibration_error(y, probs, n_bins=10) <= 0.15

    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        brier_score(y, probs + 0.5)


def _synthetic_eval_tables(n_groups: int = 12, per_group: int = 5):
    rng = np.random.default_rng(2026)
    trees, grp_rows, lab_rows, pred_rows = [], [], [], []
    y_by_tree = {}
    for g in range(n_groups):
        gid = f"g{g:02d}"
        sid = f"site_{g % 3}"
        for j in range(per_group):
            tid = f"SYN_{g:02d}_{j:02d}"
            trees.append(tid)
            dec = int((g + j) % 3 == 0)
            y_by_tree[tid] = dec
            grp_rows.append(
                {
                    "tree_id": tid,
                    "group_id": gid,
                    "site_id": sid,
                    "data_provenance": "synthetic",
                }
            )
            lab_rows.append(
                {
                    "tree_id": tid,
                    "label_status": "labelled",
                    "decayed": dec,
                    "threshold_pct": 30.0,
                    "data_provenance": "synthetic",
                }
            )
    for r in range(3):
        for tid in trees:
            y = y_by_tree[tid]
            pred_rows.append(
                {
                    "run_id": "r1",
                    "model_id": "B1cov",
                    "repeat": r,
                    "outer_fold": 0,
                    "tree_id": tid,
                    "score": float(np.clip(0.3 + 0.25 * y + rng.normal(0, 0.15), 0.01, 0.99)),
                }
            )
            pred_rows.append(
                {
                    "run_id": "r1",
                    "model_id": "M0",
                    "repeat": r,
                    "outer_fold": 0,
                    "tree_id": tid,
                    "score": float(np.clip(0.2 + 0.55 * y + rng.normal(0, 0.12), 0.01, 0.99)),
                }
            )
            pred_rows.append(
                {
                    "run_id": "r1",
                    "model_id": "M2",
                    "repeat": r,
                    "outer_fold": 0,
                    "tree_id": tid,
                    "score": float(np.clip(0.25 + 0.45 * y + rng.normal(0, 0.12), 0.01, 0.99)),
                }
            )
            pred_rows.append(
                {
                    "run_id": "r1",
                    "model_id": "M4",
                    "repeat": r,
                    "outer_fold": 0,
                    "tree_id": tid,
                    "score": float(np.clip(0.25 + 0.46 * y + rng.normal(0, 0.12), 0.01, 0.99)),
                }
            )
    return pd.DataFrame(pred_rows), pd.DataFrame(lab_rows), pd.DataFrame(grp_rows)


def test_per_repeat_aggregation_and_calibration_gating() -> None:
    preds, labels, groups = _synthetic_eval_tables()
    res_raw = score_predictions(preds, labels, model_id="M0", is_probability=False)
    assert res_raw["summary"]["n_repeats"] == 3
    assert res_raw["summary"]["n_trees"] == 60
    assert "brier_score" not in res_raw["summary"]
    assert res_raw["reliability_table"] is None

    res_prob = score_predictions(preds, labels, model_id="M0", is_probability=True)
    assert "brier_score" in res_prob["summary"]
    assert res_prob["reliability_table"] is not None
    # Repeats averaged, never pooled into 3 * 60 = 180 trees
    assert res_prob["reliability_table"]["mean_n_per_repeat"].sum() == pytest.approx(60.0)


def test_bootstrap_counts_skipped_single_class_and_paired_rejects_mismatch() -> None:
    # 3 groups where 1 group has positives and 2 groups are all-negative -> some draws single-class
    groups = pd.DataFrame(
        {
            "tree_id": ["t1", "t2", "t3", "t4", "t5", "t6"],
            "group_id": ["g1", "g1", "g2", "g2", "g3", "g3"],
            "site_id": ["s1"] * 6,
            "data_provenance": ["synthetic"] * 6,
        }
    )
    labels = pd.DataFrame(
        {
            "tree_id": ["t1", "t2", "t3", "t4", "t5", "t6"],
            "label_status": ["labelled"] * 6,
            "decayed": [1, 1, 0, 0, 0, 0],
            "threshold_pct": [30.0] * 6,
            "data_provenance": ["synthetic"] * 6,
        }
    )
    preds = pd.DataFrame(
        {
            "run_id": ["r"] * 12,
            "model_id": ["M0"] * 6 + ["B1cov"] * 6,
            "repeat": [0] * 12,
            "outer_fold": [0] * 12,
            "tree_id": ["t1", "t2", "t3", "t4", "t5", "t6"] * 2,
            "score": [0.9, 0.8, 0.2, 0.3, 0.1, 0.4, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )
    b = bootstrap_metric(preds, labels, groups, model_id="M0", metric="roc_auc", n_boot=100, seed=5)
    assert b["n_skipped_single_class"] > 0
    assert b["n_valid"] + b["n_skipped_single_class"] == 100

    # Differing tree sets must fail loudly in paired comparison
    preds_drop = preds[~((preds["model_id"] == "B1cov") & (preds["tree_id"] == "t6"))]
    with pytest.raises(ValueError, match="differ"):
        paired_bootstrap_comparison(
            preds_drop, labels, groups, model_a="M0", model_b="B1cov", n_boot=50
        )


def test_paired_non_inferiority_subgroups_and_cli(tmp_path: Path) -> None:
    preds, labels, groups = _synthetic_eval_tables(n_groups=15, per_group=4)
    group_meta = groups[["tree_id"]].copy()
    group_meta["survey_period"] = np.where(groups["site_id"] == "site_0", "2022-05", "2022-09")

    ni = non_inferiority_test(
        preds, labels, groups, model_test="M4", model_ref="M2", margin=-0.05, n_boot=200, seed=99
    )
    assert ni["non_inferior"] is True
    assert ni["ci_low"] > -0.05

    # Sensitivity subset & alternative label column
    alt_labels = labels.copy()
    alt_labels["decayed_20"] = 1
    alt_labels.loc[alt_labels.index[::2], "decayed_20"] = 0
    subset_ids = labels["tree_id"].iloc[:40].tolist()

    ev = evaluate_bundle_predictions(
        preds,
        alt_labels,
        groups,
        n_boot=100,
        seed=42,
        probability_models={"B1cov", "M0", "M2", "M4"},
        group_metadata=group_meta,
        tree_subset=subset_ids,
        label_col="decayed_20",
    )
    assert ev["data_provenance"] == "synthetic"
    assert "SYNTHETIC DATA" in ev["notice"]
    assert set(ev["subgroups"]["subgroup_col"]) == {"site_id", "survey_period"}
    assert ev["models_summary"]["n_trees"].eq(40).all()

    # CLI check
    p_path, l_path, g_path = (
        tmp_path / "predictions.csv",
        tmp_path / "labels.csv",
        tmp_path / "groups.csv",
    )
    m_path = tmp_path / "group_meta.csv"
    F.write_csv(preds, p_path)
    F.write_csv(labels, l_path)
    F.write_csv(groups, g_path)
    group_meta.to_csv(m_path, index=False)

    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    out_dir = tmp_path / "eval_out"
    r = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "21_evaluate.py"),
            "--predictions",
            str(p_path),
            "--labels",
            str(l_path),
            "--groups",
            str(g_path),
            "--group-metadata",
            str(m_path),
            "--n-boot",
            "100",
            "--probability-model",
            "M0",
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert (out_dir / "summary_metrics.csv").exists()
    assert (out_dir / "paired_comparisons.csv").exists()
    assert (out_dir / "subgroup_metrics.csv").exists()
    assert (out_dir / "reliability_M0.csv").exists()
