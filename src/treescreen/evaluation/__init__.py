"""Evaluation metrics, calibration, group block-bootstrap, and sensitivity scoring (S4)."""

from treescreen.evaluation.bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_NON_INFERIORITY_MARGIN,
    bootstrap_metric,
    evaluate_bundle_predictions,
    non_inferiority_test,
    paired_bootstrap_comparison,
    summarize_by_subgroup,
)
from treescreen.evaluation.metrics import (
    brier_score,
    calibration_intercept_and_slope,
    compute_metric,
    expected_calibration_error,
    pr_auc,
    precision_at_budget,
    recall_at_budget,
    reliability_table,
    roc_auc,
    score_predictions,
)

__all__ = [
    "DEFAULT_NON_INFERIORITY_MARGIN",
    "DEFAULT_N_BOOT",
    "bootstrap_metric",
    "brier_score",
    "calibration_intercept_and_slope",
    "compute_metric",
    "evaluate_bundle_predictions",
    "expected_calibration_error",
    "non_inferiority_test",
    "paired_bootstrap_comparison",
    "pr_auc",
    "precision_at_budget",
    "recall_at_budget",
    "reliability_table",
    "roc_auc",
    "score_predictions",
    "summarize_by_subgroup",
]
