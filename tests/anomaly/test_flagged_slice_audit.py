"""Synthetic tests for aggregate-only flagged slice checks."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.synthetic
FILE = Path(__file__).resolve().parents[2] / "scripts" / "29_audit_flagged_slices.py"
SPEC = importlib.util.spec_from_file_location("flagged_slice_audit", FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_audit_identifies_reliance_missing_clean_and_rounding():
    labels = pd.DataFrame(
        {"tree_id": ["a", "b", "c", "d"], "label_source": ["picture"] * 4, "y30": [1, 1, 0, 1]}
    )
    slices = pd.DataFrame(
        {
            "tree_id": ["a", "a", "b", "c", "d"],
            "pct": [40, 10, 45, 29.98, 31],
            "thin": [True, False, True, False, False],
            "odd_shape": [False] * 5,
        }
    )
    result = MODULE.audit(labels, slices)
    assert result["picture_label_trees"] == 4
    assert result["missing_clean_slices"] == 1
    assert result["clean_threshold_disagreements"] == 1
    assert result["clean_max_within_rounding_uncertainty"] == 1
    assert not any(t in result for t in labels.tree_id)


def test_audit_rejects_invalid_flags():
    labels = pd.DataFrame({"tree_id": ["a"], "label_source": ["picture"], "y30": [0]})
    slices = pd.DataFrame({"tree_id": ["a"], "pct": [1], "thin": ["unknown"], "odd_shape": [False]})
    with pytest.raises(ValueError, match="invalid thin"):
        MODULE.audit(labels, slices)
