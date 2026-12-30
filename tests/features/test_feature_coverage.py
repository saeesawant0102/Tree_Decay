"""Synthetic availability audit: missing cues are not measured zeroes."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.synthetic
FILE = Path(__file__).resolve().parents[2] / "scripts" / "32_feature_coverage.py"
SPEC = importlib.util.spec_from_file_location("feature_coverage", FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_coverage_distinguishes_zero_from_missing_and_omits_ids():
    views = pd.DataFrame(
        {
            "tree_id": ["fake_one", "fake_one", "fake_two"],
            "view_slot": [0, 1, 0],
            "mask": [True, False, True],
            "cue_a": [0.0, 1.0, np.nan],
            "cue_b": [1.0, 1.0, 1.0],
            "cue_c": [1.0, 1.0, 1.0],
            "cue_d": [1.0, 1.0, 1.0],
        }
    )
    report = MODULE.coverage_report(views, ["a", "b", "c", "d"])
    assert report["complete_cue_views"] == 1
    assert report["trees_without_complete_view"] == 1
    assert report["available_per_cue_on_mask_true_views"]["a"] == 1
    assert "fake_one" not in str(report) and "fake_two" not in str(report)
    views["cue_a"] = np.nan
    assert not MODULE.coverage_report(views, ["a", "b", "c", "d"])["model_input_coverage_possible"]


def test_coverage_rejects_duplicate_slots():
    row = {"tree_id": "fake", "view_slot": 0, "mask": True, **{f"cue_{c}": 0 for c in "abcd"}}
    with pytest.raises(ValueError, match="unique"):
        MODULE.coverage_report(pd.DataFrame([row, row]), list("abcd"))
