"""Synthetic tests for aggregate-only season/site probe reporting."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.synthetic
FILE = Path(__file__).resolve().parents[2] / "scripts" / "28_shortcut_probe.py"
SPEC = importlib.util.spec_from_file_location("shortcut_probe_cli", FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_view_aggregation_and_report_do_not_emit_tree_ids():
    ids = [f"fake_{i:02d}" for i in range(24)]
    rows = pd.DataFrame(
        [
            {"tree_id": t, "cue_a": float(i + v), "mask": v == 0}
            for i, t in enumerate(ids)
            for v in (0, 1)
        ]
    )
    features = MODULE.aggregate_views(rows)
    meta = pd.DataFrame(
        {
            "tree_id": ids,
            "group_id": [f"g{i//3}" for i in range(24)],
            "survey_period": ["May", "June", "May"] * 8,
        }
    )
    result = MODULE.probe_report(features, meta, target="survey_period", splits=4, seed=3)
    assert result["tree_count"] == 24 and result["group_count"] == 8
    assert not any(t in str(result) for t in ids)
    with pytest.raises(ValueError, match="match exactly"):
        MODULE.probe_report(features, meta.iloc[:-1], target="survey_period", splits=4, seed=3)


def test_view_aggregation_rejects_leaky_and_mixed_features():
    with pytest.raises(ValueError, match="banned"):
        MODULE.aggregate_views(pd.DataFrame({"tree_id": ["a"], "cue_a": [1.0], "site_id": ["x"]}))
    with pytest.raises(ValueError, match="separate"):
        MODULE.aggregate_views(pd.DataFrame({"tree_id": ["a"], "cue_a": [1.0], "emb_0": [1.0]}))
