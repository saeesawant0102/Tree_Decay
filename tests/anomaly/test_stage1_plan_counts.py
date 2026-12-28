"""Check aggregate counts select only six-view labelled trees."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.synthetic
FILE = Path(__file__).resolve().parents[2] / "scripts" / "27_stage1_plan_counts.py"
SPEC = importlib.util.spec_from_file_location("stage1_plan_counts", FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_counts_filter_and_crosscheck_without_emitting_tree_ids():
    ids = ["fake_a", "fake_b", "fake_c"]
    views = pd.DataFrame(
        [
            {"tree_id": t, "view_slot": slot, "view_available": t != "fake_c" or slot != 5}
            for t in ids
            for slot in range(6)
        ]
    )
    context = pd.DataFrame(
        {
            "tree_id": ids,
            "genus": ["P", "Q", "R"],
            "leaf_type": ["conifer", "broadleaf", "broadleaf"],
        }
    )
    groups = pd.DataFrame({"tree_id": ids, "group_id": ["g1", "g2", "g3"]})
    labels = pd.DataFrame({"tree_id": ids, "label_status": ["labelled"] * 3, "decayed": [0, 1, 1]})
    sources = pd.DataFrame(
        {"tree_id": ids, "label_source": ["report", "picture", "report"], "y30": [0, 1, 1]}
    )
    result = MODULE.plan_counts(views, context, groups, labels, sources, expected_usable=2)
    assert result["eligible_trees"] == 2 and result["decayed"] == 1
    assert result["groups"]["populated"] == 2
    assert result["label_source"]["picture"] == {"n": 1, "decayed": 1}
    assert not any(t in str(result) for t in ids)
    with pytest.raises(ValueError, match="usable count"):
        MODULE.plan_counts(views, context, groups, labels, sources, expected_usable=3)
    sources.loc[0, "y30"] = 1
    with pytest.raises(ValueError, match="labels disagree"):
        MODULE.plan_counts(views, context, groups, labels, sources)
