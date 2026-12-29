"""Synthetic integration checks for the Stage 1 baseline interface."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.step0_baselines import Stage1Baseline, make_baseline_spec
from treescreen.interfaces import build_fold, check_scores, load_bundle, run_local_cv
from treescreen.pipeline.cv_runner import run_cv

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


@pytest.mark.parametrize("model_id", ["B1cov", "B1", "B2"])
def test_fold_scores_are_finite_ordered_and_ignore_held_out_labels(model_id):
    train, test = build_fold(load_bundle(FIXTURE), 0, 0)
    model = Stage1Baseline(model_id).fit(train)
    scores = check_scores(model.score(test), test, model_id)
    assert np.isfinite(scores).all()
    assert list(scores.index) == list(test.tree_ids)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_covariate_baseline_uses_only_training_imputation_and_known_categories():
    train, test = build_fold(load_bundle(FIXTURE), 0, 0)
    model = Stage1Baseline().fit(train)
    before = model.score(test)
    changed = test.context.copy()
    changed.loc[test.tree_ids[0], "genus"] = "UnseenSyntheticGenus"
    changed.loc[test.tree_ids[0], "dbh_cm"] = np.nan
    check_scores(model.score(replace(test, context=changed)), test)
    pd.testing.assert_series_equal(before, model.score(test))


def test_missing_cues_and_single_class_fail_closed():
    train, _ = build_fold(load_bundle(FIXTURE), 0, 0)
    with pytest.raises(ValueError, match="per-view cues"):
        Stage1Baseline("B1").fit(replace(train, feature_views=None))
    with pytest.raises(ValueError, match="both binary classes"):
        Stage1Baseline().fit(replace(train, y=train.y * 0))


def test_covariate_baseline_integrates_with_fold_runner():
    bundle = load_bundle(FIXTURE)
    result = run_local_cv(Stage1Baseline, bundle, repeats=[0])
    assert len(result) == len(bundle.folds.query("repeat == 0 and split == 'test'"))
    assert set(result.model_id) == {"B1cov"}


@pytest.mark.parametrize(
    ("model_id", "candidates"),
    [
        ("B1cov", [{"c_reg": 0.5}, {"c_reg": 2.0}]),
        ("B1", [{"c_reg": 0.5}, {"c_reg": 2.0}]),
        ("B2", [{"max_leaf_nodes": 4}, {"max_leaf_nodes": 8}]),
    ],
)
def test_explicit_candidate_grid_uses_nested_runner(model_id, candidates):
    bundle = load_bundle(FIXTURE)
    spec = make_baseline_spec(model_id, candidates)
    result = run_cv(bundle, [spec], repeats=[0], tuning_budget=2)
    assert len(result["predictions"]) == len(bundle.folds.query("repeat == 0 and split == 'test'"))
    assert set(result["predictions"].model_id) == {model_id}


def test_candidate_grid_rejects_invalid_config():
    with pytest.raises(ValueError, match="exactly"):
        make_baseline_spec("B2", [{"c_reg": 1.0}])
    with pytest.raises(ValueError, match="at least two"):
        make_baseline_spec("B2", [{"max_leaf_nodes": 1}])
