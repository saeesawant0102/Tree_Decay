import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.baselines import (
    TabularBaselines,
    aggregate_tree_features,
    run_baseline_fold,
)


def test_baselines_fit_training_only_and_produce_probabilities():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 5))
    y = (x[:, 0] > 0).astype(int)
    model = TabularBaselines(seed=4).fit(x[:30], y[:30], sample_weight=np.ones(30))
    np.testing.assert_allclose(model.scaler_.mean_, x[:30].mean(axis=0))
    predictions = model.predict_proba(x[30:])
    assert set(predictions) == {"B1", "B2"}
    assert all(p.shape == (10,) and ((p >= 0) & (p <= 1)).all() for p in predictions.values())


def test_baseline_rejects_single_class():
    with pytest.raises(ValueError):
        TabularBaselines().fit(np.ones((4, 2)), np.zeros(4))


def test_aggregation_ignores_masked_views_and_reports_omissions():
    views = pd.DataFrame(
        {
            "tree_id": ["a", "a", "b"],
            "mask": [True, False, True],
            "cue_a": [1, 99, np.nan],
            "cue_s": [2, 99, 2],
            "cue_lambda": [3, 99, 3],
            "cue_tau": [4, 99, 4],
        }
    )
    trees = pd.DataFrame({"tree_id": ["a", "b", "c"], "dbh_cm": [10, 20, 30]})
    result, omitted = aggregate_tree_features(views, trees, covariates=["dbh_cm"])
    assert result.tree_id.tolist() == ["a"]
    assert result.cue_a.tolist() == [1]
    assert omitted == ["b", "c"]


def test_fold_uses_only_train_labels_and_reports_unusable_test_rows():
    ids = [f"t{i}" for i in range(12)]
    trees = pd.DataFrame(
        {
            "tree_id": ids,
            "dbh_cm": np.arange(12, dtype=float),
            "street_block_id": ["train"] * 8 + ["test"] * 4,
        }
    )
    views = pd.DataFrame(
        {
            "tree_id": ids,
            "mask": [True] * 11 + [False],
            "cue_a": np.arange(12),
            "cue_s": np.arange(12) + 1,
            "cue_lambda": np.arange(12) + 2,
            "cue_tau": np.arange(12) + 3,
        }
    )
    labels = pd.DataFrame(
        {
            "tree_id": ids,
            "compromised_pct": [10, 60] * 6,
            "quality_flag": ["ok"] * 12,
            "ambiguous_flag": [False] * 12,
            "sampling_probability": [0.5] * 12,
        }
    )
    options = dict(
        train_tree_ids=ids[:8],
        test_tree_ids=ids[8:],
        covariates=["dbh_cm"],
        accepted_quality_flags={"ok"},
        seed=4,
    )
    result = run_baseline_fold(views, trees, labels, **options)
    assert set(result["train_used"]) == set(ids[:8])
    assert result["test_omitted"] == ["t11"]
    assert set(result["predictions"].tree_id) == set(ids[8:11])
    labels.loc[8:, "compromised_pct"] = 99
    repeated = run_baseline_fold(views, trees, labels, **options)
    np.testing.assert_array_equal(result["predictions"]["B1"], repeated["predictions"]["B1"])
    with pytest.raises(ValueError, match="disjoint"):
        run_baseline_fold(views, trees, labels, **(options | {"test_tree_ids": ["t1"]}))
    trees.loc[8, "street_block_id"] = "train"
    with pytest.raises(ValueError, match="street blocks"):
        run_baseline_fold(views, trees, labels, **options)
    trees.loc[8, "street_block_id"] = "test"
    trees["ward_id"] = ["w1"] * 8 + ["w2"] * 4
    run_baseline_fold(views, trees, labels, **(options | {"split_kind": "lowo"}))
    trees.loc[8, "ward_id"] = "w1"
    with pytest.raises(ValueError, match="ward"):
        run_baseline_fold(views, trees, labels, **(options | {"split_kind": "lowo"}))


def test_fold_excludes_ambiguous_and_unlabelled_train_trees():
    ids = [f"t{i}" for i in range(9)]
    trees = pd.DataFrame(
        {"tree_id": ids, "dbh_cm": range(9), "street_block_id": ["train"] * 8 + ["test"]}
    )
    views = pd.DataFrame(
        {
            "tree_id": ids,
            "mask": True,
            **{c: np.arange(9) for c in ("cue_a", "cue_s", "cue_lambda", "cue_tau")},
        }
    )
    labels = pd.DataFrame(
        {
            "tree_id": ids[:7],
            "compromised_pct": [10, 60, 10, 60, 10, 60, 10],
            "quality_flag": "ok",
            "ambiguous_flag": [False] * 6 + [True],
            "sampling_probability": 1.0,
        }
    )
    result = run_baseline_fold(
        views,
        trees,
        labels,
        train_tree_ids=ids[:8],
        test_tree_ids=ids[8:],
        covariates=["dbh_cm"],
        accepted_quality_flags={"ok"},
    )
    assert result["train_omitted"] == ["t6", "t7"]
