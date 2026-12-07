"""Unit tests for deterministic grouped CV splits (P1-T07, F4, F6, F7)."""

from __future__ import annotations

import pytest

from treescreen.data.loaders import TreeDataset
from treescreen.data.splits import inner_splits, make_outer_splits


@pytest.mark.synthetic
def test_outer_splits_deterministic_and_disjoint(tmp_synthetic_root) -> None:
    ds = TreeDataset.from_root(tmp_synthetic_root)

    s1 = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
    s2 = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
    assert s1 == s2
    assert len(s1.folds) == 5

    # Unlabelled trees never in eligible_supervised or train/test
    unlabelled = set(s1.unlabelled_tree_ids)
    assert len(unlabelled) > 0
    assert unlabelled.isdisjoint(set(s1.eligible_supervised))

    trees_idx = ds.trees.set_index("tree_id")
    for fold in s1.folds:
        train_set = set(fold.train_tree_ids)
        test_set = set(fold.test_tree_ids)
        assert train_set.isdisjoint(test_set)
        assert unlabelled.isdisjoint(train_set | test_set)

        train_blocks = set(trees_idx.loc[fold.train_tree_ids, "street_block_id"])
        test_blocks = set(trees_idx.loc[fold.test_tree_ids, "street_block_id"])
        assert train_blocks.isdisjoint(test_blocks)

    # p_i preserved from tomography.csv
    expected_p = {
        str(r["tree_id"]): float(r["sampling_probability"]) for _, r in ds.labels.iterrows()
    }
    for tid in s1.eligible_supervised:
        assert s1.sampling_probabilities[tid] == expected_p[tid]


@pytest.mark.synthetic
def test_lowo_splits_ward_disjoint(tmp_synthetic_root) -> None:
    ds = TreeDataset.from_root(tmp_synthetic_root)
    lowo = make_outer_splits(ds.trees, ds.labels, kind="lowo", seed=12345)
    assert len(lowo.folds) == 3

    trees_idx = ds.trees.set_index("tree_id")
    for fold in lowo.folds:
        train_wards = set(trees_idx.loc[fold.train_tree_ids, "ward_id"])
        test_wards = set(trees_idx.loc[fold.test_tree_ids, "ward_id"])
        assert train_wards.isdisjoint(test_wards)


@pytest.mark.synthetic
def test_inner_splits_requires_trees_and_groups_by_block(tmp_synthetic_root) -> None:
    ds = TreeDataset.from_root(tmp_synthetic_root)
    outer = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=12345)
    train_ids = outer.folds[0].train_tree_ids

    with pytest.raises(ValueError, match="requires `trees`"):
        inner_splits(train_ids, n_inner=4, seed=12345)

    in_folds = inner_splits(train_ids, n_inner=None, seed=12345, trees=ds.trees, labels=ds.labels)
    assert len(in_folds) >= 2
    trees_idx = ds.trees.set_index("tree_id")
    for f in in_folds:
        tr_b = set(trees_idx.loc[f.train_tree_ids, "street_block_id"])
        te_b = set(trees_idx.loc[f.test_tree_ids, "street_block_id"])
        assert tr_b.isdisjoint(te_b)


@pytest.mark.synthetic
def test_too_few_blocks_or_wards_fails_loudly(tmp_synthetic_root) -> None:
    ds = TreeDataset.from_root(tmp_synthetic_root)
    trees_few_blocks = ds.trees.copy()
    trees_few_blocks["street_block_id"] = "B01"
    with pytest.raises(ValueError, match="at least 5"):
        make_outer_splits(trees_few_blocks, ds.labels, kind="block5", seed=12345)

    trees_one_ward = ds.trees.copy()
    trees_one_ward["ward_id"] = "W01"
    with pytest.raises(ValueError, match="at least 2"):
        make_outer_splits(trees_one_ward, ds.labels, kind="lowo", seed=12345)
