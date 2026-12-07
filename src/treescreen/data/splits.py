"""Deterministic grouped cross-validation splits (Contract C1, DR-10, DR-70).

PROVISIONAL (approved by Person 1; project-lead approval pending):
  - F4: inner_splits accepts keyword-only `trees: pd.DataFrame | None = None` for
    street_block_id grouping (raises ValueError if omitted).
  - F6: eligible_supervised requires valid tomography row, valid derived labels,
    p_i in (0, 1], and non-null street_block_id and ward_id.
  - F7: greedy stratified group k-fold balancing positive (y_30) and tree counts;
    single JSON output `splits_<schema>_<seed>.json` containing block5 + lowo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from treescreen.common.seeds import derive_seed
from treescreen.data.schema import SCHEMA_VERSION, derive_all_labels

SPLIT_METHOD_NAME = "greedy_stratified_group_kfold_v1_provisional"


@dataclass(frozen=True)
class Split:
    """A single train/test split fold."""

    fold: int
    train_tree_ids: list[str]
    test_tree_ids: list[str]
    train_counts: dict[str, int] = field(default_factory=dict)
    test_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Splits:
    """Collection of outer splits and supervised-eligibility metadata (Contract C1)."""

    kind: Literal["block5", "lowo"]
    seed: int
    schema_version: str
    method: str
    folds: list[Split]
    eligible_supervised: list[str]
    unlabelled_tree_ids: list[str]
    ineligible_tree_ids: dict[str, str]
    sampling_probabilities: dict[str, float]
    tomography_flags: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class EligibilityResult:
    """Supervised eligibility breakdown for all trees in trees.csv."""

    eligible_supervised: list[str]
    unlabelled_tree_ids: list[str]
    ineligible_tree_ids: dict[str, str]
    sampling_probabilities: dict[str, float]
    y30_by_tree: dict[str, int]
    tomography_flags: dict[str, dict[str, Any]]


def evaluate_supervised_eligibility(
    trees: pd.DataFrame,
    labels: pd.DataFrame,
) -> EligibilityResult:
    """Classify trees into eligible_supervised, unlabelled, and ineligible (F6).

    Unlabelled trees (no tomography row) are never assigned labels, weights, or sound
    status. `ambiguous_flag` and `quality_flag` are exposed without excluding trees.
    """
    if trees.empty:
        return EligibilityResult([], [], {}, {}, {}, {})

    tree_rows = {str(r["tree_id"]): r for _, r in trees.iterrows()}
    label_rows = (
        {str(r["tree_id"]): r for _, r in labels.iterrows()}
        if not labels.empty and "tree_id" in labels.columns
        else {}
    )

    eligible: list[str] = []
    unlabelled: list[str] = []
    ineligible: dict[str, str] = {}
    p_map: dict[str, float] = {}
    y30_map: dict[str, int] = {}
    flags_map: dict[str, dict[str, Any]] = {}

    for tid in sorted(tree_rows.keys()):
        t_row = tree_rows[tid]
        if tid not in label_rows:
            unlabelled.append(tid)
            continue

        l_row = label_rows[tid]
        amb = l_row.get("ambiguous_flag")
        qual = l_row.get("quality_flag")
        flags_map[tid] = {
            "ambiguous_flag": None if pd.isna(amb) else bool(amb),
            "quality_flag": None if pd.isna(qual) else str(qual),
        }

        reasons: list[str] = []
        pct = l_row.get("compromised_pct")
        if pd.isna(pct) or not (0.0 <= float(pct) <= 100.0):
            reasons.append("invalid_compromised_pct")
        else:
            expected = derive_all_labels(float(pct))
            for k, exp_v in expected.items():
                val = l_row.get(k)
                if pd.isna(val) or int(val) != exp_v:
                    reasons.append(f"derived_label_mismatch_{k}")

        p_val = l_row.get("sampling_probability")
        if pd.isna(p_val) or not (0.0 < float(p_val) <= 1.0):
            reasons.append("invalid_sampling_probability")

        block_id = t_row.get("street_block_id")
        ward_id = t_row.get("ward_id")
        if pd.isna(block_id) or not str(block_id).strip():
            reasons.append("missing_street_block_id")
        if pd.isna(ward_id) or not str(ward_id).strip():
            reasons.append("missing_ward_id")

        if reasons:
            ineligible[tid] = ";".join(reasons)
            continue

        eligible.append(tid)
        p_map[tid] = float(p_val)
        y30_map[tid] = int(l_row["y_30"])

    return EligibilityResult(
        eligible_supervised=eligible,
        unlabelled_tree_ids=unlabelled,
        ineligible_tree_ids=ineligible,
        sampling_probabilities=p_map,
        y30_by_tree=y30_map,
        tomography_flags=flags_map,
    )


def _greedy_group_kfold(
    group_to_trees: dict[str, list[str]],
    y30_by_tree: dict[str, int],
    n_folds: int,
    seed: int,
    component: str,
) -> list[Split]:
    """Deterministically assign groups to `n_folds` balancing positives and tree counts."""
    rng = np.random.default_rng(derive_seed(seed, component))
    groups = sorted(group_to_trees.keys())
    tie_breakers = {g: float(rng.random()) for g in groups}

    # Sort groups descending by (positive_count, tree_count), deterministic random tie-break
    ordered_groups = sorted(
        groups,
        key=lambda g: (
            sum(y30_by_tree.get(tid, 0) for tid in group_to_trees[g]),
            len(group_to_trees[g]),
            tie_breakers[g],
        ),
        reverse=True,
    )

    fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
    fold_pos = [0] * n_folds
    fold_total = [0] * n_folds

    for g in ordered_groups:
        g_pos = sum(y30_by_tree.get(tid, 0) for tid in group_to_trees[g])
        g_tot = len(group_to_trees[g])
        # Assign to fold with lowest (positives, total, seeded tie-break)
        fold_tie = [float(rng.random()) for _ in range(n_folds)]
        best_fold = min(
            range(n_folds),
            key=lambda f: (fold_pos[f], fold_total[f], fold_tie[f]),
        )
        fold_groups[best_fold].append(g)
        fold_pos[best_fold] += g_pos
        fold_total[best_fold] += g_tot

    all_trees_sorted = sorted(tid for tids in group_to_trees.values() for tid in tids)
    splits: list[Split] = []
    for f in range(n_folds):
        test_set = {tid for g in fold_groups[f] for tid in group_to_trees[g]}
        test_ids = sorted(test_set)
        train_ids = [tid for tid in all_trees_sorted if tid not in test_set]
        splits.append(
            Split(
                fold=f,
                train_tree_ids=train_ids,
                test_tree_ids=test_ids,
                train_counts={
                    "n_trees": len(train_ids),
                    "n_positives": sum(y30_by_tree.get(tid, 0) for tid in train_ids),
                },
                test_counts={
                    "n_trees": len(test_ids),
                    "n_positives": sum(y30_by_tree.get(tid, 0) for tid in test_ids),
                },
            )
        )
    return splits


def make_outer_splits(
    trees: pd.DataFrame,
    labels: pd.DataFrame,
    kind: Literal["block5", "lowo"],
    seed: int,
) -> Splits:
    """Create deterministic grouped outer CV splits ('block5' or 'lowo')."""
    if kind not in ("block5", "lowo"):
        raise ValueError(f"Unsupported split kind: {kind!r}; expected 'block5' or 'lowo'.")

    elig = evaluate_supervised_eligibility(trees, labels)
    if not elig.eligible_supervised:
        raise ValueError("Cannot create splits: zero supervised-eligible tomographed trees found.")

    trees_indexed = trees.set_index("tree_id")
    group_col = "street_block_id" if kind == "block5" else "ward_id"
    group_to_trees: dict[str, list[str]] = {}
    for tid in elig.eligible_supervised:
        grp = str(trees_indexed.loc[tid, group_col])
        group_to_trees.setdefault(grp, []).append(tid)

    if kind == "block5":
        if len(group_to_trees) < 5:
            raise ValueError(
                f"block5 requires at least 5 eligible street_block_id groups, "
                f"found {len(group_to_trees)}."
            )
        folds = _greedy_group_kfold(
            group_to_trees=group_to_trees,
            y30_by_tree=elig.y30_by_tree,
            n_folds=5,
            seed=seed,
            component="outer_block5",
        )
    else:
        if len(group_to_trees) < 2:
            raise ValueError(
                f"lowo requires at least 2 eligible ward_id groups, "
                f"found {len(group_to_trees)}."
            )
        wards_sorted = sorted(group_to_trees.keys())
        all_eligible = sorted(elig.eligible_supervised)
        folds = []
        for f, ward in enumerate(wards_sorted):
            test_set = set(group_to_trees[ward])
            test_ids = sorted(test_set)
            train_ids = [tid for tid in all_eligible if tid not in test_set]
            folds.append(
                Split(
                    fold=f,
                    train_tree_ids=train_ids,
                    test_tree_ids=test_ids,
                    train_counts={
                        "n_trees": len(train_ids),
                        "n_positives": sum(elig.y30_by_tree[tid] for tid in train_ids),
                    },
                    test_counts={
                        "n_trees": len(test_ids),
                        "n_positives": sum(elig.y30_by_tree[tid] for tid in test_ids),
                    },
                )
            )

    return Splits(
        kind=kind,
        seed=int(seed),
        schema_version=SCHEMA_VERSION,
        method=SPLIT_METHOD_NAME,
        folds=folds,
        eligible_supervised=elig.eligible_supervised,
        unlabelled_tree_ids=elig.unlabelled_tree_ids,
        ineligible_tree_ids=elig.ineligible_tree_ids,
        sampling_probabilities=elig.sampling_probabilities,
        tomography_flags=elig.tomography_flags,
    )


def inner_splits(
    train_tree_ids: list[str],
    n_inner: int | None = None,
    seed: int = 12345,
    *,
    trees: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> list[Split]:
    """Create deterministic street_block_id-grouped inner folds (PROVISIONAL F4).

    `trees` must be supplied so `street_block_id` grouping can be enforced (L4).
    """
    if trees is None:
        raise ValueError(
            "inner_splits requires `trees` (keyword argument) to group by street_block_id (L4, F4)."
        )
    if not train_tree_ids:
        raise ValueError("train_tree_ids must be non-empty.")

    trees_indexed = trees.set_index("tree_id")
    group_to_trees: dict[str, list[str]] = {}
    for tid in train_tree_ids:
        if tid not in trees_indexed.index:
            raise KeyError(f"train_tree_id {tid!r} not found in trees DataFrame.")
        blk = trees_indexed.loc[tid, "street_block_id"]
        if pd.isna(blk) or not str(blk).strip():
            raise ValueError(f"Tree {tid!r} has null/empty street_block_id.")
        group_to_trees.setdefault(str(blk), []).append(str(tid))

    n_blocks = len(group_to_trees)
    if n_blocks < 2:
        raise ValueError(
            "inner_splits requires at least 2 street_block_id groups in train_tree_ids, "
            f"found {n_blocks}."
        )

    k = min(4, n_blocks) if n_inner is None else int(n_inner)
    if k < 2:
        raise ValueError(f"n_inner must be >= 2, got {k}.")
    if k > n_blocks:
        raise ValueError(f"n_inner={k} exceeds number of training blocks ({n_blocks}).")

    y30_map: dict[str, int] = {}
    if labels is not None and not labels.empty:
        for _, row in labels.iterrows():
            tid = str(row["tree_id"])
            if pd.notna(row.get("y_30")):
                y30_map[tid] = int(row["y_30"])

    return _greedy_group_kfold(
        group_to_trees=group_to_trees,
        y30_by_tree=y30_map,
        n_folds=k,
        seed=seed,
        component=f"inner_{k}",
    )


def save_splits_json(
    path: Path | str,
    block5: Splits,
    lowo: Splits,
    data_root_fingerprint: str,
) -> Path:
    """Write block5 + lowo splits and metadata into a single JSON file (F7)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": block5.schema_version,
        "seed": block5.seed,
        "method": block5.method,
        "data_root_fingerprint": data_root_fingerprint,
        "eligible_supervised": block5.eligible_supervised,
        "unlabelled_tree_ids": block5.unlabelled_tree_ids,
        "ineligible_tree_ids": block5.ineligible_tree_ids,
        "sampling_probabilities": block5.sampling_probabilities,
        "tomography_flags": block5.tomography_flags,
        "block5": {
            "kind": block5.kind,
            "folds": [asdict(f) for f in block5.folds],
        },
        "lowo": {
            "kind": lowo.kind,
            "folds": [asdict(f) for f in lowo.folds],
        },
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return out_path
