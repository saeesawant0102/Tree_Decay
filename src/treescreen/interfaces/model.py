"""Step 0.2 model interface: fit on a fold's training trees, return one score per test tree.

Rules every model follows (docs/interfaces.md §3):

1. The runner creates a **fresh model per fold** from a factory (``Callable[[], TreeModel]``),
   so nothing fitted in one fold can reach another.
2. ``fit`` receives ``TrainData``: inputs and labels of the training trees only, plus their
   inner folds and groups for tuning. All tuning, scaling, imputation and detector fitting
   happen inside ``fit``, using inner folds only.
3. ``score`` receives ``TestData``: inputs of the test trees only — **no labels, no groups**.
   It returns a ``pd.Series`` indexed exactly by ``test.tree_ids``, finite floats, where a
   higher score means "more likely decayed" (a probability is fine but not required).
4. Inputs never contain banned columns (CR-3 §6.3); ``build_fold`` checks this again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from treescreen.interfaces import formats as F
from treescreen.interfaces.bundle import Bundle


@dataclass(frozen=True)
class TrainData:
    tree_ids: tuple[str, ...]
    y: pd.Series  # int 0/1 indexed by tree_id
    inner_folds: pd.Series  # int >= 0 indexed by tree_id (group-respecting)
    groups: pd.Series  # group_id indexed by tree_id — for custom inner splits only, NEVER a feature
    context: pd.DataFrame  # indexed by tree_id
    feature_views: pd.DataFrame | None  # rows of these trees (all 6 slots each)
    feature_trees: pd.DataFrame | None  # indexed by tree_id
    embeddings: pd.DataFrame | None  # rows of usable views of these trees
    cue_order: tuple[str, ...]
    repeat: int
    outer_fold: int
    seed: int


@dataclass(frozen=True)
class TestData:
    __test__ = False  # not a pytest test class

    tree_ids: tuple[str, ...]
    context: pd.DataFrame
    feature_views: pd.DataFrame | None
    feature_trees: pd.DataFrame | None
    embeddings: pd.DataFrame | None
    cue_order: tuple[str, ...]


@runtime_checkable
class TreeModel(Protocol):
    model_id: str

    def fit(self, train: TrainData) -> TreeModel: ...

    def score(self, test: TestData) -> pd.Series: ...


ModelFactory = Callable[[], TreeModel]


def _rows(df: pd.DataFrame | None, ids: set[str], *, index: bool = False) -> pd.DataFrame | None:
    if df is None:
        return None
    out = df[df["tree_id"].astype(str).isin(ids)].copy()
    F.check_no_banned_inputs(out, "model input")
    out = out.sort_values(
        [c for c in ("tree_id", "view_slot") if c in out.columns], kind="mergesort"
    )
    if index:
        out = out.set_index("tree_id", drop=True)
    return out.reset_index(drop=True) if not index else out


def build_fold(bundle: Bundle, repeat: int, outer_fold: int) -> tuple[TrainData, TestData]:
    """Split a bundle into the training and test data of one outer fold."""
    f = bundle.folds[
        (bundle.folds["repeat"] == repeat) & (bundle.folds["outer_fold"] == outer_fold)
    ]
    if f.empty:
        raise KeyError(f"no fold repeat={repeat} outer_fold={outer_fold}")
    tr = f[f["split"] == "train"].sort_values("tree_id")
    te = f[f["split"] == "test"].sort_values("tree_id")
    train_ids, test_ids = set(tr["tree_id"]), set(te["tree_id"])
    if train_ids & test_ids:
        raise ValueError("a tree is both train and test in this fold")
    labels = bundle.labels.set_index("tree_id")
    y = labels.loc[tr["tree_id"], "decayed"].astype(int)
    common = dict(cue_order=bundle.cue_order)
    train = TrainData(
        tree_ids=tuple(tr["tree_id"]),
        y=pd.Series(y.to_numpy(), index=pd.Index(tr["tree_id"], name="tree_id"), name="decayed"),
        inner_folds=pd.Series(
            tr["inner_fold"].astype(int).to_numpy(),
            index=pd.Index(tr["tree_id"], name="tree_id"),
            name="inner_fold",
        ),
        groups=pd.Series(
            tr["group_id"].to_numpy(),
            index=pd.Index(tr["tree_id"], name="tree_id"),
            name="group_id",
        ),
        context=_rows(bundle.context, train_ids, index=True),
        feature_views=_rows(bundle.feature_views, train_ids),
        feature_trees=_rows(bundle.feature_trees, train_ids, index=True),
        embeddings=_rows(bundle.embeddings, train_ids),
        repeat=int(repeat),
        outer_fold=int(outer_fold),
        seed=int(tr["seed"].iloc[0]),
        **common,
    )
    test = TestData(
        tree_ids=tuple(te["tree_id"]),
        context=_rows(bundle.context, test_ids, index=True),
        feature_views=_rows(bundle.feature_views, test_ids),
        feature_trees=_rows(bundle.feature_trees, test_ids, index=True),
        embeddings=_rows(bundle.embeddings, test_ids),
        **common,
    )
    return train, test


def check_scores(scores: pd.Series, test: TestData, model_id: str = "model") -> pd.Series:
    """Validate a model's output against the interface; return it ordered by test.tree_ids."""
    if not isinstance(scores, pd.Series):
        raise TypeError(f"{model_id}: score() must return a pandas Series indexed by tree_id")
    if scores.index.duplicated().any():
        raise ValueError(f"{model_id}: duplicate tree_ids in scores")
    if set(map(str, scores.index)) != set(test.tree_ids):
        raise ValueError(f"{model_id}: scores must cover exactly the test trees")
    vals = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError(f"{model_id}: scores must be finite numbers")
    s = pd.Series(vals, index=scores.index.map(str))
    return s.loc[list(test.tree_ids)]


def run_local_cv(
    factory: ModelFactory,
    bundle: Bundle,
    *,
    run_id: str = "local",
    repeats: list[int] | None = None,
) -> pd.DataFrame:
    """Minimal outer-CV loop (until Saee's runner, S3): returns a valid predictions table."""
    rows = []
    for r in repeats if repeats is not None else bundle.repeats:
        for k in bundle.outer_folds(r):
            train, test = build_fold(bundle, r, k)
            model = factory()
            fitted = model.fit(train)
            mid = getattr(fitted, "model_id", getattr(model, "model_id", "model"))
            s = check_scores(fitted.score(test), test, mid)
            rows += [
                {
                    "run_id": run_id,
                    "model_id": mid,
                    "repeat": r,
                    "outer_fold": k,
                    "tree_id": t,
                    "score": float(v),
                }
                for t, v in s.items()
            ]
    pred = pd.DataFrame(rows, columns=F.PREDICTIONS.column_names())
    errs = F.validate_predictions(pred, bundle.folds)
    if errs:
        raise ValueError("predictions invalid:\n  " + "\n  ".join(errs))
    return pred


class RandomScoreModel:
    """Reference model: seeded random scores (expected AUC ≈ 0.5). Useful for dry runs."""

    model_id = "random"

    def fit(self, train: TrainData) -> RandomScoreModel:
        self._rng = np.random.default_rng(train.seed + 1000 * train.outer_fold)
        return self

    def score(self, test: TestData) -> pd.Series:
        return pd.Series(self._rng.random(len(test.tree_ids)), index=list(test.tree_ids))
