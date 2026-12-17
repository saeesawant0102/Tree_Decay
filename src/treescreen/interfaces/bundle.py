"""Load a folder of Step 0 files ("bundle") and validate it as a whole.

Bundle layout (the same in Drive for real data and in tests/fixtures/step0 for fakes)::

    <root>/context.csv  groups.csv  labels.csv  folds.csv
    <root>/masks.csv                                 (+ the PNGs it lists)
    <root>/features/features_views.parquet  features_trees.parquet  feature_manifest.json
    <root>/embeddings/embeddings.parquet  embedding_manifest.json
    <root>/predictions.csv                           (written by the runner)

Only context, groups, labels and folds are required; the rest are loaded when present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from treescreen.interfaces import formats as F


class BundleError(ValueError):
    """Raised when a bundle fails validation (message lists every error)."""


@dataclass
class Bundle:
    root: Path
    context: pd.DataFrame
    groups: pd.DataFrame
    labels: pd.DataFrame
    folds: pd.DataFrame
    masks: pd.DataFrame | None = None
    feature_views: pd.DataFrame | None = None
    feature_trees: pd.DataFrame | None = None
    feature_manifest: dict[str, Any] = field(default_factory=dict)
    embeddings: pd.DataFrame | None = None
    embedding_manifest: dict[str, Any] = field(default_factory=dict)
    predictions: pd.DataFrame | None = None

    @property
    def provenance(self) -> str:
        return str(self.context["data_provenance"].iloc[0])

    @property
    def cue_order(self) -> tuple[str, ...]:
        return tuple(self.feature_manifest.get("cue_order", ()))

    @property
    def repeats(self) -> list[int]:
        return sorted(int(r) for r in self.folds["repeat"].unique())

    def outer_folds(self, repeat: int) -> list[int]:
        f = self.folds[self.folds["repeat"] == repeat]
        return sorted(int(k) for k in f["outer_fold"].unique())


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def load_bundle(root: Path | str, *, validate: bool = True) -> Bundle:
    """Read every present file of a bundle; raise BundleError listing all problems."""
    r = Path(root)
    required = {"context": F.CONTEXT, "groups": F.GROUPS, "labels": F.LABELS, "folds": F.FOLDS}
    missing = [spec.file for spec in required.values() if not (r / spec.file).exists()]
    if missing:
        raise BundleError(f"bundle {r}: missing required file(s) {missing}")
    b = Bundle(
        root=r,
        context=F.read_csv(r / F.CONTEXT.file, F.CONTEXT),
        groups=F.read_csv(r / F.GROUPS.file, F.GROUPS),
        labels=F.read_csv(r / F.LABELS.file, F.LABELS),
        folds=F.read_csv(r / F.FOLDS.file, F.FOLDS),
    )
    if (r / F.MASKS.file).exists():
        b.masks = F.read_csv(r / F.MASKS.file, F.MASKS)
    b.feature_views = _read_parquet(r / "features" / "features_views.parquet")
    b.feature_trees = _read_parquet(r / "features" / "features_trees.parquet")
    if (r / "features" / "feature_manifest.json").exists():
        b.feature_manifest = F.read_json(r / "features" / "feature_manifest.json")
    b.embeddings = _read_parquet(r / "embeddings" / "embeddings.parquet")
    if (r / "embeddings" / "embedding_manifest.json").exists():
        b.embedding_manifest = F.read_json(r / "embeddings" / "embedding_manifest.json")
    if (r / F.PREDICTIONS.file).exists():
        b.predictions = F.read_csv(r / F.PREDICTIONS.file, F.PREDICTIONS)
    if validate:
        errors = validate_bundle(b)
        if errors:
            raise BundleError("bundle invalid:\n  " + "\n  ".join(errors[:30]))
    return b


def validate_bundle(b: Bundle) -> list[str]:
    """All per-file checks plus cross-file consistency."""
    errs: list[str] = []
    errs += F.validate_context(b.context)
    errs += F.validate_groups(b.groups)
    errs += F.validate_labels(b.labels)
    errs += F.validate_folds(b.folds, groups=b.groups, labels=b.labels)
    if b.masks is not None:
        errs += F.validate_masks_index(b.masks, root=b.root)
    if b.feature_views is not None:
        errs += F.validate_feature_views(b.feature_views, b.feature_manifest)
    if b.feature_trees is not None:
        errs += F.validate_feature_trees(b.feature_trees)
    if b.embeddings is not None:
        errs += F.validate_embeddings(b.embeddings, b.embedding_manifest)
    if b.predictions is not None:
        errs += F.validate_predictions(b.predictions, b.folds)
    if errs:
        return errs

    ctx = set(b.context["tree_id"])
    for name, df in (("groups", b.groups), ("labels", b.labels)):
        if set(df["tree_id"]) != ctx:
            errs.append(f"{name}.csv and context.csv list different trees")
    if not set(b.folds["tree_id"]) <= ctx:
        errs.append("folds.csv has trees missing from context.csv")
    for name, df in (
        ("feature_views", b.feature_views),
        ("feature_trees", b.feature_trees),
        ("embeddings", b.embeddings),
        ("masks", b.masks),
    ):
        if df is not None and not set(df["tree_id"]) <= ctx:
            errs.append(f"{name} has trees missing from context.csv")
    if b.embeddings is not None and b.feature_views is not None:
        known = set(b.feature_views["view_id"])
        if not set(b.embeddings["view_id"]) <= known:
            errs.append("embeddings has view_ids missing from features_views")
    provs = {
        str(df["data_provenance"].iloc[0])
        for df in (
            b.context,
            b.groups,
            b.labels,
            b.feature_views,
            b.feature_trees,
            b.embeddings,
            b.masks,
        )
        if df is not None and len(df) and "data_provenance" in df.columns
    }
    if len(provs) > 1:
        errs.append(f"bundle mixes data_provenance values {sorted(provs)}")
    return errs
