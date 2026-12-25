"""Repeated nested grouped CV runner for any Step 0 TreeModel (S3, S5)."""

from __future__ import annotations

import hashlib
import importlib
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from treescreen.common.manifest import (
    collect_package_versions,
    get_git_state,
    hash_config,
)
from treescreen.common.seeds import derive_seed
from treescreen.evaluation.metrics import DEFAULT_BUDGET, compute_metric
from treescreen.interfaces import formats as F
from treescreen.interfaces.bundle import Bundle
from treescreen.interfaces.model import (
    ModelFactory,
    RandomScoreModel,
    TestData,
    TrainData,
    TreeModel,
    build_fold,
    check_scores,
)

ShuffleMode = Literal["none", "global", "within_group"]
SHUFFLE_MODES: tuple[str, ...] = ("none", "global", "within_group")


@dataclass(frozen=True)
class ModelSpec:
    """Model specification supporting single or inner-fold-tuned candidate factories."""

    model_id: str
    candidates: tuple[ModelFactory, ...]
    candidate_configs: tuple[dict[str, Any], ...] | None = None
    is_probability: bool = False

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if not self.candidates:
            raise ValueError(f"{self.model_id}: at least one candidate factory is required")
        if self.candidate_configs is not None and len(self.candidate_configs) != len(
            self.candidates
        ):
            raise ValueError(
                f"{self.model_id}: candidate_configs length must match candidates length"
            )


class DummyCovariateModel:
    """Tiny deterministic logistic model for tests and dry runs (Step 0 TreeModel).

    Imputes missing numeric covariates with training medians and encodes
    training-seen categories only inside ``fit``.
    """

    def __init__(
        self,
        *,
        model_id: str = "dummy_cov",
        c_reg: float = 1.0,
        use_cues: bool = False,
    ) -> None:
        self.model_id = model_id
        self.c_reg = float(c_reg)
        self.use_cues = bool(use_cues)

    def _design_matrix(self, data: TrainData | TestData, *, fit: bool) -> np.ndarray:
        ctx = data.context.loc[list(data.tree_ids)]
        dbh = pd.to_numeric(ctx["dbh_cm"], errors="coerce").to_numpy(dtype=float)
        height = pd.to_numeric(ctx["height_m"], errors="coerce").to_numpy(dtype=float)
        if fit:
            self.dbh_median_ = float(np.nanmedian(dbh)) if np.isfinite(dbh).any() else 0.0
            self.height_median_ = float(np.nanmedian(height)) if np.isfinite(height).any() else 0.0
            self.genera_ = tuple(sorted(ctx["genus"].dropna().astype(str).unique()))
        dbh = np.where(np.isfinite(dbh), dbh, self.dbh_median_)
        height = np.where(np.isfinite(height), height, self.height_median_)
        conifer = ctx["leaf_type"].astype(str).eq("conifer").to_numpy(dtype=float)
        cols = [dbh, height, conifer]
        genus_str = ctx["genus"].astype(str).to_numpy()
        for g in self.genera_:
            cols.append((genus_str == g).astype(float))

        if self.use_cues and data.feature_views is not None:
            cue_cols = [f"cue_{c}" for c in data.cue_order]
            fv = data.feature_views
            valid = fv["mask"].astype(bool)
            medians = (
                fv.loc[valid, ["tree_id", *cue_cols]]
                .groupby("tree_id", sort=False)
                .median(numeric_only=True)
            )
            aligned = medians.reindex(list(data.tree_ids))
            cue_arr = aligned[cue_cols].to_numpy(dtype=float)
            if fit:
                self.cue_medians_ = np.where(
                    np.isfinite(np.nanmedian(cue_arr, axis=0)),
                    np.nanmedian(cue_arr, axis=0),
                    0.0,
                )
            for j in range(cue_arr.shape[1]):
                col = cue_arr[:, j]
                cols.append(np.where(np.isfinite(col), col, self.cue_medians_[j]))

        return np.column_stack(cols)

    def fit(self, train: TrainData) -> DummyCovariateModel:
        x = self._design_matrix(train, fit=True)
        y = train.y.loc[list(train.tree_ids)].to_numpy(dtype=int)
        self.scaler_ = StandardScaler().fit(x)
        xs = self.scaler_.transform(x)
        uniq = np.unique(y)
        if len(uniq) < 2:
            self.constant_prob_ = float(uniq[0])
            self.clf_ = None
        else:
            self.constant_prob_ = None
            self.clf_ = LogisticRegression(
                C=self.c_reg,
                random_state=int(train.seed),
                max_iter=500,
            ).fit(xs, y)
        return self

    def score(self, test: TestData) -> pd.Series:
        x = self._design_matrix(test, fit=False)
        xs = self.scaler_.transform(x)
        if self.clf_ is None:
            probs = np.full(len(test.tree_ids), float(self.constant_prob_), dtype=float)
        else:
            probs = self.clf_.predict_proba(xs)[:, 1]
        return pd.Series(probs, index=list(test.tree_ids), dtype=float)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_df_csv(df: pd.DataFrame) -> str:
    return _sha256_bytes(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shuffle_labels(
    labels: pd.DataFrame,
    groups: pd.DataFrame | None = None,
    *,
    mode: ShuffleMode = "none",
    seed: int = 12345,
) -> pd.DataFrame:
    """Permute ``decayed`` labels once before training/selection (S3/S5).

    Modes:
    - ``"none"``: return a copy unchanged.
    - ``"global"``: permute ``decayed`` across all ``labelled`` trees once.
    - ``"within_group"``: permute ``decayed`` within each ``group_id``, preserving
      each group's exact decay rate (diagnostic shortcut check).
    """
    if mode not in SHUFFLE_MODES:
        raise ValueError(f"Unknown shuffle mode {mode!r}; expected one of {SHUFFLE_MODES}")
    out = labels.copy()
    if mode == "none":
        return out

    errs = F.validate_labels(out)
    if errs:
        raise ValueError("Invalid labels table for shuffling:\n  " + "\n  ".join(errs))

    lab_mask = out["label_status"].eq("labelled")
    if not lab_mask.any():
        raise ValueError("Cannot shuffle labels: zero 'labelled' rows.")

    rng = np.random.default_rng(seed)

    if mode == "global":
        # Sort by tree_id before permuting so shuffling is independent of input row order.
        ordered_idx = out.loc[lab_mask].sort_values("tree_id", kind="mergesort").index
        vals = out.loc[ordered_idx, "decayed"].to_numpy().copy()
        perm = rng.permutation(len(vals))
        out.loc[ordered_idx, "decayed"] = vals[perm]
        return out

    # within_group
    if groups is None:
        raise ValueError("groups table is required for shuffle mode 'within_group'.")
    g_errs = F.validate_groups(groups)
    if g_errs:
        raise ValueError("Invalid groups table for within-group shuffle:\n  " + "\n  ".join(g_errs))

    g_map = groups.set_index("tree_id")["group_id"].astype(str)
    lab_trees = out.loc[lab_mask, "tree_id"].astype(str)
    missing = sorted(set(lab_trees) - set(g_map.index.astype(str)))
    if missing:
        raise ValueError(f"Labelled tree(s) missing from groups.csv: {missing[:5]}")

    lab_df = out.loc[lab_mask, ["tree_id", "decayed"]].copy()
    lab_df["group_id"] = g_map.loc[lab_df["tree_id"].astype(str)].to_numpy()
    for _, grp_df in lab_df.groupby("group_id", sort=True):
        ordered_idx = grp_df.sort_values("tree_id", kind="mergesort").index
        vals = out.loc[ordered_idx, "decayed"].to_numpy().copy()
        perm = rng.permutation(len(vals))
        out.loc[ordered_idx, "decayed"] = vals[perm]
    return out


def _subset_rows(
    df: pd.DataFrame | None, ids: set[str], *, index: bool = False
) -> pd.DataFrame | None:
    if df is None:
        return None
    if index:
        sub = df.loc[df.index.astype(str).isin(ids)].copy()
        return sub.sort_index(kind="mergesort")
    sub = df[df["tree_id"].astype(str).isin(ids)].copy()
    sort_cols = [c for c in ("tree_id", "view_slot") if c in sub.columns]
    return sub.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def _split_inner_fold(
    outer_train: TrainData,
    val_inner_fold: int,
) -> tuple[TrainData, TestData, pd.Series]:
    """Isolate one inner validation fold from outer_train without touching labels in TestData."""
    val_mask = outer_train.inner_folds == val_inner_fold
    tr_ids = tuple(t for t in outer_train.tree_ids if not bool(val_mask.loc[t]))
    va_ids = tuple(t for t in outer_train.tree_ids if bool(val_mask.loc[t]))
    if not tr_ids or not va_ids:
        raise ValueError(f"Inner fold {val_inner_fold} produced empty train or validation split.")

    tr_set, va_set = set(tr_ids), set(va_ids)
    tr_groups = set(outer_train.groups.loc[list(tr_ids)].astype(str))
    va_groups = set(outer_train.groups.loc[list(va_ids)].astype(str))
    if tr_groups & va_groups:
        raise ValueError(f"Inner fold {val_inner_fold} splits a group across inner train/val.")

    inner_train = TrainData(
        tree_ids=tr_ids,
        y=outer_train.y.loc[list(tr_ids)].copy(),
        inner_folds=outer_train.inner_folds.loc[list(tr_ids)].copy(),
        groups=outer_train.groups.loc[list(tr_ids)].copy(),
        context=_subset_rows(outer_train.context, tr_set, index=True),
        feature_views=_subset_rows(outer_train.feature_views, tr_set),
        feature_trees=_subset_rows(outer_train.feature_trees, tr_set, index=True),
        embeddings=_subset_rows(outer_train.embeddings, tr_set),
        cue_order=outer_train.cue_order,
        repeat=outer_train.repeat,
        outer_fold=outer_train.outer_fold,
        seed=int(derive_seed(outer_train.seed, f"inner_fold_{val_inner_fold}")),
    )
    inner_val = TestData(
        tree_ids=va_ids,
        context=_subset_rows(outer_train.context, va_set, index=True),
        feature_views=_subset_rows(outer_train.feature_views, va_set),
        feature_trees=_subset_rows(outer_train.feature_trees, va_set, index=True),
        embeddings=_subset_rows(outer_train.embeddings, va_set),
        cue_order=outer_train.cue_order,
    )
    y_val = outer_train.y.loc[list(va_ids)].copy()
    return inner_train, inner_val, y_val


def _select_candidate_on_inner_folds(
    spec: ModelSpec,
    outer_train: TrainData,
    *,
    candidates: Sequence[ModelFactory],
    configs: Sequence[dict[str, Any]],
    selection_metric: str,
    budget: float,
) -> tuple[int, ModelFactory, dict[str, Any]]:
    """Evaluate all candidates on inner folds using pooled OOF inner validation scores."""
    if len(candidates) == 1:
        return (
            0,
            candidates[0],
            {"selected_index": 0, "selected_config": configs[0], "inner_scores": None},
        )

    inner_fold_ids = sorted(int(f) for f in outer_train.inner_folds.unique())
    if len(inner_fold_ids) < 2:
        raise ValueError("Inner-fold tuning requires at least 2 inner folds.")

    # Pre-build inner splits once so every candidate sees the exact same inner partitions.
    inner_splits = [_split_inner_fold(outer_train, j) for j in inner_fold_ids]

    candidate_scores: list[float] = []
    for factory in candidates:
        oof_y: list[np.ndarray] = []
        oof_s: list[np.ndarray] = []
        for inner_train, inner_val, y_val in inner_splits:
            model = factory()
            fitted = model.fit(inner_train)
            mid = getattr(fitted, "model_id", spec.model_id)
            preds = check_scores(fitted.score(inner_val), inner_val, mid)
            oof_y.append(y_val.loc[list(inner_val.tree_ids)].to_numpy(dtype=int))
            oof_s.append(preds.loc[list(inner_val.tree_ids)].to_numpy(dtype=float))
        score_val = compute_metric(
            selection_metric,
            np.concatenate(oof_y),
            np.concatenate(oof_s),
            budget=budget,
        )
        candidate_scores.append(float(score_val))

    # Higher is better for recall_at_budget, pr_auc, roc_auc; lower is better for brier.
    lower_is_better = selection_metric.strip().lower() == "brier"
    valid_indices = [i for i, v in enumerate(candidate_scores) if np.isfinite(v)]
    if not valid_indices:
        best_idx = 0
    elif lower_is_better:
        best_idx = min(valid_indices, key=lambda i: (candidate_scores[i], i))
    else:
        best_idx = max(valid_indices, key=lambda i: (candidate_scores[i], -i))

    return (
        best_idx,
        candidates[best_idx],
        {
            "selected_index": int(best_idx),
            "selected_config": configs[best_idx],
            "selection_metric": selection_metric,
            "inner_scores": candidate_scores,
        },
    )


def _check_bundle_security(bundle: Bundle) -> None:
    """Fail-closed check that no banned input columns or Po-marking photos appear."""
    for name, df in (
        ("context", bundle.context),
        ("feature_views", bundle.feature_views),
        ("feature_trees", bundle.feature_trees),
        ("embeddings", bundle.embeddings),
    ):
        if df is not None:
            F.check_no_banned_inputs(df, name)
    if bundle.masks is not None and "mask_path" in bundle.masks.columns:
        for p in bundle.masks["mask_path"].dropna().astype(str):
            parts = Path(p).parts
            if "Po" in parts:
                raise ValueError(
                    f"masks: after-marking ('Po') photo path is banned (CR-3 §6.3): {p}"
                )


def _normalize_models(
    models: Sequence[ModelFactory | ModelSpec] | Mapping[str, ModelFactory | ModelSpec],
    *,
    tuning_budget: int | None,
    enforce_equal_budget: bool,
    budget_policy: Literal["strict", "sample"],
    seed: int,
) -> tuple[list[ModelSpec], dict[str, tuple[tuple[ModelFactory, ...], tuple[dict[str, Any], ...]]]]:
    items: list[ModelFactory | ModelSpec]
    if isinstance(models, Mapping):
        items = list(models.values())
    else:
        items = list(models)
    if not items:
        raise ValueError("models must be a non-empty sequence or mapping of models.")

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for item in items:
        if isinstance(item, ModelSpec):
            spec = item
        else:
            probe = item()
            if not isinstance(probe, TreeModel):
                raise TypeError(f"Model factory {item!r} did not return a TreeModel instance.")
            mid = str(probe.model_id)
            spec = ModelSpec(model_id=mid, candidates=(item,))
        if spec.model_id in seen_ids:
            raise ValueError(f"Duplicate model_id {spec.model_id!r} passed to run_cv.")
        seen_ids.add(spec.model_id)
        specs.append(spec)

    if tuning_budget is not None and (isinstance(tuning_budget, bool) or tuning_budget < 1):
        raise ValueError(f"tuning_budget must be >= 1, got {tuning_budget!r}")

    resolved_candidates: dict[str, tuple[tuple[ModelFactory, ...], tuple[dict[str, Any], ...]]] = {}
    tuned_counts: list[int] = []

    for spec in specs:
        cands = list(spec.candidates)
        cfgs = (
            list(spec.candidate_configs)
            if spec.candidate_configs is not None
            else [{"candidate_index": i} for i in range(len(cands))]
        )
        if tuning_budget is not None and len(cands) > tuning_budget:
            if budget_policy == "strict":
                raise ValueError(
                    f"Model {spec.model_id!r} has {len(cands)} candidates exceeding "
                    f"tuning_budget={tuning_budget} (DR-17)."
                )
            rng = np.random.default_rng(derive_seed(seed, f"budget_{spec.model_id}"))
            chosen = sorted(
                int(i) for i in rng.choice(len(cands), size=tuning_budget, replace=False)
            )
            cands = [cands[i] for i in chosen]
            cfgs = [cfgs[i] for i in chosen]
        if len(cands) > 1:
            tuned_counts.append(len(cands))
        resolved_candidates[spec.model_id] = (tuple(cands), tuple(cfgs))

    if enforce_equal_budget and len(set(tuned_counts)) > 1:
        raise ValueError(
            "DR-17 equal tuning budget violated across tuned models: "
            f"candidate counts {tuned_counts}."
        )

    return specs, resolved_candidates


def run_cv(
    bundle: Bundle,
    models: Sequence[ModelFactory | ModelSpec] | Mapping[str, ModelFactory | ModelSpec],
    *,
    run_id: str = "cv_run",
    repeats: Sequence[int] | None = None,
    shuffle_mode: ShuffleMode = "none",
    shuffle_seed: int | None = None,
    base_seed: int = 12345,
    tuning_budget: int | None = None,
    enforce_equal_budget: bool = True,
    budget_policy: Literal["strict", "sample"] = "strict",
    selection_metric: str = "pr_auc",
    selection_budget: float = DEFAULT_BUDGET,
    out_dir: Path | str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run nested grouped CV across all outer folds and repeats for any TreeModel(s).

    - Never exposes outer test labels or groups to ``fit`` or inner selection.
    - Refuses banned input columns before any fold executes.
    - Applies ``shuffle_mode`` ONCE to labelled trees before any training/selection.
    - Writes Step 0 ``predictions.csv`` and ``run_metadata.json`` when ``out_dir`` is set.
    """
    _check_bundle_security(bundle)
    specs, resolved_cands = _normalize_models(
        models,
        tuning_budget=tuning_budget,
        enforce_equal_budget=enforce_equal_budget,
        budget_policy=budget_policy,
        seed=base_seed,
    )

    eff_shuffle_seed = int(base_seed if shuffle_seed is None else shuffle_seed)
    orig_labels = bundle.labels.copy()
    effective_labels = shuffle_labels(
        orig_labels,
        bundle.groups,
        mode=shuffle_mode,
        seed=eff_shuffle_seed,
    )
    active_bundle = replace(bundle, labels=effective_labels)

    active_repeats = list(repeats) if repeats is not None else active_bundle.repeats
    if not active_repeats:
        raise ValueError("No repeats available in folds.csv.")

    pred_rows: list[dict[str, Any]] = []
    model_metadata: list[dict[str, Any]] = []

    for spec in specs:
        cands, cfgs = resolved_cands[spec.model_id]
        fold_selections: list[dict[str, Any]] = []
        for r in active_repeats:
            for k in active_bundle.outer_folds(r):
                outer_train, outer_test = build_fold(active_bundle, r, k)
                _, win_factory, sel_info = _select_candidate_on_inner_folds(
                    spec,
                    outer_train,
                    candidates=cands,
                    configs=cfgs,
                    selection_metric=selection_metric,
                    budget=selection_budget,
                )
                fold_selections.append(
                    {
                        "repeat": int(r),
                        "outer_fold": int(k),
                        "fold_seed": int(outer_train.seed),
                        **sel_info,
                    }
                )
                model = win_factory()
                fitted = model.fit(outer_train)
                scores = check_scores(fitted.score(outer_test), outer_test, spec.model_id)
                for tid, val in scores.items():
                    pred_rows.append(
                        {
                            "run_id": run_id,
                            "model_id": spec.model_id,
                            "repeat": int(r),
                            "outer_fold": int(k),
                            "tree_id": str(tid),
                            "score": float(val),
                        }
                    )
        model_metadata.append(
            {
                "model_id": spec.model_id,
                "n_candidates_evaluated": len(cands),
                "is_probability": spec.is_probability,
                "fold_selections": fold_selections,
            }
        )

    predictions = pd.DataFrame(pred_rows, columns=F.PREDICTIONS.column_names())
    # Validate against active repeat rows of folds.csv.
    folds_subset = active_bundle.folds[active_bundle.folds["repeat"].isin(active_repeats)]
    p_errs = F.validate_predictions(predictions, folds_subset)
    if p_errs:
        raise ValueError("Generated predictions failed validation:\n  " + "\n  ".join(p_errs))

    provenance = active_bundle.provenance
    notice = (
        "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        if provenance == "synthetic"
        else "Inspection prioritisation only; never a safety certification."
    )
    repo_root = Path(__file__).resolve().parents[3]
    git_state = get_git_state(repo_root)
    run_cfg = {
        "run_id": run_id,
        "repeats": [int(r) for r in active_repeats],
        "shuffle_mode": shuffle_mode,
        "shuffle_seed": eff_shuffle_seed if shuffle_mode != "none" else None,
        "base_seed": int(base_seed),
        "tuning_budget": tuning_budget,
        "enforce_equal_budget": enforce_equal_budget,
        "selection_metric": selection_metric,
        "selection_budget": float(selection_budget),
        "models": [s.model_id for s in specs],
        **(config or {}),
    }

    root = Path(active_bundle.root)
    checksums = {
        "labels_sha256": _file_sha256(root / F.LABELS.file) or _sha256_df_csv(orig_labels),
        "effective_labels_sha256": _sha256_df_csv(effective_labels),
        "folds_sha256": _file_sha256(root / F.FOLDS.file) or _sha256_df_csv(active_bundle.folds),
        "context_sha256": _file_sha256(root / F.CONTEXT.file),
        "groups_sha256": _file_sha256(root / F.GROUPS.file),
        "features_views_sha256": _file_sha256(root / "features" / "features_views.parquet"),
        "features_trees_sha256": _file_sha256(root / "features" / "features_trees.parquet"),
        "embeddings_sha256": _file_sha256(root / "embeddings" / "embeddings.parquet"),
    }

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "interfaces_version": F.INTERFACES_VERSION,
        "data_provenance": provenance,
        "notice": notice,
        "git_commit": git_state["git_commit"],
        "git_dirty": git_state["git_dirty"],
        "config": run_cfg,
        "config_hash": hash_config(run_cfg),
        "checksums": checksums,
        "models": model_metadata,
        "python_version": platform.python_version(),
        "package_versions": collect_package_versions(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        F.write_csv(predictions, out_path / "predictions.csv")
        F.write_json(metadata, out_path / "run_metadata.json")
        if shuffle_mode != "none":
            F.write_csv(effective_labels, out_path / "effective_labels.csv")

    return {
        "predictions": predictions,
        "metadata": metadata,
        "effective_labels": effective_labels,
    }


def build_model_registry() -> dict[str, ModelSpec]:
    """Built-in models implementing the Step 0 TreeModel protocol."""
    return {
        "random": ModelSpec(
            model_id="random",
            candidates=(RandomScoreModel,),
            is_probability=True,
        ),
        "dummy_cov": ModelSpec(
            model_id="dummy_cov",
            candidates=(lambda: DummyCovariateModel(model_id="dummy_cov", use_cues=False),),
            is_probability=True,
        ),
        "dummy_cue": ModelSpec(
            model_id="dummy_cue",
            candidates=(lambda: DummyCovariateModel(model_id="dummy_cue", use_cues=True),),
            is_probability=True,
        ),
    }


def resolve_model_entry(entry: str) -> ModelFactory | ModelSpec:
    """Resolve a built-in model key or ``module.path:attribute`` TreeModel factory."""
    reg = build_model_registry()
    if entry in reg:
        return reg[entry]
    if ":" not in entry:
        raise ValueError(
            f"Unknown model {entry!r}; pass one of {sorted(reg)} or 'pkg.module:Factory'."
        )
    mod_name, attr_name = entry.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    if isinstance(obj, ModelSpec) or callable(obj):
        return obj
    raise TypeError(f"Resolved object {entry!r} is neither a ModelSpec nor a callable factory.")
