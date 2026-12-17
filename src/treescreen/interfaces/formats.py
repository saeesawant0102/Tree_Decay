"""Step 0.1 file formats shared by every stream (docs/interfaces.md).

Each format is a ``TableSpec``: named, typed columns plus rules. ``validate_<format>``
functions return a list of human-readable errors (empty list = valid). They never
modify the input. Formats are versioned by ``INTERFACES_VERSION``.

Real data never enters Git: these specs describe files that live in Tanish's Drive
(real) or in ``tests/fixtures/step0/`` (synthetic).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INTERFACES_VERSION = "1.0.0"
PROVENANCE_VALUES = ("real", "synthetic")
LEAF_TYPES = ("broadleaf", "conifer")
LABEL_STATUS = ("labelled", "uncertain")
SPLIT_VALUES = ("train", "test")
V_MAX = 6

# Cue sets (CR-3 §4.3). Columns are cue_<name> and q_<name>, in this order.
CUE_SETS: dict[str, tuple[str, ...]] = {
    "park_rgb_v1": ("a", "beta", "lambda", "omega"),
    "mumbai_v1": ("a", "s", "lambda", "tau"),
}
DEFAULT_CUE_SET = "park_rgb_v1"

# CR-3 §6.3 banned model inputs (plus label and group variables). Compared after
# lower-casing and stripping; any model-input table holding one of these is rejected.
BANNED_INPUT_COLUMNS: frozenset[str] = frozenset(
    {
        # labels and anything derived from the tomograms
        "label",
        "y",
        "y30",
        "decayed",
        "label_status",
        "compromised_pct",
        "compromised_fraction",
        "label_source",
        "tof_estimate_pct",
        "tof_status",
        "layers_height_m_pct",
        "severity",
        "decay",
        "decay_presence",
        "decay_notes",
        "decay_description",
        "felled",
        "felling",
        "felling_recommendation",
        "tomograph_levels",
        "tomography_levels",
        "stem_shape",
        # group variables: used only to build folds, never as features
        "group_id",
        "site_id",
        "site",
        "locality",
        "circuit",
        "street_block_id",
        "ward_id",
        "survey_date",
        "capture_date",
        "date",
    }
)

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_MASK_SOURCE = re.compile(r"^(auto|manual):[A-Za-z0-9_.\-]+$")
_EMB_COL = re.compile(r"^emb_(\d{3,4})$")


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # "str" | "int" | "float" | "bool"
    nullable: bool = False
    allowed: tuple[Any, ...] | None = None
    min: float | None = None
    max: float | None = None
    max_exclusive: bool = False
    description: str = ""


@dataclass(frozen=True)
class TableSpec:
    name: str
    file: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    description: str = ""
    model_input: bool = False  # True => banned-column check applies
    extra_columns_allowed: bool = False

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


def _id(name: str, description: str = "") -> Column:
    return Column(name, "str", description=description)


PROV = Column("data_provenance", "str", allowed=PROVENANCE_VALUES, description="real | synthetic")

CONTEXT = TableSpec(
    name="context",
    file="context.csv",
    key=("tree_id",),
    model_input=True,
    description="One row per tree: covariates a model may use (B1-cov inputs).",
    columns=(
        _id("tree_id"),
        Column("genus", "str", description="botanical genus, e.g. Picea"),
        Column("leaf_type", "str", allowed=LEAF_TYPES),
        Column(
            "height_m",
            "float",
            nullable=True,
            min=0.0,
            description="tree height (m); null if unknown",
        ),
        Column(
            "dbh_cm",
            "float",
            nullable=True,
            min=0.0,
            description="DBH (cm) = scan circumference / pi; null if unknown",
        ),
        PROV,
    ),
)

GROUPS = TableSpec(
    name="groups",
    file="groups.csv",
    key=("tree_id",),
    description="One row per tree: validation groups. Never a model input.",
    columns=(
        _id("tree_id"),
        _id("group_id", "validation block: rope-park circuit, Mastov survey date, or locality"),
        _id("site_id", "locality, for leave-one-site-out (RQ4)"),
        PROV,
    ),
)

LABELS = TableSpec(
    name="labels",
    file="labels.csv",
    key=("tree_id",),
    description="One row per tree: binary reference label at the threshold. Never a model input.",
    columns=(
        _id("tree_id"),
        Column("label_status", "str", allowed=LABEL_STATUS),
        Column(
            "decayed",
            "int",
            nullable=True,
            allowed=(0, 1),
            description="1 = defect area >= threshold at any height; null iff uncertain",
        ),
        Column("threshold_pct", "float", min=0.0, max=100.0),
        PROV,
    ),
)

FOLDS = TableSpec(
    name="folds",
    file="folds.csv",
    key=("repeat", "outer_fold", "tree_id"),
    description="Long format: one row per (repeat, outer fold, tree). Labelled trees only.",
    columns=(
        Column("repeat", "int", min=0),
        Column("outer_fold", "int", min=0),
        _id("tree_id"),
        Column("split", "str", allowed=SPLIT_VALUES),
        Column("inner_fold", "int", min=-1, description="0..K-1 for train rows, -1 for test rows"),
        _id("group_id"),
        Column("seed", "int", min=0, description="seed used to make this repeat"),
    ),
)

MASKS = TableSpec(
    name="masks",
    file="masks.csv",
    key=("view_id", "source"),
    description="Index of trunk masks (PNG files) for views.",
    columns=(
        _id("tree_id"),
        _id("view_id"),
        Column("source", "str", description="auto:<backend> or manual:<annotator>"),
        Column("mask_path", "str", description="POSIX path relative to the bundle root"),
        Column("height", "int", min=1),
        Column("width", "int", min=1),
        PROV,
    ),
)

FEATURE_TREES = TableSpec(
    name="feature_trees",
    file="features/features_trees.parquet",
    key=("tree_id",),
    model_input=True,
    description="One row per tree: lean fit from all views.",
    columns=(
        _id("tree_id"),
        Column("lean_tx", "float", nullable=True),
        Column("lean_ty", "float", nullable=True),
        Column("lean_valid", "bool"),
        Column("n_usable_views", "int", min=0, max=V_MAX),
        PROV,
    ),
)

PREDICTIONS = TableSpec(
    name="predictions",
    file="predictions.csv",
    key=("run_id", "model_id", "repeat", "tree_id"),
    description="One out-of-fold score per (run, model, repeat, tree). No labels.",
    columns=(
        _id("run_id"),
        _id("model_id"),
        Column("repeat", "int", min=0),
        Column("outer_fold", "int", min=0),
        _id("tree_id"),
        Column("score", "float", description="higher = more likely decayed; finite"),
    ),
)


def feature_view_spec(cue_set: str = DEFAULT_CUE_SET) -> TableSpec:
    """Per-view feature table for a cue set (generalises Phase 2 Contract C2)."""
    if cue_set not in CUE_SETS:
        raise ValueError(f"unknown cue_set {cue_set!r}; known: {sorted(CUE_SETS)}")
    cues = CUE_SETS[cue_set]
    return TableSpec(
        name="feature_views",
        file="features/features_views.parquet",
        key=("tree_id", "view_slot"),
        model_input=True,
        description=f"One row per tree x view slot, cue set {cue_set}.",
        columns=(
            _id("tree_id"),
            _id("view_id"),
            Column("view_slot", "int", min=0, max=V_MAX - 1),
            Column("azimuth_deg", "float", min=0.0, max=360.0, max_exclusive=True),
            Column("mask", "bool"),
            *(Column(f"cue_{c}", "float", nullable=True) for c in cues),
            *(Column(f"q_{c}", "float", min=0.0, max=1.0) for c in cues),
            PROV,
        ),
    )


def embedding_spec(dim: int) -> TableSpec:
    if dim < 1:
        raise ValueError("embedding dim must be >= 1")
    width = max(3, len(str(dim - 1)))
    return TableSpec(
        name="embeddings",
        file="embeddings/embeddings.parquet",
        key=("view_id",),
        model_input=True,
        description=f"One row per usable view: {dim}-d image embedding of the trunk crop.",
        columns=(
            _id("tree_id"),
            _id("view_id"),
            Column("view_slot", "int", min=0, max=V_MAX - 1),
            *(Column(f"emb_{i:0{width}d}", "float") for i in range(dim)),
            PROV,
        ),
    )


def embedding_columns(dim: int) -> list[str]:
    return [c.name for c in embedding_spec(dim).columns if c.name.startswith("emb_")]


# --------------------------------------------------------------------------- validation


def banned_columns(columns: Iterable[str]) -> list[str]:
    """Names in ``columns`` that are banned model inputs (CR-3 §6.3)."""
    return sorted(c for c in columns if str(c).strip().lower() in BANNED_INPUT_COLUMNS)


def check_no_banned_inputs(df: pd.DataFrame, table: str = "table") -> None:
    """Fail closed: raise ValueError if a model-input table holds a banned column."""
    bad = banned_columns(df.columns)
    if bad:
        raise ValueError(f"{table}: banned model-input column(s) {bad} (CR-3 §6.3)")


def _check_column(df: pd.DataFrame, col: Column, table: str) -> list[str]:
    errs: list[str] = []
    s = df[col.name]
    null = s.isna()
    if null.any() and not col.nullable:
        errs.append(f"{table}.{col.name}: {int(null.sum())} null value(s) not allowed")
    vals = s[~null]
    if vals.empty:
        return errs
    if col.dtype == "str":
        bad = vals[~vals.map(lambda v: isinstance(v, str) and v.strip() != "")]
        if not bad.empty:
            errs.append(f"{table}.{col.name}: non-string or empty values")
        if col.name.endswith("_id") and col.name not in ("model_id", "run_id"):
            bad_id = vals[~vals.astype(str).map(lambda v: bool(_ID.match(v)))]
            if not bad_id.empty:
                errs.append(f"{table}.{col.name}: invalid id(s) {bad_id.astype(str).tolist()[:3]}")
    elif col.dtype == "bool":
        if not vals.map(lambda v: isinstance(v, bool | np.bool_)).all():
            errs.append(f"{table}.{col.name}: values must be booleans")
        return errs
    else:
        num = pd.to_numeric(vals, errors="coerce")
        if num.isna().any():
            errs.append(f"{table}.{col.name}: non-numeric values")
            return errs
        arr = num.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            errs.append(f"{table}.{col.name}: non-finite values")
            return errs
        if col.dtype == "int" and not np.all(arr == np.round(arr)):
            errs.append(f"{table}.{col.name}: values must be integers")
        if col.min is not None and (arr < col.min).any():
            errs.append(f"{table}.{col.name}: values below {col.min}")
        if col.max is not None:
            over = (arr >= col.max) if col.max_exclusive else (arr > col.max)
            if over.any():
                at = "or at " if col.max_exclusive else ""
                errs.append(f"{table}.{col.name}: values above {at}{col.max}")
        vals = num
    if col.allowed is not None:
        bad = vals[~vals.isin(col.allowed)]
        if not bad.empty:
            shown = sorted(set(bad.astype(str)))[:5]
            errs.append(f"{table}.{col.name}: values {shown} not in {list(col.allowed)}")
    return errs


def validate_table(df: pd.DataFrame, spec: TableSpec) -> list[str]:
    """Generic checks: columns, types, ranges, allowed values, unique key, banned inputs."""
    errs: list[str] = []
    missing = [c for c in spec.column_names() if c not in df.columns]
    if missing:
        return [f"{spec.name}: missing column(s) {missing}"]
    extra = [c for c in df.columns if c not in spec.column_names()]
    if extra and not spec.extra_columns_allowed:
        errs.append(f"{spec.name}: unexpected column(s) {extra}")
    if spec.model_input:
        bad = banned_columns(df.columns)
        if bad:
            errs.append(f"{spec.name}: banned model-input column(s) {bad} (CR-3 §6.3)")
    for col in spec.columns:
        errs.extend(_check_column(df, col, spec.name))
    if df.duplicated(subset=list(spec.key)).any():
        errs.append(f"{spec.name}: duplicate key {list(spec.key)}")
    if "data_provenance" in df.columns and df["data_provenance"].nunique(dropna=True) > 1:
        errs.append(
            f"{spec.name}: mixed data_provenance {sorted(df['data_provenance'].dropna().unique())}"
        )
    return errs


def validate_context(df: pd.DataFrame) -> list[str]:
    return validate_table(df, CONTEXT)


def validate_groups(df: pd.DataFrame) -> list[str]:
    errs = validate_table(df, GROUPS)
    if errs:
        return errs
    # a group must sit inside one site, otherwise leave-one-site-out would split it
    multi = df.groupby("group_id")["site_id"].nunique()
    if (multi > 1).any():
        errs.append(
            f"groups: group(s) spanning several sites {multi[multi > 1].index.tolist()[:5]}"
        )
    return errs


def validate_labels(df: pd.DataFrame) -> list[str]:
    errs = validate_table(df, LABELS)
    if errs:
        return errs
    unc = df["label_status"].eq("uncertain")
    if df.loc[unc, "decayed"].notna().any():
        errs.append("labels: decayed must be null where label_status is 'uncertain'")
    if df.loc[~unc, "decayed"].isna().any():
        errs.append("labels: decayed must be 0/1 where label_status is 'labelled'")
    if df["threshold_pct"].nunique() > 1:
        errs.append("labels: one threshold_pct per file")
    return errs


def validate_folds(
    df: pd.DataFrame,
    *,
    groups: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> list[str]:
    """Structure of nested grouped folds; with groups/labels, cross-file consistency too."""
    errs = validate_table(df, FOLDS)
    if errs:
        return errs
    for r, rep in df.groupby("repeat"):
        trees = set(rep["tree_id"])
        test_owner = rep.loc[rep["split"] == "test"].groupby("tree_id")["outer_fold"].nunique()
        tested = rep.loc[rep["split"] == "test", "tree_id"]
        if tested.duplicated().any() or set(tested) != trees or (test_owner != 1).any():
            errs.append(
                f"folds: repeat {r}: every tree must be a test tree in exactly one outer fold"
            )
        for k, fold in rep.groupby("outer_fold"):
            if set(fold["tree_id"]) != trees:
                errs.append(f"folds: repeat {r} fold {k}: must list every tree (train or test)")
            tr, te = fold[fold["split"] == "train"], fold[fold["split"] == "test"]
            if te.empty or tr.empty:
                errs.append(f"folds: repeat {r} fold {k}: needs both train and test trees")
            if (te["inner_fold"] != -1).any():
                errs.append(f"folds: repeat {r} fold {k}: test rows must have inner_fold = -1")
            if (tr["inner_fold"] < 0).any():
                errs.append(f"folds: repeat {r} fold {k}: train rows need inner_fold >= 0")
            if set(tr["group_id"]) & set(te["group_id"]):
                errs.append(f"folds: repeat {r} fold {k}: a group is split between train and test")
            inner = tr.groupby("group_id")["inner_fold"].nunique()
            if (inner > 1).any():
                errs.append(f"folds: repeat {r} fold {k}: a group is split across inner folds")
            if tr["inner_fold"].nunique() < 2:
                errs.append(f"folds: repeat {r} fold {k}: needs at least 2 inner folds")
        if rep["seed"].nunique() != 1:
            errs.append(f"folds: repeat {r}: one seed per repeat")
    if df.groupby("tree_id")["group_id"].nunique().gt(1).any():
        errs.append("folds: a tree has more than one group_id")
    if groups is not None:
        g = groups.set_index("tree_id")["group_id"]
        missing = sorted(set(df["tree_id"]) - set(g.index))
        if missing:
            errs.append(f"folds: tree(s) not in groups.csv {missing[:5]}")
        else:
            mismatch = df["group_id"].to_numpy() != g.loc[df["tree_id"]].to_numpy()
            if mismatch.any():
                errs.append("folds: group_id differs from groups.csv")
    if labels is not None:
        lab = labels.set_index("tree_id")["label_status"]
        not_lab = sorted(t for t in set(df["tree_id"]) if lab.get(t) != "labelled")
        if not_lab:
            errs.append(f"folds: tree(s) without a 'labelled' label {not_lab[:5]}")
    return errs


def validate_masks_index(df: pd.DataFrame, root: Path | None = None) -> list[str]:
    errs = validate_table(df, MASKS)
    if errs:
        return errs
    bad = df.loc[~df["source"].map(lambda s: bool(_MASK_SOURCE.match(str(s)))), "source"]
    if not bad.empty:
        errs.append(f"masks: source must be auto:<name> or manual:<name>, got {bad.tolist()[:3]}")
    for p in df["mask_path"]:
        pp = Path(str(p))
        if pp.is_absolute() or ".." in pp.parts or "\\" in str(p) or not str(p).endswith(".png"):
            errs.append(
                f"masks: mask_path must be a relative POSIX .png path inside the bundle: {p}"
            )
            break
    if root is not None and not errs:
        from treescreen.interfaces.masks import read_mask

        for row in df.itertuples(index=False):
            path = Path(root) / row.mask_path
            if not path.exists():
                errs.append(f"masks: file missing {row.mask_path}")
                continue
            m = read_mask(path)
            if m.shape != (row.height, row.width):
                errs.append(
                    f"masks: {row.mask_path} is {m.shape}, index says {(row.height, row.width)}"
                )
    return errs


REQUIRED_FEATURE_MANIFEST_KEYS = (
    "interfaces_version",
    "cue_set",
    "cue_order",
    "data_provenance",
    "segmentation_backend",
)
REQUIRED_EMBEDDING_MANIFEST_KEYS = (
    "interfaces_version",
    "model_name",
    "weights",
    "dim",
    "crop_rule",
    "data_provenance",
)


def validate_feature_views(df: pd.DataFrame, manifest: dict[str, Any]) -> list[str]:
    errs = [
        f"feature manifest: missing key {k!r}"
        for k in REQUIRED_FEATURE_MANIFEST_KEYS
        if k not in manifest
    ]
    if errs:
        return errs
    cue_set = manifest["cue_set"]
    if cue_set not in CUE_SETS:
        return [f"feature manifest: unknown cue_set {cue_set!r}"]
    if list(manifest["cue_order"]) != list(CUE_SETS[cue_set]):
        errs.append(f"feature manifest: cue_order must be {list(CUE_SETS[cue_set])}")
    errs += validate_table(df, feature_view_spec(cue_set))
    if errs:
        return errs
    cues = CUE_SETS[cue_set]
    off = ~df["mask"].astype(bool)
    for c in cues:
        if df.loc[off, f"cue_{c}"].notna().any() or (df.loc[off, f"q_{c}"] != 0).any():
            errs.append(f"feature_views: mask False requires cue_{c} NaN and q_{c} = 0")
        if (df[f"cue_{c}"].isna() & (df[f"q_{c}"] != 0)).any():
            errs.append(f"feature_views: q_{c} must be 0 where cue_{c} is NaN")
    slots = df.groupby("tree_id")["view_slot"].apply(lambda s: sorted(int(v) for v in s))
    bad = [t for t, s in slots.items() if s != list(range(V_MAX))]
    if bad:
        errs.append(f"feature_views: trees without exactly slots 0..{V_MAX - 1}: {bad[:5]}")
    if manifest.get("data_provenance") not in set(df["data_provenance"]):
        errs.append("feature manifest: data_provenance does not match the table")
    return errs


def validate_feature_trees(df: pd.DataFrame) -> list[str]:
    errs = validate_table(df, FEATURE_TREES)
    if errs:
        return errs
    lv = df["lean_valid"].astype(bool)
    if df.loc[~lv, ["lean_tx", "lean_ty"]].notna().any().any():
        errs.append("feature_trees: lean_tx/lean_ty must be null when lean_valid is False")
    if df.loc[lv, ["lean_tx", "lean_ty"]].isna().any().any():
        errs.append("feature_trees: lean_tx/lean_ty must be finite when lean_valid is True")
    return errs


def validate_embeddings(df: pd.DataFrame, manifest: dict[str, Any]) -> list[str]:
    errs = [
        f"embedding manifest: missing key {k!r}"
        for k in REQUIRED_EMBEDDING_MANIFEST_KEYS
        if k not in manifest
    ]
    if errs:
        return errs
    dim = int(manifest["dim"])
    emb_cols = [c for c in df.columns if _EMB_COL.match(str(c))]
    if len(emb_cols) != dim:
        errs.append(f"embeddings: {len(emb_cols)} emb_ columns but manifest dim = {dim}")
        return errs
    errs += validate_table(df, embedding_spec(dim))
    return errs


def validate_predictions(df: pd.DataFrame, folds: pd.DataFrame | None = None) -> list[str]:
    errs = validate_table(df, PREDICTIONS)
    if errs or folds is None:
        return errs
    test = folds.loc[folds["split"] == "test", ["repeat", "outer_fold", "tree_id"]]
    for (run, model), pred in df.groupby(["run_id", "model_id"]):
        for r, prep in pred.groupby("repeat"):
            expect = test[test["repeat"] == r]
            if expect.empty:
                errs.append(f"predictions: {run}/{model}: repeat {r} not in folds")
                continue
            got = set(
                map(tuple, prep[["outer_fold", "tree_id"]].astype({"outer_fold": int}).to_numpy())
            )
            want = set(map(tuple, expect[["outer_fold", "tree_id"]].to_numpy()))
            if got != want:
                errs.append(
                    f"predictions: {run}/{model} repeat {r}: trees/folds differ from folds.csv "
                    f"(missing {len(want - got)}, extra {len(got - want)})"
                )
    return errs


# --------------------------------------------------------------------------- reading


def read_csv(path: Path | str, spec: TableSpec) -> pd.DataFrame:
    """Read a CSV with id columns as strings and booleans/ints parsed per spec."""
    dtypes = {c.name: "string" for c in spec.columns if c.dtype == "str"}
    df = pd.read_csv(path, dtype=dtypes, keep_default_na=True)
    for c in spec.columns:
        if c.name not in df.columns:
            continue
        if c.dtype == "str":
            df[c.name] = df[c.name].astype(object).where(df[c.name].notna(), None)
        elif c.dtype == "int":
            df[c.name] = pd.to_numeric(df[c.name], errors="coerce").astype("Int64")
        elif c.dtype == "bool":
            df[c.name] = df[c.name].map(
                lambda v: {"true": True, "false": False}.get(str(v).strip().lower(), v)
            )
    return df


def read_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """Write CSV with LF line endings (byte-identical on every OS)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, lineterminator="\n", float_format="%.6g")
    return p


def write_json(obj: dict[str, Any], path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def finite_or_none(x: Any) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None
