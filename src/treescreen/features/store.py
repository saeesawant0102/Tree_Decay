"""Feature-table schema, writer, loader and validators — Contract C2 (P2-T08).

Files (under ``<data_root>/processed/`` by default):

* ``features_views.parquet``  — one row per tree x view slot (all V_MAX slots, primary session)
* ``features_trees.parquet``  — one row per tree
* ``feature_manifest.json``   — schema version, units, backend, calibration status, provenance

Missing-value rules: ``mask == False`` => every ``cue_*`` is NaN and every ``q_*`` is 0.
Any cue that is NaN has q = 0. A detector/model uses rows with ``mask == True`` **and** all
cues it needs finite (MASTER §30.2).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from treescreen.common.constants import CUE_ORDER, V_MAX

FEATURES_VIEWS_FILE = "features_views.parquet"
FEATURES_TREES_FILE = "features_trees.parquet"
FEATURE_MANIFEST_FILE = "feature_manifest.json"

CUE_COLUMNS: tuple[str, ...] = tuple(f"cue_{c}" for c in CUE_ORDER)  # a, s, lambda, tau
Q_COLUMNS: tuple[str, ...] = tuple(f"q_{c}" for c in CUE_ORDER)
BBOX_COLUMNS: tuple[str, ...] = ("trunk_bbox_x0", "trunk_bbox_y0", "trunk_bbox_x1", "trunk_bbox_y1")

# Column -> pandas dtype. Columns marked "extra" in docs/feature_spec.md are additions to
# MASTER §30.2 (session_id, mask_reason, s_method); all contract columns are present.
VIEW_COLUMNS: dict[str, str] = {
    "tree_id": "string",
    "view_id": "string",
    "session_id": "string",
    "view_slot": "int8",
    "azimuth_deg": "float32",
    "mask": "bool",
    "mask_reason": "string",
    **{c: "float32" for c in CUE_COLUMNS},
    **{c: "float32" for c in Q_COLUMNS},
    "tau_is_calibrated": "bool",
    "thermal_valid": "bool",
    "kappa_deg": "float32",
    "lean_fit_residual_deg": "float32",
    **{c: "float32" for c in BBOX_COLUMNS},
    "s_method": "string",
    "data_provenance": "string",
}

TREE_COLUMNS: dict[str, str] = {
    "tree_id": "string",
    "lean_tx": "float32",
    "lean_ty": "float32",
    "lean_lambda_deg": "float32",
    "lean_fit_rmse": "float32",
    "lean_n_views": "int8",
    "lean_valid": "bool",
    "lean_reason": "string",
    "n_usable_views": "int8",
    "species_group": "string",
    "dbh_cm": "float32",
    "height_m": "float32",
    "crown_size_m": "float32",
    "pit_length_m": "float32",
    "pit_width_m": "float32",
    "excavation_history": "string",
    "pruning_history": "string",
    "wind_exposure": "string",
    "site_type": "string",
    "street_block_id": "string",
    "ward_id": "string",
    "severe_visible_defect_flag": "boolean",
    "data_provenance": "string",
}

UNITS: dict[str, str] = {
    "azimuth_deg": "degrees [0,360), north=0, clockwise",
    "cue_a": "ratio [0,1] (visible cue pixels / trunk pixels)",
    "cue_s": "ratio [0,1] (sealed / annulus ground area; see s_method)",
    "cue_lambda": "degrees, signed (lean component seen in view, from Eq. A fit)",
    "cue_tau": "K if tau_is_calibrated else relative raw thermal units",
    "q_*": "[0,1], 1 = highest quality, 0 where cue invalid",
    "kappa_deg": "degrees, signed image trunk angle, + = top toward image right",
    "lean_fit_residual_deg": "degrees (kappa_v - fitted view lean)",
    "trunk_bbox_*": "pixels in the loaded EXIF-corrected RGB frame, half-open [x0,x1)x[y0,y1)",
    "lean_tx, lean_ty": "dimensionless tangent components (Eq. A frame)",
    "lean_lambda_deg": "degrees, arctan(||t||)",
    "lean_fit_rmse": "degrees",
}

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "feature_schema_version",
    "dataset_schema_version",
    "data_provenance",
    "segmentation_backend",
    "tau_calibration_status",
    "units",
    "cue_order",
    "v_max",
    "n_trees",
    "n_view_rows",
)


@dataclass
class ViewArrays:
    """Dense per-tree view arrays (ascending view_slot) for Phases 3-4."""

    tree_ids: list[str]
    X: np.ndarray  # float32 (N, V, 4) in CUE_ORDER
    mask: np.ndarray  # bool (N, V)
    Q: np.ndarray  # float32 (N, V, 4)
    azimuth: np.ndarray  # float32 (N, V)
    t: np.ndarray  # float32 (N, 2) = (lean_tx, lean_ty); NaN if lean invalid


@dataclass
class FeatureTables:
    views: pd.DataFrame
    trees: pd.DataFrame
    manifest: dict[str, Any]

    @property
    def v_max(self) -> int:
        return int(self.manifest.get("v_max", V_MAX))

    def view_matrix(
        self, tree_ids: list[str] | None = None, v_max: int | None = None
    ) -> ViewArrays:
        """Dense arrays for ``tree_ids`` (default: all trees, sorted). Absent slots: NaN/False."""
        vmax = int(v_max or self.v_max)
        ids = (
            sorted(self.trees["tree_id"].astype(str))
            if tree_ids is None
            else [str(t) for t in tree_ids]
        )
        known = set(self.trees["tree_id"].astype(str))
        missing = [t for t in ids if t not in known]
        if missing:
            raise KeyError(f"tree_id(s) not in feature tables: {missing[:5]}")
        n = len(ids)
        X = np.full((n, vmax, len(CUE_ORDER)), np.nan, dtype=np.float32)
        Q = np.zeros((n, vmax, len(CUE_ORDER)), dtype=np.float32)
        mask = np.zeros((n, vmax), dtype=bool)
        az = np.full((n, vmax), np.nan, dtype=np.float32)
        pos = {t: i for i, t in enumerate(ids)}
        v = self.views[self.views["tree_id"].astype(str).isin(pos)]
        for row in v.itertuples(index=False):
            i = pos[str(row.tree_id)]
            s = int(row.view_slot)
            if s >= vmax:
                continue
            X[i, s] = [getattr(row, c) for c in CUE_COLUMNS]
            Q[i, s] = [getattr(row, c) for c in Q_COLUMNS]
            mask[i, s] = bool(row.mask)
            az[i, s] = row.azimuth_deg
        tr = self.trees.set_index(self.trees["tree_id"].astype(str))
        t = tr.loc[ids, ["lean_tx", "lean_ty"]].to_numpy(dtype=np.float32)
        return ViewArrays(tree_ids=ids, X=X, mask=mask, Q=Q, azimuth=az, t=t)


def coerce_view_table(df: pd.DataFrame) -> pd.DataFrame:
    return _coerce(df, VIEW_COLUMNS, "features_views")


def coerce_tree_table(df: pd.DataFrame) -> pd.DataFrame:
    return _coerce(df, TREE_COLUMNS, "features_trees")


def _coerce(df: pd.DataFrame, spec: dict[str, str], name: str) -> pd.DataFrame:
    missing = [c for c in spec if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing column(s) {missing}")
    out = pd.DataFrame(index=df.index)
    for col, dtype in spec.items():
        s = df[col]
        if dtype in ("float32", "int8"):
            s = pd.to_numeric(s, errors="raise")
        if dtype == "bool":
            if s.isna().any():
                raise ValueError(f"{name}.{col}: null values are not allowed in a bool column")
            s = s.astype(bool)
        out[col] = s.astype(dtype)
    return out.reset_index(drop=True)


def write_feature_tables(
    out_dir: Path | str, views: pd.DataFrame, trees: pd.DataFrame, manifest: dict[str, Any]
) -> dict[str, Path]:
    """Validate then write the three Contract C2 files. Raises ValueError if invalid."""
    out = Path(out_dir)
    v = coerce_view_table(views)
    t = coerce_tree_table(trees)
    errors = validate_feature_tables(FeatureTables(v, t, manifest))
    if errors:
        raise ValueError("Feature tables failed validation:\n  " + "\n  ".join(errors[:20]))
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "views": out / FEATURES_VIEWS_FILE,
        "trees": out / FEATURES_TREES_FILE,
        "manifest": out / FEATURE_MANIFEST_FILE,
    }
    v.to_parquet(paths["views"], index=False)
    t.to_parquet(paths["trees"], index=False)
    with paths["manifest"].open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    return paths


def load_feature_tables(path: Path | str) -> FeatureTables:
    """Load Contract C2 tables from a directory (e.g. ``<data_root>/processed``)."""
    d = Path(path)
    for name in (FEATURES_VIEWS_FILE, FEATURES_TREES_FILE, FEATURE_MANIFEST_FILE):
        if not (d / name).exists():
            raise FileNotFoundError(f"Missing feature file: {d / name}")
    views = coerce_view_table(pd.read_parquet(d / FEATURES_VIEWS_FILE))
    trees = coerce_tree_table(pd.read_parquet(d / FEATURES_TREES_FILE))
    manifest = json.loads((d / FEATURE_MANIFEST_FILE).read_text(encoding="utf-8"))
    views = views.sort_values(["tree_id", "view_slot"], kind="mergesort").reset_index(drop=True)
    trees = trees.sort_values("tree_id", kind="mergesort").reset_index(drop=True)
    return FeatureTables(views=views, trees=trees, manifest=manifest)


def _finite(x: Any) -> bool:
    try:
        return x is not None and not pd.isna(x) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def validate_feature_tables(ft: FeatureTables) -> list[str]:  # noqa: C901 - flat rule list
    """Return a list of contract violations (empty list = valid)."""
    errors: list[str] = []
    v, t, man = ft.views, ft.trees, ft.manifest

    for k in REQUIRED_MANIFEST_KEYS:
        if k not in man:
            errors.append(f"manifest: missing key {k!r}")
    missing_v = [c for c in VIEW_COLUMNS if c not in v.columns]
    missing_t = [c for c in TREE_COLUMNS if c not in t.columns]
    if missing_v:
        errors.append(f"features_views: missing columns {missing_v}")
    if missing_t:
        errors.append(f"features_trees: missing columns {missing_t}")
    if errors:
        return errors

    vmax = int(man.get("v_max", V_MAX))
    if t["tree_id"].duplicated().any():
        errors.append("features_trees: duplicate tree_id")
    if v.duplicated(subset=["tree_id", "view_slot"]).any():
        errors.append("features_views: duplicate (tree_id, view_slot)")
    if v["view_id"].isna().any() or v["tree_id"].isna().any():
        errors.append("features_views: null tree_id/view_id")

    tree_ids = set(t["tree_id"].astype(str))
    view_tree_ids = set(v["tree_id"].astype(str))
    if view_tree_ids != tree_ids:
        errors.append(
            "features_views and features_trees tree sets differ: "
            f"only-in-views={sorted(view_tree_ids - tree_ids)[:5]}, "
            f"only-in-trees={sorted(tree_ids - view_tree_ids)[:5]}"
        )
    slots = v.groupby(v["tree_id"].astype(str))["view_slot"].apply(
        lambda s: sorted(int(x) for x in s)
    )
    bad_slots = [tid for tid, s in slots.items() if s != list(range(vmax))]
    if bad_slots:
        errors.append(f"features_views: trees without exactly slots 0..{vmax - 1}: {bad_slots[:5]}")

    if ((v["azimuth_deg"] < 0) | (v["azimuth_deg"] >= 360) | v["azimuth_deg"].isna()).any():
        errors.append("features_views: azimuth_deg outside [0, 360) or null")

    for qc in Q_COLUMNS:
        q = v[qc]
        if q.isna().any() or ((q < 0) | (q > 1)).any():
            errors.append(f"features_views: {qc} must be finite and in [0, 1]")
    for cc, qc in zip(CUE_COLUMNS, Q_COLUMNS, strict=True):
        nan_cue = v[cc].isna()
        if (nan_cue & (v[qc] != 0)).any():
            errors.append(f"features_views: {qc} must be 0 where {cc} is NaN")
        finite = v[cc].dropna()
        if not np.isfinite(finite.to_numpy(dtype=np.float64)).all():
            errors.append(f"features_views: {cc} contains inf")
    for cc in ("cue_a", "cue_s"):
        vals = v[cc].dropna()
        if ((vals < 0) | (vals > 1)).any():
            errors.append(f"features_views: {cc} outside [0, 1]")
    lam = v["cue_lambda"].dropna()
    if ((lam <= -90) | (lam >= 90)).any():
        errors.append("features_views: cue_lambda outside (-90, 90) degrees")

    masked_out = ~v["mask"].astype(bool)
    for cc in CUE_COLUMNS:
        if v.loc[masked_out, cc].notna().any():
            errors.append(f"features_views: {cc} must be NaN where mask is False")
    for bc in BBOX_COLUMNS:
        if v.loc[masked_out, bc].notna().any():
            errors.append(f"features_views: {bc} must be NaN where mask is False")
    bb = v.loc[v["trunk_bbox_x0"].notna(), list(BBOX_COLUMNS)]
    if not bb.empty and (
        (bb["trunk_bbox_x0"] >= bb["trunk_bbox_x1"]).any()
        or (bb["trunk_bbox_y0"] >= bb["trunk_bbox_y1"]).any()
        or (bb < 0).any().any()
    ):
        errors.append("features_views: invalid trunk bounding boxes")

    if (v["tau_is_calibrated"].astype(bool) & ~v["thermal_valid"].astype(bool)).any():
        errors.append("features_views: tau_is_calibrated=True requires thermal_valid=True")
    if v.loc[~v["thermal_valid"].astype(bool), "cue_tau"].notna().any():
        errors.append("features_views: cue_tau must be NaN where thermal_valid is False")

    lv = t["lean_valid"].astype(bool)
    if t.loc[~lv, ["lean_tx", "lean_ty", "lean_lambda_deg"]].notna().any().any():
        errors.append(
            "features_trees: lean_tx/lean_ty/lean_lambda_deg must be NaN when lean_valid is False"
        )
    if lv.any():
        sub = t.loc[lv]
        if sub[["lean_tx", "lean_ty", "lean_lambda_deg", "lean_fit_rmse"]].isna().any().any():
            errors.append("features_trees: lean values must be finite when lean_valid is True")
        if (sub["lean_n_views"] < 2).any():
            errors.append("features_trees: lean_valid requires lean_n_views >= 2")

    valid_lean_ids = set(t.loc[lv, "tree_id"].astype(str))
    lam_rows = v.loc[v["cue_lambda"].notna(), "tree_id"].astype(str)
    if not set(lam_rows).issubset(valid_lean_ids):
        errors.append("features_views: cue_lambda finite for a tree whose lean_valid is False")

    usable = v.groupby(v["tree_id"].astype(str))["mask"].sum()
    tr_usable = t.set_index(t["tree_id"].astype(str))["n_usable_views"]
    common = usable.index.intersection(tr_usable.index)
    if (usable.loc[common].astype(int) != tr_usable.loc[common].astype(int)).any():
        errors.append("features_trees: n_usable_views != number of mask=True view rows")

    provs = set(v["data_provenance"].dropna().astype(str)) | set(
        t["data_provenance"].dropna().astype(str)
    )
    if len(provs) > 1:
        errors.append(f"mixed data_provenance in feature tables: {sorted(provs)}")
    if provs - {"real", "synthetic"}:
        errors.append(f"invalid data_provenance values: {sorted(provs)}")
    if provs and man.get("data_provenance") not in provs:
        errors.append(
            f"manifest data_provenance {man.get('data_provenance')!r} != "
            f"table provenance {sorted(provs)}"
        )
    if man.get("cue_order") is not None and list(man["cue_order"]) != list(CUE_ORDER):
        errors.append(f"manifest cue_order {man.get('cue_order')} != {list(CUE_ORDER)}")
    return errors
