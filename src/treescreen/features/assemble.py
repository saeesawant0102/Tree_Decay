"""Feature assembler: TreeDataset (Contract C1) -> feature tables (Contract C2) (P2-T08).

Pipeline per tree (primary session, all V_MAX slots):

1. view rows -> mask rules (view_available, readable RGB)
2. segmentation backend -> trunk / cue / sealed-surface masks
3. descriptors: a_v, kappa_v, trunk geometry + bbox; annulus + s_v (ground-plane corrected)
4. thermal tau_v from AM/PM frames (relative units unless calibrated)
5. Eq. A lean fit over usable views -> (t_x, t_y), lambda, rmse; cue lambda_v per view
6. quality q_vj; validators; tables written by ``store.write_feature_tables``

Downstream phases must not repeat segmentation; they consume the tables only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from treescreen.common.constants import AZIMUTH_SLOTS_DEG, CUE_ORDER, V_MAX
from treescreen.common.manifest import compute_data_root_fingerprint, get_git_state, hash_config
from treescreen.data.loaders import ThermalFrame, TreeDataset
from treescreen.data.schema import format_view_id
from treescreen.features.config import FeatureConfig
from treescreen.features.descriptors import TrunkGeometry, compute_a, trunk_geometry
from treescreen.features.ground_plane import Annulus, build_annulus, compute_s
from treescreen.features.lean import fit_lean, view_lean_deg
from treescreen.features.quality import image_quality_multiplier, q_a, q_lambda, q_s, q_tau
from treescreen.features.segmentation import SegmentationMasks, Segmenter, build_segmenter
from treescreen.features.store import BBOX_COLUMNS, CUE_COLUMNS, Q_COLUMNS, UNITS
from treescreen.features.thermal import TauResult, compute_tau

TREE_PASSTHROUGH: tuple[str, ...] = (
    "species_group",
    "dbh_cm",
    "height_m",
    "crown_size_m",
    "pit_length_m",
    "pit_width_m",
    "excavation_history",
    "pruning_history",
    "wind_exposure",
    "site_type",
    "street_block_id",
    "ward_id",
    "severe_visible_defect_flag",
)
OPEN_DECISIONS: tuple[str, ...] = (
    "DR-32",
    "DR-33",
    "DR-41",
    "DR-42",
    "DR-43",
    "DR-44",
    "DR-45",
    "DR-46",
    "DR-65",
    "DR-71",
)
NAN = float("nan")


@dataclass
class ViewExtraction:
    """Intermediate per-view result (before the tree-level lean fit)."""

    row: dict[str, Any]
    masks: SegmentationMasks | None = None
    geom: TrunkGeometry | None = None
    annulus: Annulus | None = None
    tau: TauResult | None = None
    kappa_usable: bool = False
    img_mult: float = 1.0
    notes: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    views: pd.DataFrame
    trees: pd.DataFrame
    manifest: dict[str, Any]
    view_masks: dict[str, SegmentationMasks] = field(default_factory=dict)
    view_annuli: dict[str, np.ndarray] = field(default_factory=dict)


def _blank_row(
    tree_id: str, session_id: str | None, slot: int, azimuth: float, provenance: str, reason: str
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "tree_id": tree_id,
        "view_id": format_view_id(tree_id, session_id or "nosession", slot),
        "session_id": session_id,
        "view_slot": slot,
        "azimuth_deg": float(azimuth),
        "mask": False,
        "mask_reason": reason,
        "tau_is_calibrated": False,
        "thermal_valid": False,
        "kappa_deg": NAN,
        "lean_fit_residual_deg": NAN,
        "s_method": pd.NA,
        "data_provenance": provenance,
    }
    for c in (*CUE_COLUMNS, *BBOX_COLUMNS):
        row[c] = NAN
    for c in Q_COLUMNS:
        row[c] = 0.0
    return row


def _float_or_none(x: Any) -> float | None:
    try:
        if x is None or pd.isna(x):
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _load_thermal(
    ds: TreeDataset, view_id: str, session: str, row: pd.Series
) -> ThermalFrame | None:
    path = row.get(f"thermal_{session}_path")
    if path is None or pd.isna(path) or not str(path).strip():
        return None
    try:
        return ds.load_thermal(view_id, session)  # type: ignore[arg-type]
    except (FileNotFoundError, ValueError):
        return None


def extract_view(
    ds: TreeDataset,
    view_row: pd.Series,
    tree_row: pd.Series,
    segmenter: Segmenter,
    cfg: FeatureConfig,
    provenance: str,
) -> ViewExtraction:
    """Per-view masks, descriptors, annulus, tau and preliminary q (no lean yet)."""
    tid = str(view_row["tree_id"])
    sid = str(view_row["session_id"])
    slot = int(view_row["view_slot"])
    vid = str(view_row["view_id"])
    row = _blank_row(tid, sid, slot, float(view_row["azimuth_deg"]), provenance, "ok")
    row["view_id"] = vid

    if not bool(view_row["view_available"]):
        reason = view_row.get("unusable_reason")
        row["mask_reason"] = (
            f"view_unavailable:{reason}" if pd.notna(reason) else "view_unavailable"
        )
        return ViewExtraction(row=row)
    try:
        rgb = ds.load_rgb(vid)
    except (FileNotFoundError, ValueError) as exc:
        row["mask_reason"] = f"rgb_unreadable:{type(exc).__name__}"
        return ViewExtraction(row=row)

    masks = segmenter.segment(rgb, tree_id=tid, view_id=vid)
    geom = trunk_geometry(masks.trunk, cfg.ground_plane.base_width_rows_fraction)
    if geom is None or geom.area_px < cfg.segmentation.min_trunk_area_px:
        note = masks.notes[0] if masks.notes else "trunk_below_min_area"
        row["mask_reason"] = f"segmentation_failed:{note}"
        return ViewExtraction(row=row, masks=masks)

    img_mult = image_quality_multiplier(view_row.get("image_quality_flag"), cfg.quality)
    dbh_cm = _float_or_none(tree_row.get("dbh_cm")) if tree_row is not None else None
    annulus = build_annulus(
        masks.trunk,
        geom,
        dbh_m=None if dbh_cm is None else dbh_cm / 100.0,
        distance_m=_float_or_none(view_row.get("capture_distance_m")),
        cfg=cfg.ground_plane,
    )
    a_val = compute_a(masks.trunk, masks.cue)
    s_val = compute_s(masks.sealed_surface, annulus)

    tau = compute_tau(
        masks.trunk,
        _load_thermal(ds, vid, "am", view_row),
        _load_thermal(ds, vid, "pm", view_row),
        cfg.thermal,
    )

    row["mask"] = True
    row["cue_a"] = a_val
    row["cue_s"] = s_val
    row["cue_tau"] = tau.tau if tau.thermal_valid else NAN
    row["tau_is_calibrated"] = bool(tau.tau_is_calibrated and tau.thermal_valid)
    row["thermal_valid"] = bool(tau.thermal_valid)
    row["kappa_deg"] = geom.kappa_deg
    row["s_method"] = annulus.method
    for c, val in zip(BBOX_COLUMNS, geom.bbox, strict=True):
        row[c] = val
    row["q_a"] = q_a(geom, cfg.quality) * img_mult if math.isfinite(a_val) else 0.0
    row["q_s"] = q_s(annulus, cfg.quality) * img_mult if math.isfinite(s_val) else 0.0
    row["q_tau"] = q_tau(tau, cfg.quality, cfg.thermal) * img_mult
    if not math.isfinite(s_val):
        row["cue_s"] = NAN
    kappa_ok = (
        math.isfinite(geom.kappa_deg)
        and geom.elongation >= cfg.lean.min_trunk_elongation
        and geom.side_border_fraction < 0.5
    )
    return ViewExtraction(
        row=row,
        masks=masks,
        geom=geom,
        annulus=annulus,
        tau=tau,
        kappa_usable=kappa_ok,
        img_mult=img_mult,
    )


def _tree_rows(
    ds: TreeDataset,
    tree_id: str,
    session_id: str | None,
    session_views: pd.DataFrame,
    tree_row: pd.Series | None,
    segmenter: Segmenter,
    cfg: FeatureConfig,
    provenance: str,
    v_max: int,
    azimuth_slots: tuple[int, ...],
) -> tuple[list[ViewExtraction], dict[str, Any]]:
    by_slot = {int(r["view_slot"]): r for _, r in session_views.iterrows()}
    extractions: list[ViewExtraction] = []
    for slot in range(v_max):
        if slot in by_slot:
            ex = extract_view(ds, by_slot[slot], tree_row, segmenter, cfg, provenance)
        else:
            az = azimuth_slots[slot] if slot < len(azimuth_slots) else 360.0 * slot / v_max
            reason = "no_primary_session" if session_id is None else "slot_missing_in_views_csv"
            ex = ViewExtraction(row=_blank_row(tree_id, session_id, slot, az, provenance, reason))
        extractions.append(ex)

    kappa = np.array([e.row["kappa_deg"] for e in extractions], dtype=np.float64)
    az_arr = np.array([e.row["azimuth_deg"] for e in extractions], dtype=np.float64)
    usable = np.array([bool(e.row["mask"]) and e.kappa_usable for e in extractions])
    fit = fit_lean(
        kappa,
        az_arr,
        usable,
        min_views=cfg.lean.min_views,
        max_condition_number=cfg.lean.max_condition_number,
    )
    qlam = q_lambda(fit, cfg.quality)
    seen = view_lean_deg(fit.t_x, fit.t_y, az_arr) if fit.valid else np.full(v_max, np.nan)
    for i, e in enumerate(extractions):
        if not e.row["mask"]:
            continue
        e.row["lean_fit_residual_deg"] = float(fit.residuals_deg[i]) if fit.valid else NAN
        if fit.valid and math.isfinite(seen[i]):
            e.row["cue_lambda"] = float(seen[i])
            e.row["q_lambda"] = qlam * e.img_mult
        else:
            e.row["cue_lambda"] = NAN
            e.row["q_lambda"] = 0.0

    tree: dict[str, Any] = {
        "tree_id": tree_id,
        "lean_tx": fit.t_x if fit.valid else NAN,
        "lean_ty": fit.t_y if fit.valid else NAN,
        "lean_lambda_deg": fit.lambda_deg if fit.valid else NAN,
        "lean_fit_rmse": fit.rmse_deg if fit.valid else NAN,
        "lean_n_views": int(fit.n_views),
        "lean_valid": bool(fit.valid),
        "lean_reason": fit.reason,
        "n_usable_views": int(sum(bool(e.row["mask"]) for e in extractions)),
        "data_provenance": provenance,
    }
    for col in TREE_PASSTHROUGH:
        tree[col] = tree_row.get(col) if tree_row is not None else pd.NA
    return extractions, tree


def _dataset_provenance(ds: TreeDataset) -> str:
    vals: set[str] = set()
    for df in (ds.trees, ds.views, ds.labels):
        if not df.empty and "data_provenance" in df.columns:
            vals |= set(df["data_provenance"].dropna().astype(str))
    if len(vals) != 1:
        raise ValueError(f"Dataset must have exactly one data_provenance, found {sorted(vals)}")
    return vals.pop()


def _tau_status(views: pd.DataFrame) -> str:
    valid = views[views["thermal_valid"].astype(bool)]
    if valid.empty:
        return "no_valid_tau"
    cal = valid["tau_is_calibrated"].astype(bool)
    if cal.all():
        return "calibrated_kelvin"
    if not cal.any():
        return "uncalibrated_relative_units"
    return "mixed_calibrated_and_relative"


def extract_features(
    ds: TreeDataset,
    cfg: FeatureConfig,
    *,
    v_max: int = V_MAX,
    azimuth_slots: tuple[int, ...] = AZIMUTH_SLOTS_DEG,
    all_sessions: bool = False,
    keep_masks: bool = False,
    segmenter: Segmenter | None = None,
) -> ExtractionResult:
    """Extract Contract C2 tables.

    ``all_sessions=False`` (default): one primary session per tree, all V_MAX slots —
    the model-facing table. ``all_sessions=True``: every (tree, session) pair, used for pilot
    repeatability only (rows then repeat per session; not a valid C2 table).
    """
    if ds.trees.empty:
        raise ValueError("Dataset has no trees (empty skeleton?) — nothing to extract.")
    provenance = _dataset_provenance(ds)
    seg = segmenter or build_segmenter(cfg, ds.data_root)
    trees_idx = ds.trees.drop_duplicates("tree_id").copy()
    trees_idx.index = trees_idx["tree_id"].astype(str)

    view_rows: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []
    masks_out: dict[str, SegmentationMasks] = {}
    annuli_out: dict[str, np.ndarray] = {}
    views = ds.views.copy()
    views["tree_id"] = views["tree_id"].astype(str)

    for tid in sorted(trees_idx.index):
        tree_row = trees_idx.loc[tid]
        tv = views[views["tree_id"] == tid]
        if all_sessions:
            pairs = [
                (str(s), tv[tv["session_id"].astype(str) == str(s)])
                for s in sorted(tv["session_id"].astype(str).unique())
            ]
        else:
            prim = tv[tv["is_primary_session"].astype(bool)] if cfg.primary_sessions_only else tv
            sessions = sorted(prim["session_id"].astype(str).unique())
            if len(sessions) > 1:
                raise ValueError(f"Tree {tid} has more than one primary session: {sessions}")
            pairs = [(sessions[0], prim)] if sessions else [(None, prim.iloc[0:0])]
        for sid, sv in pairs:
            exs, tree = _tree_rows(
                ds, tid, sid, sv, tree_row, seg, cfg, provenance, v_max, azimuth_slots
            )
            view_rows.extend(e.row for e in exs)
            if all_sessions:
                tree["session_id"] = sid
            tree_rows.append(tree)
            if keep_masks:
                masks_out.update({e.row["view_id"]: e.masks for e in exs if e.masks is not None})
                annuli_out.update(
                    {e.row["view_id"]: e.annulus.mask for e in exs if e.annulus is not None}
                )

    views_df = pd.DataFrame(view_rows)
    trees_df = pd.DataFrame(tree_rows)
    schema_versions = sorted(set(ds.trees["schema_version"].dropna().astype(str)))
    method_counts = views_df["s_method"].dropna().astype(str).value_counts().to_dict()
    manifest: dict[str, Any] = {
        "feature_schema_version": cfg.feature_schema_version,
        "dataset_schema_version": (
            schema_versions[0] if len(schema_versions) == 1 else schema_versions
        ),
        "data_provenance": provenance,
        "segmentation_backend": getattr(seg, "name", type(seg).__name__),
        "segmentation_model_card": "docs/segmentation_model_card.md",
        "segmentation_validated_on_real_images": False,
        "segmentation_identifies_biological_decay": False,
        "tau_calibration_status": _tau_status(views_df),
        "s_method_counts": {str(k): int(v) for k, v in method_counts.items()},
        "units": UNITS,
        "cue_order": list(CUE_ORDER),
        "v_max": int(v_max),
        "primary_sessions_only": bool(cfg.primary_sessions_only and not all_sessions),
        "n_trees": int(trees_df["tree_id"].nunique()),
        "n_view_rows": int(len(views_df)),
        "n_usable_views": int(views_df["mask"].astype(bool).sum()),
        "n_lean_valid": int(trees_df["lean_valid"].astype(bool).sum()),
        "config": cfg.to_dict(),
        "config_hash": hash_config(cfg.to_dict()),
        "data_root_fingerprint": compute_data_root_fingerprint(ds.data_root),
        "git_commit": get_git_state(Path(__file__).resolve().parents[3]).get("git_commit"),
        "created_utc": datetime.now(UTC).isoformat(),
        "open_decisions": list(OPEN_DECISIONS),
    }
    if provenance == "synthetic":
        manifest["notice"] = "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
    return ExtractionResult(
        views=views_df,
        trees=trees_df,
        manifest=manifest,
        view_masks=masks_out,
        view_annuli=annuli_out,
    )
