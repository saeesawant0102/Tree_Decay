"""Cue set ``park_rgb_v1`` = (a, beta, lambda, omega) for RGB-only park photos (task V3, CR-3 §4.3).

Scale (one per tree, from DBH only)
-----------------------------------
Each view gives a horizontal trunk-width profile ``w_v(row)`` (pixels per row of the filled
trunk mask, median over a small window) and a base row (lowest trunk pixel = ground contact).
For a convex trunk, the mean width seen from all directions equals circumference / pi = DBH
(Cauchy). So, with the photographer at about the same distance in every view, one metres-per-
pixel scale ``S`` per tree solves

    S = DBH / mean_v w_v(base_v - 1.3 / S)        (fixed-point iteration)

A per-view scale (DBH / w_v at 1.3 m) would force every view's breast-height width to equal
DBH and erase the cross-section shape that ``omega`` measures, so it is not used.
Heights then sit at ``row_v(h) = base_v - h / S``.

Cues per view
-------------
* ``a``     visible-defect pixels / trunk pixels in the 0-2 m band. NaN when the mask backend
            did not look for defects (``SegmentationMasks.cue_measured = False``, e.g. SAM).
* ``beta``  ``w_v(0.3 m) / w_v(1.3 m) - 1`` (basal flare; scale-free once the rows are known).
* ``lambda`` signed lean seen in the view, from the Eq. A fit (Phase 2 ``lean.py``).
* ``omega`` ``|w_v(1.0 m) - w_hat| / w_hat``, where ``w_hat`` is predicted for view v by an
            ellipse fitted to the OTHER views' widths: ``(w/2)^2 = c0 + c1 cos 2theta +
            c2 sin 2theta`` (linear form of ``A^2cos^2 + B^2sin^2``). Needs >= 3 other views whose
            ``2theta`` values span rank 3 (views 180 degrees apart give the same row).

All of it is a design proposal (CR-3 §4.3 plus the scale choice above); validity checks are
label-free (synthetic truth here; ring-to-ring repeatability in ``cue_repeatability.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from treescreen.common.constants import AZIMUTH_SLOTS_DEG, V_MAX
from treescreen.data.loaders import TreeDataset
from treescreen.data.schema import format_view_id
from treescreen.features.config import FeatureConfig, ParkConfig
from treescreen.features.descriptors import trunk_geometry
from treescreen.features.lean import fit_lean, view_lean_deg
from treescreen.features.quality import image_quality_multiplier
from treescreen.features.segmentation import SegmentationMasks, Segmenter
from treescreen.interfaces import formats as F

CUE_SET = "park_rgb_v1"
CUES = F.CUE_SETS[CUE_SET]  # ("a", "beta", "lambda", "omega")
NAN = float("nan")


@dataclass
class WidthProfile:
    rows: np.ndarray  # trunk rows, ascending
    widths: np.ndarray  # pixel count per row (filled mask)
    base_row: int
    window: int  # half-window (rows) for medians

    @classmethod
    def from_mask(cls, trunk: np.ndarray, window_frac: float = 0.02) -> WidthProfile | None:
        trunk = trunk.astype(bool)
        counts = trunk.sum(axis=1)
        rows = np.nonzero(counts)[0]
        if rows.size < 3:
            return None
        win = max(2, int(round(window_frac * (rows.max() - rows.min() + 1))))
        return cls(
            rows=rows, widths=counts[rows].astype(float), base_row=int(rows.max()), window=win
        )

    def width_at_row(self, row: float) -> float:
        """Median width in [row - window, row + window]; NaN if that row is not on the trunk."""
        r = int(round(row))
        if r < self.rows.min() or r > self.rows.max():
            return NAN
        sel = np.abs(self.rows - r) <= self.window
        return float(np.median(self.widths[sel])) if sel.any() else NAN

    def row_at_height(self, h_m: float, scale: float) -> float:
        return self.base_row - h_m / scale


def tree_scale(profiles: list[WidthProfile], dbh_m: float | None, cfg: ParkConfig) -> float:
    """Metres per pixel shared by a tree's views (NaN if DBH missing or it does not converge)."""
    if dbh_m is None or not math.isfinite(dbh_m) or dbh_m <= 0 or not profiles:
        return NAN
    base_w = [float(np.median(p.widths[-max(3, p.rows.size // 4) :])) for p in profiles]
    s = dbh_m / float(np.mean(base_w))
    for _ in range(cfg.scale_iterations):
        ws = [p.width_at_row(p.row_at_height(cfg.breast_height_m, s)) for p in profiles]
        ws = [w for w in ws if math.isfinite(w) and w > 0]
        if not ws:
            return NAN
        s_new = dbh_m / float(np.mean(ws))
        if abs(s_new - s) <= 1e-6 * s:
            return s_new
        s = s_new
    return s


def beta_cue(p: WidthProfile, scale: float, cfg: ParkConfig) -> float:
    if not math.isfinite(scale):
        return NAN
    w_low = p.width_at_row(p.row_at_height(cfg.flare_height_m, scale))
    w_bh = p.width_at_row(p.row_at_height(cfg.breast_height_m, scale))
    if not (math.isfinite(w_low) and math.isfinite(w_bh)) or w_bh <= 0:
        return NAN
    return w_low / w_bh - 1.0


def _ellipse_design(theta_deg: np.ndarray) -> np.ndarray:
    t = np.radians(2.0 * np.asarray(theta_deg, dtype=float))
    return np.column_stack([np.ones_like(t), np.cos(t), np.sin(t)])


def omega_loo(widths: np.ndarray, azimuth_deg: np.ndarray, min_views: int = 4) -> np.ndarray:
    """Leave-one-out ellipse residual |w - w_hat| / w_hat per view (NaN where not computable)."""
    w = np.asarray(widths, dtype=float)
    az = np.asarray(azimuth_deg, dtype=float)
    ok = np.isfinite(w) & (w > 0) & np.isfinite(az)
    out = np.full(w.shape, np.nan)
    if ok.sum() < min_views:
        return out
    idx = np.nonzero(ok)[0]
    for v in idx:
        others = idx[idx != v]
        a = _ellipse_design(az[others])
        if np.linalg.matrix_rank(a, tol=1e-8) < 3:
            continue
        c, *_ = np.linalg.lstsq(a, (w[others] / 2.0) ** 2, rcond=None)
        pred_sq = float((_ellipse_design(az[[v]]) @ c)[0])
        if pred_sq <= 0:
            continue
        w_hat = 2.0 * math.sqrt(pred_sq)
        out[v] = abs(w[v] - w_hat) / w_hat
    return out


def defect_fraction(
    masks: SegmentationMasks, p: WidthProfile, scale: float, cfg: ParkConfig
) -> float:
    if not masks.cue_measured or not math.isfinite(scale):
        return NAN
    lo, hi = cfg.defect_band_m
    top = p.row_at_height(hi, scale)
    bottom = p.row_at_height(lo, scale)
    band = np.zeros(masks.trunk.shape[0], bool)
    band[max(0, int(math.ceil(top))) : min(len(band), int(math.floor(bottom)) + 1)] = True
    trunk = masks.trunk & band[:, None]
    n = int(trunk.sum())
    return NAN if n == 0 else float((masks.cue & trunk).sum()) / n


@dataclass
class _View:
    row: dict[str, Any]
    masks: SegmentationMasks | None = None
    profile: WidthProfile | None = None
    kappa_ok: bool = False
    area_q: float = 0.0
    img_mult: float = 1.0
    notes: list[str] = field(default_factory=list)


def _blank(tree_id: str, view_id: str, slot: int, az: float, prov: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "tree_id": tree_id,
        "view_id": view_id,
        "view_slot": slot,
        "azimuth_deg": float(az),
        "mask": False,
    }
    for c in CUES:
        row[f"cue_{c}"] = NAN
        row[f"q_{c}"] = 0.0
    row["data_provenance"] = prov
    return row


def _float(x: Any) -> float | None:
    try:
        return None if x is None or pd.isna(x) else float(x)
    except (TypeError, ValueError):
        return None


def extract_park_features(
    ds: TreeDataset, segmenter: Segmenter, cfg: FeatureConfig, *, backend_name: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Feature tables in the Step 0 format (cue set park_rgb_v1), primary sessions only."""
    pk, qc = cfg.park, cfg.quality
    provs = set(ds.trees["data_provenance"].dropna().astype(str))
    if len(provs) != 1:
        raise ValueError(f"dataset must have exactly one data_provenance, found {sorted(provs)}")
    prov = provs.pop()
    views_all = ds.views.copy()
    views_all["tree_id"] = views_all["tree_id"].astype(str)
    trees = ds.trees.drop_duplicates("tree_id").set_index(
        ds.trees.drop_duplicates("tree_id")["tree_id"].astype(str)
    )
    view_rows, tree_rows = [], []
    for tid in sorted(trees.index):
        tv = views_all[(views_all.tree_id == tid) & views_all["is_primary_session"].astype(bool)]
        sessions = sorted(tv["session_id"].astype(str).unique())
        if len(sessions) > 1:
            raise ValueError(f"tree {tid} has more than one primary session")
        sid = sessions[0] if sessions else "nosession"
        by_slot = {int(r["view_slot"]): r for _, r in tv.iterrows()}
        vs: list[_View] = []
        for slot in range(V_MAX):
            r = by_slot.get(slot)
            az = float(r["azimuth_deg"]) if r is not None else float(AZIMUTH_SLOTS_DEG[slot])
            vid = str(r["view_id"]) if r is not None else format_view_id(tid, sid, slot)
            v = _View(_blank(tid, vid, slot, az, prov))
            vs.append(v)
            if r is None or not bool(r["view_available"]):
                continue
            try:
                rgb = ds.load_rgb(vid)
            except (FileNotFoundError, ValueError):
                continue
            m = segmenter.segment(rgb, tree_id=tid, view_id=vid)
            g = trunk_geometry(m.trunk, cfg.ground_plane.base_width_rows_fraction)
            if g is None or g.area_px < cfg.segmentation.min_trunk_area_px:
                continue
            v.row["mask"] = True
            v.masks, v.profile = m, WidthProfile.from_mask(m.trunk, pk.width_window_frac)
            v.row["_kappa"] = g.kappa_deg
            v.kappa_ok = (
                math.isfinite(g.kappa_deg)
                and g.elongation >= cfg.lean.min_trunk_elongation
                and g.side_border_fraction < 0.5
            )
            v.area_q = min(1.0, g.area_px / qc.good_trunk_area_px) * (1.0 - g.side_border_fraction)
            v.img_mult = image_quality_multiplier(r.get("image_quality_flag"), qc)

        dbh = _float(trees.loc[tid].get("dbh_cm"))
        usable = [v for v in vs if v.row["mask"] and v.profile is not None]
        scale = tree_scale([v.profile for v in usable], None if dbh is None else dbh / 100.0, pk)

        # lambda (Eq. A, unchanged from Phase 2)
        kappa = np.array([v.row.get("_kappa", NAN) for v in vs], dtype=float)
        az = np.array([v.row["azimuth_deg"] for v in vs], dtype=float)
        fit = fit_lean(
            kappa,
            az,
            np.array([v.row["mask"] and v.kappa_ok for v in vs]),
            min_views=cfg.lean.min_views,
            max_condition_number=cfg.lean.max_condition_number,
        )
        seen = view_lean_deg(fit.t_x, fit.t_y, az) if fit.valid else np.full(V_MAX, NAN)
        q_lam = 0.0
        if fit.valid:
            q_lam = math.exp(-fit.rmse_deg / qc.lean_rmse_scale_deg) * min(
                1.0, (fit.n_views - 1) / 2.0
            )

        # omega at 1.0 m (pixel widths; the shared scale only places the row)
        w10 = np.array(
            [
                (
                    v.profile.width_at_row(v.profile.row_at_height(pk.omega_height_m, scale))
                    if (v.row["mask"] and v.profile is not None and math.isfinite(scale))
                    else NAN
                )
                for v in vs
            ]
        )
        omega = omega_loo(w10, az, pk.min_views_omega)
        n_w = int(np.isfinite(w10).sum())

        for i, v in enumerate(vs):
            v.row.pop("_kappa", None)
            if not v.row["mask"]:
                continue
            vals = {
                "a": defect_fraction(v.masks, v.profile, scale, pk),
                "beta": beta_cue(v.profile, scale, pk),
                "lambda": float(seen[i]) if fit.valid else NAN,
                "omega": float(omega[i]),
            }
            qs = {
                "a": v.area_q,
                "beta": v.area_q,
                "lambda": q_lam,
                "omega": v.area_q * min(1.0, (n_w - 3) / 3.0) if n_w >= 4 else 0.0,
            }
            for c in CUES:
                ok = math.isfinite(vals[c])
                v.row[f"cue_{c}"] = vals[c] if ok else NAN
                v.row[f"q_{c}"] = float(np.clip(qs[c] * v.img_mult, 0, 1)) if ok else 0.0
            view_rows.append(v.row)
        view_rows.extend(v.row for v in vs if not v.row["mask"])
        tree_rows.append(
            {
                "tree_id": tid,
                "lean_tx": fit.t_x if fit.valid else NAN,
                "lean_ty": fit.t_y if fit.valid else NAN,
                "lean_valid": bool(fit.valid),
                "n_usable_views": int(sum(v.row["mask"] for v in vs)),
                "data_provenance": prov,
            }
        )

    fv = pd.DataFrame(view_rows).sort_values(["tree_id", "view_slot"]).reset_index(drop=True)
    fv["view_slot"] = fv["view_slot"].astype("int8")
    ft = pd.DataFrame(tree_rows)
    manifest = {
        "interfaces_version": F.INTERFACES_VERSION,
        "cue_set": CUE_SET,
        "cue_order": list(CUES),
        "data_provenance": prov,
        "segmentation_backend": backend_name
        or getattr(segmenter, "name", type(segmenter).__name__),
        "scale_method": "one scale per tree: DBH / mean breast-height width over views (Cauchy)",
        "park_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(pk).items()},
        "a_measured": bool(fv["cue_a"].notna().any()),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    if prov == "synthetic":
        manifest["notice"] = "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
    return fv, ft, manifest


def write_park_feature_tables(
    out_dir, views: pd.DataFrame, trees: pd.DataFrame, manifest: dict
) -> None:
    """Validate (Step 0 formats) then write features_views/trees.parquet + feature_manifest.json."""
    from pathlib import Path

    errs = F.validate_feature_views(views, manifest) + F.validate_feature_trees(trees)
    if errs:
        raise ValueError("park feature tables invalid:\n  " + "\n  ".join(errs[:20]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    views.to_parquet(out / "features_views.parquet", index=False)
    trees.to_parquet(out / "features_trees.parquet", index=False)
    F.write_json(manifest, out / "feature_manifest.json")
