"""Dataset validation utilities (Phase 1, P1-T04)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from treescreen.common.config import DatasetConfig
from treescreen.data.preprocess import verify_image_readable
from treescreen.data.schema import (
    DATASET_STATUS_EMPTY,
    PROVENANCE_VALUES,
    TOMOGRAPHY_SCHEMA,
    TREES_SCHEMA,
    VIEWS_SCHEMA,
    ColumnSpec,
    derive_all_labels,
    format_view_id,
)


@dataclass
class ValidationReport:
    """Result of validating a dataset root."""

    status: Literal["VALID", "INVALID", "EMPTY_PENDING_REAL_DATA"]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status == "VALID" and len(self.errors) == 0

    @property
    def is_empty(self) -> bool:
        return self.status == "EMPTY_PENDING_REAL_DATA"

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0 or self.status == "INVALID"


def _circular_angle_diff_deg(a: float, b: float) -> float:
    diff = abs(float(a) - float(b)) % 360.0
    return min(diff, 360.0 - diff)


def _check_required_columns_and_nulls(
    df: pd.DataFrame,
    schema: tuple[ColumnSpec, ...],
    table_name: str,
    errors: list[str],
) -> None:
    expected = [c.name for c in schema]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        errors.append(f"{table_name}: missing required columns: {missing_cols}")
        return

    if df.empty:
        return

    for col in schema:
        if not col.nullable:
            null_mask = df[col.name].isna()
            if col.dtype == "string":
                null_mask = null_mask | (df[col.name].astype(str).str.strip() == "")
            if null_mask.any():
                n_bad = int(null_mask.sum())
                errors.append(
                    f"{table_name}.{col.name}: {n_bad} null/empty value(s) in non-nullable column."
                )


def _check_path_inside_root(
    data_root: Path, rel_path: str, context: str, errors: list[str]
) -> Path | None:
    p = Path(rel_path)
    if p.is_absolute():
        errors.append(f"{context}: absolute path not allowed ({rel_path!r}).")
        return None
    resolved_root = data_root.resolve()
    resolved_target = (resolved_root / p).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError:
        errors.append(f"{context}: path escapes data root ({rel_path!r}).")
        return None
    return resolved_target


def _verify_checksums(data_root: Path, checksums_path: Path, errors: list[str]) -> None:
    if not checksums_path.exists():
        return
    lines = [
        ln.strip() for ln in checksums_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not lines:
        return
    for line in lines:
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            errors.append(f"checksums.sha256: malformed line {line!r}")
            continue
        expected_hash, rel_str = parts[0].lower(), parts[1].lstrip("*").strip()
        target = _check_path_inside_root(data_root, rel_str, "checksums.sha256", errors)
        if target is None:
            continue
        if not target.exists():
            errors.append(f"checksums.sha256: missing file {rel_str!r}")
            continue
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        if actual_hash != expected_hash:
            errors.append(
                f"checksums.sha256: mismatch for {rel_str!r} "
                f"(expected {expected_hash}, got {actual_hash})"
            )


def validate_dataset(
    data_root: Path | str,
    dataset_cfg: DatasetConfig | None = None,
) -> ValidationReport:
    """Validate a dataset root against schema 0.1.0-provisional (P1-T04)."""
    cfg = dataset_cfg or DatasetConfig()
    root = Path(data_root).expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []

    if not root.exists():
        return ValidationReport(status="INVALID", errors=[f"Data root does not exist: {root}"])

    manifest_path = root / "manifest.yaml"
    manifest: dict[str, Any] = {}
    if not manifest_path.exists():
        errors.append("Missing manifest.yaml at data root.")
    else:
        try:
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            if not isinstance(manifest, dict):
                errors.append("manifest.yaml must be a YAML mapping.")
                manifest = {}
        except yaml.YAMLError as exc:
            errors.append(f"Failed to parse manifest.yaml: {exc}")

    meta_dir = root / "metadata"
    trees_path = meta_dir / "trees.csv"
    views_path = meta_dir / "views.csv"
    tomo_path = meta_dir / "tomography.csv"

    for req_file in (trees_path, views_path, tomo_path):
        if not req_file.exists():
            errors.append(
                f"Missing required metadata file: {req_file.relative_to(root).as_posix()}"
            )

    if errors:
        return ValidationReport(status="INVALID", errors=errors, warnings=warnings)

    trees = pd.read_csv(trees_path, keep_default_na=True)
    views = pd.read_csv(views_path, keep_default_na=True)
    tomo = pd.read_csv(tomo_path, keep_default_na=True)

    _check_required_columns_and_nulls(trees, TREES_SCHEMA, "trees.csv", errors)
    _check_required_columns_and_nulls(views, VIEWS_SCHEMA, "views.csv", errors)
    _check_required_columns_and_nulls(tomo, TOMOGRAPHY_SCHEMA, "tomography.csv", errors)

    if errors:
        return ValidationReport(status="INVALID", errors=errors, warnings=warnings)

    # Empty skeleton handling (F2): never report as a real-data pass.
    if trees.empty and views.empty and tomo.empty:
        prov = manifest.get("data_provenance")
        if prov is not None:
            errors.append(
                f"Empty skeleton must have data_provenance=null in manifest.yaml, got {prov!r}."
            )
        ds_status = manifest.get("dataset_status")
        if ds_status != DATASET_STATUS_EMPTY:
            warnings.append(
                f"Empty skeleton manifest dataset_status is {ds_status!r}; "
                f"expected {DATASET_STATUS_EMPTY!r}."
            )
        warnings.append("EMPTY — no records; real data pending")
        status: Literal["VALID", "INVALID", "EMPTY_PENDING_REAL_DATA"] = (
            "INVALID" if errors else "EMPTY_PENDING_REAL_DATA"
        )
        return ValidationReport(
            status=status,
            errors=errors,
            warnings=warnings,
            summary={"n_trees": 0, "n_views": 0, "n_tomography": 0, "data_provenance": None},
        )

    # Duplicate keys
    if trees["tree_id"].duplicated().any():
        dups = trees.loc[trees["tree_id"].duplicated(), "tree_id"].tolist()
        errors.append(f"trees.csv: duplicate tree_id(s): {dups[:5]}")

    if not views.empty:
        if views["view_id"].duplicated().any():
            dups = views.loc[views["view_id"].duplicated(), "view_id"].tolist()
            errors.append(f"views.csv: duplicate view_id(s): {dups[:5]}")
        if views.duplicated(subset=["tree_id", "session_id", "view_slot"]).any():
            errors.append("views.csv: duplicate (tree_id, session_id, view_slot) key(s).")

    if not tomo.empty and tomo["tree_id"].duplicated().any():
        dups = tomo.loc[tomo["tree_id"].duplicated(), "tree_id"].tolist()
        errors.append(f"tomography.csv: duplicate tree_id(s): {dups[:5]}")

    # Orphan rows
    tree_ids = set(trees["tree_id"].astype(str))
    if not views.empty:
        orphan_views = set(views["tree_id"].astype(str)) - tree_ids
        if orphan_views:
            errors.append(
                f"views.csv: orphan tree_id(s) not in trees.csv: {sorted(orphan_views)[:5]}"
            )
    if not tomo.empty:
        orphan_tomo = set(tomo["tree_id"].astype(str)) - tree_ids
        if orphan_tomo:
            errors.append(
                f"tomography.csv: orphan tree_id(s) not in trees.csv: {sorted(orphan_tomo)[:5]}"
            )

    # Provenance consistency (no mixed real/synthetic)
    provenances: set[str] = set()
    for tbl_name, df in (("trees.csv", trees), ("views.csv", views), ("tomography.csv", tomo)):
        if df.empty:
            continue
        vals = set(df["data_provenance"].dropna().astype(str))
        invalid_vals = vals - set(PROVENANCE_VALUES)
        if invalid_vals:
            errors.append(f"{tbl_name}: invalid data_provenance values: {sorted(invalid_vals)}")
        provenances.update(vals)

    manifest_prov = manifest.get("data_provenance")
    if manifest_prov is not None:
        if str(manifest_prov) not in PROVENANCE_VALUES:
            errors.append(f"manifest.yaml: invalid data_provenance {manifest_prov!r}")
        else:
            provenances.add(str(manifest_prov))

    if len(provenances) > 1:
        errors.append(
            f"Mixed data_provenance detected across dataset/manifest: {sorted(provenances)}"
        )

    # Views validation: slots, azimuth, view_id convention, image paths
    for idx, row in views.iterrows():
        vid = str(row["view_id"])
        expected_vid = format_view_id(
            str(row["tree_id"]), str(row["session_id"]), int(row["view_slot"])
        )
        if vid != expected_vid:
            errors.append(f"views.csv row {idx}: view_id {vid!r} != expected {expected_vid!r}")

        slot = int(row["view_slot"])
        if slot < 0 or slot >= cfg.v_max:
            errors.append(f"views.csv ({vid}): view_slot={slot} outside [0, {cfg.v_max - 1}].")

        az = float(row["azimuth_deg"])
        if not (0.0 <= az < 360.0):
            errors.append(f"views.csv ({vid}): azimuth_deg={az} outside [0, 360).")
        elif 0 <= slot < len(cfg.azimuth_slots_deg):
            nominal = cfg.azimuth_slots_deg[slot]
            if _circular_angle_diff_deg(az, nominal) > cfg.azimuth_tolerance_deg:
                warnings.append(
                    f"views.csv ({vid}): azimuth_deg={az} deviates from nominal {nominal}° "
                    f"by > {cfg.azimuth_tolerance_deg}°."
                )

        available = bool(row["view_available"])
        rgb_rel = row.get("rgb_path")
        if available:
            if pd.isna(rgb_rel) or not str(rgb_rel).strip():
                errors.append(f"views.csv ({vid}): view_available=True requires non-null rgb_path.")
            else:
                rgb_abs = _check_path_inside_root(
                    root, str(rgb_rel), f"views.csv ({vid}) rgb_path", errors
                )
                if rgb_abs is not None:
                    try:
                        verify_image_readable(rgb_abs)
                    except (FileNotFoundError, ValueError) as exc:
                        errors.append(f"views.csv ({vid}) rgb_path: {exc}")
        elif pd.notna(rgb_rel) and str(rgb_rel).strip():
            # Even if view_available=False, a provided path must not escape data_root
            _check_path_inside_root(root, str(rgb_rel), f"views.csv ({vid}) rgb_path", errors)

        for th_col in ("thermal_am_path", "thermal_pm_path"):
            th_rel = row.get(th_col)
            if pd.notna(th_rel) and str(th_rel).strip():
                th_abs = _check_path_inside_root(
                    root, str(th_rel), f"views.csv ({vid}) {th_col}", errors
                )
                if th_abs is not None:
                    try:
                        verify_image_readable(th_abs)
                    except (FileNotFoundError, ValueError) as exc:
                        errors.append(f"views.csv ({vid}) {th_col}: {exc}")

    # Tomography validation: ranges, derived labels, sampling_probability, supervised block/ward
    trees_indexed = trees.drop_duplicates(subset=["tree_id"], keep="first").set_index("tree_id")
    for _, row in tomo.iterrows():
        tid = str(row["tree_id"])
        pct = float(row["compromised_pct"])
        if not (0.0 <= pct <= 100.0):
            errors.append(f"tomography.csv ({tid}): compromised_pct={pct} outside [0, 100].")

        expected_y = derive_all_labels(pct)
        for col_name, exp_val in expected_y.items():
            if int(row[col_name]) != exp_val:
                errors.append(
                    f"tomography.csv ({tid}): {col_name}={int(row[col_name])} inconsistent with "
                    f"compromised_pct={pct} (expected {exp_val})."
                )

        p_i = float(row["sampling_probability"])
        if not (0.0 < p_i <= 1.0):
            errors.append(f"tomography.csv ({tid}): sampling_probability={p_i} outside (0, 1].")

        if tid in trees_indexed.index:
            t_row = trees_indexed.loc[tid]
            if pd.isna(t_row["street_block_id"]) or not str(t_row["street_block_id"]).strip():
                errors.append(
                    f"trees.csv ({tid}): street_block_id must be non-null for tomographed tree."
                )
            if pd.isna(t_row["ward_id"]) or not str(t_row["ward_id"]).strip():
                errors.append(f"trees.csv ({tid}): ward_id must be non-null for tomographed tree.")

    _verify_checksums(root, meta_dir / "checksums.sha256", errors)

    summary = {
        "n_trees": int(len(trees)),
        "n_views": int(len(views)),
        "n_tomography": int(len(tomo)),
        "n_unlabelled_trees": int(len(tree_ids - set(tomo["tree_id"].astype(str)))),
        "data_provenance": sorted(provenances)[0] if len(provenances) == 1 else None,
    }
    return ValidationReport(
        status="INVALID" if errors else "VALID",
        errors=errors,
        warnings=warnings,
        summary=summary,
    )
