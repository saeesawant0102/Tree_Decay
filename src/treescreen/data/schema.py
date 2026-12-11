"""Provisional versioned dataset schema (0.1.0-provisional) and empty data-root helper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from treescreen.common.constants import (
    LABEL_THRESHOLD_PRIMARY,
    LABEL_THRESHOLDS_SENSITIVITY,
    SCHEMA_VERSION_PROVISIONAL,
)

SCHEMA_VERSION: str = SCHEMA_VERSION_PROVISIONAL
PROVENANCE_VALUES: tuple[str, ...] = ("real", "synthetic")
DATASET_STATUS_EMPTY: str = "EMPTY_PENDING_REAL_DATA"
FOLLOWUP_EVENT_TYPES: tuple[str, ...] = ("fall", "limb_failure", "none")
FOLLOWUP_CENSOR_REASONS: tuple[str, ...] = ("pruned", "felled", "other")


@dataclass(frozen=True)
class ColumnSpec:
    """Specification for a single metadata CSV column."""

    name: str
    dtype: str
    nullable: bool
    notes: str = ""
    pending_dr: str | None = None


TREES_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("tree_id", "string", False, "Unique tree identifier"),
    ColumnSpec("species", "string", True, "Scientific or common species name"),
    ColumnSpec("species_group", "string", True, "Sampling stratum / robustness group"),
    ColumnSpec("dbh_cm", "float64", True, "Diameter at breast height (cm)"),
    ColumnSpec("height_m", "float64", True, "Tree height (m)"),
    ColumnSpec("crown_size_m", "float64", True, "Crown size (definition pending)", "DR-36"),
    ColumnSpec("pit_length_m", "float64", True, "Tree pit length (m)"),
    ColumnSpec("pit_width_m", "float64", True, "Tree pit width (m)"),
    ColumnSpec("excavation_history", "string", True, "Categorical coding pending", "DR-36"),
    ColumnSpec("pruning_history", "string", True, "Categorical coding pending", "DR-36"),
    ColumnSpec("wind_exposure", "string", True, "Categorical/ordinal coding pending", "DR-36"),
    ColumnSpec("site_type", "string", True, "Street/park/median site type"),
    ColumnSpec("street_block_id", "string", True, "Required non-null for supervised use", "DR-35"),
    ColumnSpec("ward_id", "string", True, "Required non-null for supervised use", "DR-35"),
    ColumnSpec("latitude", "float64", True, "Private; never committed to Git"),
    ColumnSpec("longitude", "float64", True, "Private; never committed to Git"),
    ColumnSpec("severe_visible_defect_flag", "boolean", True, "Drives arborist override (DR-13)"),
    ColumnSpec("data_provenance", "string", False, "Enum: real | synthetic"),
    ColumnSpec("schema_version", "string", False, "Schema version string"),
)

VIEWS_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("tree_id", "string", False, "FK -> trees.tree_id"),
    ColumnSpec("session_id", "string", False, "Capture day/session ID"),
    ColumnSpec("is_primary_session", "boolean", False, "Primary session flag (DR-37)", "DR-37"),
    ColumnSpec("view_slot", "Int8", False, "Slot index 0..V_MAX-1"),
    ColumnSpec("view_id", "string", False, "Unique key: <tree_id>_<session_id>_s<slot>"),
    ColumnSpec("azimuth_deg", "float64", False, "[0, 360), north=0 clockwise"),
    ColumnSpec("capture_timestamp_rgb", "string", True, "ISO-8601 tz-aware timestamp"),
    ColumnSpec(
        "rgb_path", "string", True, "Relative to data root; required if view_available=True"
    ),
    ColumnSpec("thermal_am_path", "string", True, "Relative to data root (~08:30)"),
    ColumnSpec("thermal_pm_path", "string", True, "Relative to data root (~18:30)"),
    ColumnSpec("thermal_am_timestamp", "string", True, "ISO-8601 tz-aware timestamp"),
    ColumnSpec("thermal_pm_timestamp", "string", True, "ISO-8601 tz-aware timestamp"),
    ColumnSpec(
        "thermal_is_radiometric", "boolean", True, "Pending real-data confirmation", "DR-32"
    ),
    ColumnSpec("camera_model_rgb", "string", True, "Pending real-data confirmation", "DR-32"),
    ColumnSpec("camera_model_thermal", "string", True, "Pending real-data confirmation", "DR-32"),
    ColumnSpec("capture_distance_m", "float64", True, "Camera-to-trunk distance (m)"),
    ColumnSpec("weather", "string", True, "Weather condition"),
    ColumnSpec("sun_condition", "string", True, "Sun exposure condition"),
    ColumnSpec("wetness", "string", True, "Bark/surface wetness"),
    ColumnSpec("thermal_ref_description", "string", True, "T_ref definition pending", "DR-33"),
    ColumnSpec("thermal_ref_value", "float64", True, "T_ref numeric value pending", "DR-33"),
    ColumnSpec("view_available", "boolean", False, "False => blocked/unusable (m_v=0)"),
    ColumnSpec("unusable_reason", "string", True, "Reason when view_available=False"),
    ColumnSpec("image_quality_flag", "string", True, "Optional image quality flag"),
    ColumnSpec("data_provenance", "string", False, "Enum: real | synthetic"),
    ColumnSpec("schema_version", "string", False, "Schema version string"),
)

TOMOGRAPHY_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("tree_id", "string", False, "Unique FK -> trees.tree_id"),
    ColumnSpec("tomography_date", "string", False, "ISO-8601 date (must precede follow-up)"),
    ColumnSpec("compromised_pct", "float64", False, "Compromised cross-sectional area [0, 100]"),
    ColumnSpec("y_30", "Int8", False, "Derived: int(compromised_pct >= 30.0)"),
    ColumnSpec("y_20", "Int8", False, "Derived: int(compromised_pct >= 20.0)"),
    ColumnSpec("y_40", "Int8", False, "Derived: int(compromised_pct >= 40.0)"),
    ColumnSpec("tomography_device", "string", True, "Pending real-data confirmation", "DR-34"),
    ColumnSpec("tomography_method", "string", True, "Pending real-data confirmation", "DR-34"),
    ColumnSpec("quality_flag", "string", True, "Tomogram quality flag"),
    ColumnSpec("ambiguous_flag", "boolean", True, "Ambiguity flag (exposed, not auto-excluded)"),
    ColumnSpec("drilling_performed", "boolean", True, "Whether resistance drilling was performed"),
    ColumnSpec("sampling_probability", "float64", False, "p_i in (0, 1]; weight = 1/p_i"),
    ColumnSpec("sampling_stratum", "string", False, "species_group x visible_cue x sealing_level"),
    ColumnSpec("notes", "string", True, "Optional notes"),
    ColumnSpec("data_provenance", "string", False, "Enum: real | synthetic"),
    ColumnSpec("schema_version", "string", False, "Schema version string"),
)

INSPECTION_RATINGS_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("tree_id", "string", False, "FK -> trees.tree_id"),
    ColumnSpec("rating_value", "string", False, "Genuine visual inspection rating (DR-39)"),
    ColumnSpec("rating_scale", "string", False, "Rating scale definition"),
    ColumnSpec("rating_source", "string", False, "Origin/record source"),
    ColumnSpec("rating_date", "string", False, "ISO-8601 date"),
    ColumnSpec("rater_id", "string", True, "Optional rater identifier"),
    ColumnSpec("notes", "string", True, "Optional notes"),
)

FOLLOWUP_EVENTS_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("tree_id", "string", False, "FK -> trees.tree_id"),
    ColumnSpec("event_type", "string", False, "Enum: fall | limb_failure | none"),
    ColumnSpec("event_date", "string", True, "ISO-8601 date"),
    ColumnSpec("wind_speed", "float64", True, "Wind speed at event"),
    ColumnSpec("censored", "boolean", False, "Censoring indicator"),
    ColumnSpec("censor_reason", "string", True, "Enum: pruned | felled | other"),
)


def column_names(schema: tuple[ColumnSpec, ...]) -> list[str]:
    """Return ordered column names for a schema tuple."""
    return [col.name for col in schema]


def dtype_map(schema: tuple[ColumnSpec, ...]) -> dict[str, str]:
    """Return pandas dtype mapping for a schema tuple."""
    return {col.name: col.dtype for col in schema}


def empty_dataframe(schema: tuple[ColumnSpec, ...]) -> pd.DataFrame:
    """Create an empty DataFrame with exact column names and nullable dtypes."""
    data = {col.name: pd.Series(dtype=col.dtype) for col in schema}
    return pd.DataFrame(data)


def format_view_id(tree_id: str, session_id: str, view_slot: int) -> str:
    """Format canonical view_id = <tree_id>_<session_id>_s<slot>."""
    return f"{tree_id}_{session_id}_s{int(view_slot)}"


def derive_binary_label(compromised_pct: float, threshold_fraction: float) -> int:
    """Derive binary label: 1 if compromised_pct >= threshold_fraction * 100, else 0."""
    return int(float(compromised_pct) >= float(threshold_fraction) * 100.0)


def derive_all_labels(compromised_pct: float) -> dict[str, int]:
    """Return y_30, y_20, y_40 derived from compromised_pct [0, 100]."""
    return {
        "y_30": derive_binary_label(compromised_pct, LABEL_THRESHOLD_PRIMARY),
        "y_20": derive_binary_label(compromised_pct, LABEL_THRESHOLDS_SENSITIVITY[0]),
        "y_40": derive_binary_label(compromised_pct, LABEL_THRESHOLDS_SENSITIVITY[1]),
    }


def create_empty_data_root(root: Path | str) -> Path:
    """Create an EMPTY §10 dataset-root skeleton (no real records; real data pending).

    Creates:
      - manifest.yaml with dataset_status=EMPTY_PENDING_REAL_DATA and data_provenance=null
      - raw/rgb, raw/thermal, raw/tomography (reserved empty directory; pending DR-34)
      - metadata/{trees.csv, views.csv, tomography.csv} header-only (0 rows)
      - empty metadata/checksums.sha256
      - annotations/, interim/, processed/, splits/

    Does NOT create inspection_ratings.csv or followup_events.csv.
    """
    data_root = Path(root).expanduser().resolve()
    for rel_dir in (
        "raw/rgb",
        "raw/thermal",
        "raw/tomography",
        "metadata",
        "annotations",
        "interim",
        "processed",
        "splits",
    ):
        (data_root / rel_dir).mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset_version": "0.0.0-empty",
        "schema_version": SCHEMA_VERSION,
        "dataset_status": DATASET_STATUS_EMPTY,
        "data_provenance": None,
        "checksum_file": "metadata/checksums.sha256",
        "notes": (
            "Empty dataset skeleton. Real dataset acquisition and placement are PENDING "
            "(DR-32, DR-34, DR-35). raw/tomography/ is reserved and not part of schema "
            "0.1.0-provisional."
        ),
    }
    manifest_path = data_root / "manifest.yaml"
    with manifest_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    meta_dir = data_root / "metadata"
    empty_dataframe(TREES_SCHEMA).to_csv(meta_dir / "trees.csv", index=False, lineterminator="\n")
    empty_dataframe(VIEWS_SCHEMA).to_csv(meta_dir / "views.csv", index=False, lineterminator="\n")
    empty_dataframe(TOMOGRAPHY_SCHEMA).to_csv(
        meta_dir / "tomography.csv", index=False, lineterminator="\n"
    )

    checksums_path = data_root / "metadata" / "checksums.sha256"
    checksums_path.write_text("", encoding="utf-8")
    return data_root
