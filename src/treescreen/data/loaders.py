"""Dataset loaders per Contract C1 (MASTER_PROJECT.md §30.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from treescreen.common.config import Config
from treescreen.data.preprocess import load_and_normalize_rgb, read_thermal_raw
from treescreen.data.schema import (
    INSPECTION_RATINGS_SCHEMA,
    TOMOGRAPHY_SCHEMA,
    TREES_SCHEMA,
    VIEWS_SCHEMA,
    ColumnSpec,
    empty_dataframe,
)


@dataclass(frozen=True)
class ThermalFrame:
    """Raw thermal frame returned by TreeDataset.load_thermal (Contract C1).

    `temperature_c` is None unless radiometric calibration is confirmed (DR-32 is
    PENDING REAL-DATA CONFIRMATION, so temperature_c is always None in Phase 1).
    """

    raw: np.ndarray
    is_radiometric: bool | None
    temperature_c: np.ndarray | None
    metadata: dict[str, Any]


def _read_table(path: Path, schema: tuple[ColumnSpec, ...]) -> pd.DataFrame:
    """Read a metadata CSV using schema dtypes, preserving NaN/pd.NA for missing values."""
    if not path.exists():
        raise FileNotFoundError(f"Required metadata CSV not found: {path}")

    df = pd.read_csv(path, keep_default_na=True)
    if df.empty:
        # Preserve exact column list and nullable dtypes on empty skeleton
        out = empty_dataframe(schema)
        for col in df.columns:
            if col not in out.columns:
                out[col] = pd.Series(dtype="object")
        return out

    for col_spec in schema:
        if col_spec.name not in df.columns:
            continue
        if col_spec.dtype == "string":
            df[col_spec.name] = df[col_spec.name].astype("string")
        elif col_spec.dtype == "boolean":
            df[col_spec.name] = df[col_spec.name].astype("boolean")
        elif col_spec.dtype == "Int8":
            df[col_spec.name] = pd.to_numeric(df[col_spec.name], errors="raise").astype("Int8")
        elif col_spec.dtype == "float64":
            df[col_spec.name] = pd.to_numeric(df[col_spec.name], errors="raise").astype("float64")
    return df


def _resolve_inside_root(data_root: Path, rel_path: str) -> Path:
    """Resolve a relative path inside data_root, rejecting any path traversal."""
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute path not permitted in metadata: {rel_path!r}")
    resolved_root = data_root.resolve()
    resolved_target = (resolved_root / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes data root: {rel_path!r}") from exc
    return resolved_target


class TreeDataset:
    """Multi-view urban tree dataset loader (Contract C1)."""

    def __init__(
        self,
        data_root: Path,
        trees: pd.DataFrame,
        views: pd.DataFrame,
        labels: pd.DataFrame,
        ratings: pd.DataFrame | None = None,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.trees = trees
        self.views = views
        self.labels = labels
        self.ratings = ratings
        self._views_by_id: dict[str, pd.Series] = (
            {str(row["view_id"]): row for _, row in views.iterrows()}
            if not views.empty and "view_id" in views.columns
            else {}
        )

    @classmethod
    def from_root(cls, data_root: Path | str) -> TreeDataset:
        """Load TreeDataset directly from a data_root directory."""
        root = Path(data_root).expanduser().resolve()
        meta_dir = root / "metadata"

        trees = _read_table(meta_dir / "trees.csv", TREES_SCHEMA)
        views = _read_table(meta_dir / "views.csv", VIEWS_SCHEMA)
        if not views.empty and "view_slot" in views.columns:
            views = views.sort_values(
                ["tree_id", "session_id", "view_slot"], kind="mergesort"
            ).reset_index(drop=True)
        labels = _read_table(meta_dir / "tomography.csv", TOMOGRAPHY_SCHEMA)

        ratings_path = meta_dir / "inspection_ratings.csv"
        ratings = (
            _read_table(ratings_path, INSPECTION_RATINGS_SCHEMA) if ratings_path.exists() else None
        )
        return cls(data_root=root, trees=trees, views=views, labels=labels, ratings=ratings)

    @classmethod
    def from_config(cls, cfg: Config) -> TreeDataset:
        """Load TreeDataset from a typed Config (Contract C1)."""
        return cls.from_root(cfg.data_root)

    def _get_view_row(self, view_id: str) -> pd.Series:
        if view_id not in self._views_by_id:
            raise KeyError(f"Unknown view_id: {view_id!r}")
        return self._views_by_id[view_id]

    def load_rgb(self, view_id: str) -> np.ndarray:
        """Load EXIF-corrected RGB uint8 image (H, W, 3) for view_id."""
        row = self._get_view_row(view_id)
        rel_path = row.get("rgb_path")
        if pd.isna(rel_path) or not str(rel_path).strip():
            raise FileNotFoundError(
                f"No rgb_path recorded for view_id={view_id!r} "
                f"(view_available={row.get('view_available')})."
            )
        img_path = _resolve_inside_root(self.data_root, str(rel_path))
        return load_and_normalize_rgb(img_path)

    def load_thermal(self, view_id: str, session: Literal["am", "pm"]) -> ThermalFrame:
        """Load raw thermal frame for view_id and session ('am' or 'pm').

        Never claims calibrated temperature unless DR-32 radiometric calibration is confirmed.
        In Phase 1, `temperature_c` is always None.
        """
        if session not in ("am", "pm"):
            raise ValueError(f"Thermal session must be 'am' or 'pm', got {session!r}")

        row = self._get_view_row(view_id)
        col = f"thermal_{session}_path"
        rel_path = row.get(col)
        if pd.isna(rel_path) or not str(rel_path).strip():
            raise FileNotFoundError(f"No {col} recorded for view_id={view_id!r}.")

        img_path = _resolve_inside_root(self.data_root, str(rel_path))
        raw_arr, meta = read_thermal_raw(img_path)

        raw_rad = row.get("thermal_is_radiometric")
        is_radiometric: bool | None = None if pd.isna(raw_rad) else bool(raw_rad)
        meta["session"] = session
        meta["view_id"] = view_id
        meta["is_radiometric"] = is_radiometric

        # DR-32 is PENDING REAL-DATA CONFIRMATION: never fabricate calibrated temperatures.
        return ThermalFrame(
            raw=raw_arr,
            is_radiometric=is_radiometric,
            temperature_c=None,
            metadata=meta,
        )
