"""Typed configuration loading and environment-variable path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from treescreen.common.constants import (
    AZIMUTH_SLOTS_DEG,
    ENV_DATA_ROOT,
    ENV_OUTPUT_ROOT,
    LABEL_THRESHOLD_PRIMARY,
    LABEL_THRESHOLDS_SENSITIVITY,
    SCHEMA_VERSION_PROVISIONAL,
    V_MAX,
)


class ConfigError(ValueError):
    """Raised when configuration or required environment variables are invalid or missing."""


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-level configuration loaded from configs/dataset.yaml."""

    schema_version: str = SCHEMA_VERSION_PROVISIONAL
    v_max: int = V_MAX
    azimuth_slots_deg: tuple[int, ...] = AZIMUTH_SLOTS_DEG
    azimuth_convention: str = "north_0_clockwise_deg"
    azimuth_tolerance_deg: float = 15.0
    threshold_primary: float = LABEL_THRESHOLD_PRIMARY
    thresholds_sensitivity: tuple[float, float] = LABEL_THRESHOLDS_SENSITIVITY
    provisional: bool = True


@dataclass(frozen=True)
class Config:
    """Top-level typed runtime configuration."""

    data_root: Path
    output_root: Path
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    base_seed: int = 12345
    raw_paths_config: dict[str, Any] = field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_dataset_config(path: Path | str) -> DatasetConfig:
    """Load DatasetConfig from a YAML file."""
    cfg_path = Path(path)
    raw = _read_yaml(cfg_path)
    thresholds = raw.get("thresholds", {})
    sens = thresholds.get("sensitivity", list(LABEL_THRESHOLDS_SENSITIVITY))
    return DatasetConfig(
        schema_version=str(raw.get("schema_version", SCHEMA_VERSION_PROVISIONAL)),
        v_max=int(raw.get("v_max", V_MAX)),
        azimuth_slots_deg=tuple(int(x) for x in raw.get("azimuth_slots_deg", AZIMUTH_SLOTS_DEG)),
        azimuth_convention=str(raw.get("azimuth_convention", "north_0_clockwise_deg")),
        azimuth_tolerance_deg=float(raw.get("azimuth_tolerance_deg", 15.0)),
        threshold_primary=float(thresholds.get("primary", LABEL_THRESHOLD_PRIMARY)),
        thresholds_sensitivity=(float(sens[0]), float(sens[1])),
        provisional=bool(raw.get("provisional", True)),
    )


def resolve_data_root(
    configured_root: str | Path | None = None,
    *,
    require_exists: bool = True,
) -> Path:
    """Resolve TREESCREEN_DATA_ROOT from environment or explicit config."""
    env_val = os.environ.get(ENV_DATA_ROOT, "").strip()
    raw_val = env_val or (str(configured_root).strip() if configured_root else "")
    if not raw_val:
        raise ConfigError(
            f"{ENV_DATA_ROOT} is not set. Set {ENV_DATA_ROOT} to the dataset root directory "
            "(outside the Git repository)."
        )
    root = Path(raw_val).expanduser().resolve()
    if require_exists and not root.exists():
        raise ConfigError(f"{ENV_DATA_ROOT} points to '{root}', which does not exist on disk.")
    return root


def resolve_output_root(configured_root: str | Path | None = None) -> Path:
    """Resolve TREESCREEN_OUTPUT_ROOT from environment, config, or default ./outputs."""
    env_val = os.environ.get(ENV_OUTPUT_ROOT, "").strip()
    raw_val = env_val or (str(configured_root).strip() if configured_root else "./outputs")
    return Path(raw_val).expanduser().resolve()


def load_config(
    config_path: Path | str = "configs/paths.yaml",
    *,
    require_data_root_exists: bool = True,
) -> Config:
    """Load typed Config from paths.yaml, dataset.yaml, and environment variables."""
    paths_file = Path(config_path)
    raw = _read_yaml(paths_file)

    data_root = resolve_data_root(
        raw.get("data_root"),
        require_exists=require_data_root_exists,
    )
    output_root = resolve_output_root(raw.get("output_root"))

    ds_cfg_rel = raw.get("dataset_config", "configs/dataset.yaml")
    ds_cfg_path = Path(ds_cfg_rel)
    if not ds_cfg_path.is_absolute() and not ds_cfg_path.exists():
        candidate = paths_file.parent / ds_cfg_path.name
        if candidate.exists():
            ds_cfg_path = candidate
    dataset_cfg = load_dataset_config(ds_cfg_path) if ds_cfg_path.exists() else DatasetConfig()

    device_pref = str(raw.get("device", "auto")).lower()
    if device_pref not in ("auto", "cpu", "cuda"):
        raise ConfigError(f"Invalid device preference '{device_pref}'; expected auto|cpu|cuda.")

    return Config(
        data_root=data_root,
        output_root=output_root,
        dataset=dataset_cfg,
        device=device_pref,  # type: ignore[arg-type]
        base_seed=int(raw.get("base_seed", 12345)),
        raw_paths_config=raw,
    )
