"""Typed loader for configs/features.yaml (Phase 2).

All numeric values are tunable design proposals (DR-41..DR-44), not research facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from treescreen.common.config import ConfigError

FEATURE_SCHEMA_VERSION: str = "0.1.0-provisional"
SEGMENTATION_BACKENDS: tuple[str, ...] = ("color_threshold", "manual", "sam")
PLANNED_SEGMENTATION_BACKENDS: tuple[str, ...] = ("mask2former",)
CUE_SET_NAMES: tuple[str, ...] = ("mumbai_v1", "park_rgb_v1")
T_REF_METHODS: tuple[str, ...] = ("background_median", "none")
REGISTRATION_METHODS: tuple[str, ...] = ("assumed_coaligned", "phase_correlation")


@dataclass(frozen=True)
class ColorThresholdConfig:
    trunk_hsv_low: tuple[int, int, int] = (5, 80, 40)
    trunk_hsv_high: tuple[int, int, int] = (25, 255, 200)
    cue_v_max: int = 45
    sealed_s_max: int = 30
    sealed_v_low: int = 80
    sealed_v_high: int = 210
    morph_kernel_px: int = 3


@dataclass(frozen=True)
class SamConfig:
    checkpoint: str = ""  # path to the SAM weights (Drive / Colab); never in Git
    model_type: str = "vit_b"
    device: str = "cpu"
    classical_prompts: bool = (
        True  # seed prompts from the classical mask when it looks like a trunk
    )


@dataclass(frozen=True)
class SegmentationConfig:
    backend: str = "color_threshold"
    manual_masks_dir: str = "annotations/masks"
    min_trunk_area_px: int = 40
    color_threshold: ColorThresholdConfig = field(default_factory=ColorThresholdConfig)
    sam: SamConfig = field(default_factory=SamConfig)


@dataclass(frozen=True)
class GroundPlaneConfig:
    horizon_row_fraction: float = 0.5
    principal_col_fraction: float = 0.5
    annulus_outer_radius_m: float = 1.0
    annulus_inner: str = "trunk_radius"
    front_half_only: bool = True
    base_width_rows_fraction: float = 0.15
    fallback_ellipse_aspect: float = 0.35
    fallback_outer_radius_trunk_widths: float = 3.0


@dataclass(frozen=True)
class LeanConfig:
    min_views: int = 2
    max_condition_number: float = 50.0
    min_trunk_elongation: float = 2.0


@dataclass(frozen=True)
class ThermalConfig:
    include_tau: bool = True
    t_ref_method: str = "background_median"
    t_trunk_statistic: str = "median"
    background_exclusion_dilate_px: int = 2
    registration: str = "assumed_coaligned"
    max_registration_shift_px: float = 4.0
    min_trunk_thermal_px: int = 6


@dataclass(frozen=True)
class QualityConfig:
    good_trunk_area_px: float = 400.0
    good_annulus_area_px: float = 200.0
    lean_rmse_scale_deg: float = 2.0
    uncalibrated_tau_factor: float = 1.0
    ellipse_fallback_s_factor: float = 0.5
    image_quality_penalties: dict[str, float] = field(
        default_factory=lambda: {"blur": 0.5, "glare": 0.5, "partial_occlusion": 0.7}
    )


@dataclass(frozen=True)
class ParkConfig:
    """Cue set park_rgb_v1 (CR-3 §4.3). Heights in metres above the trunk base."""

    breast_height_m: float = 1.3
    flare_height_m: float = 0.3
    omega_height_m: float = 1.0
    defect_band_m: tuple[float, float] = (0.0, 2.0)
    width_window_frac: float = 0.02  # half-window (fraction of trunk height) for width medians
    scale_iterations: int = 20
    min_views_omega: int = 4  # leave-one-out ellipse needs 3 other views
    masks_dir: str = "interim/masks/sam"  # precomputed trunk masks read by the park extractor


@dataclass(frozen=True)
class OutputsConfig:
    processed_dir: str = "processed"
    interim_dir: str = "interim"
    save_masks: bool = False
    save_qc_overlays: bool = False


@dataclass(frozen=True)
class FeatureConfig:
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    paths_config: str = "configs/paths.yaml"
    primary_sessions_only: bool = True
    cue_set: str = "mumbai_v1"
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    ground_plane: GroundPlaneConfig = field(default_factory=GroundPlaneConfig)
    lean: LeanConfig = field(default_factory=LeanConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    park: ParkConfig = field(default_factory=ParkConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict view (used for config hashing in manifests)."""
        return _to_dict(self)


def _to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def _build(cls: type, raw: dict[str, Any] | None, section: str) -> Any:
    raw = dict(raw or {})
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ConfigError(f"Unknown key(s) in features config section '{section}': {unknown}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        default = getattr(cls(), name)
        if hasattr(default, "__dataclass_fields__"):
            kwargs[name] = _build(type(default), value, f"{section}.{name}")
        elif isinstance(default, tuple):
            kwargs[name] = tuple(value)
        elif isinstance(default, bool):
            kwargs[name] = bool(value)
        elif isinstance(default, float):
            kwargs[name] = float(value)
        elif isinstance(default, int):
            kwargs[name] = int(value)
        elif isinstance(default, dict):
            kwargs[name] = {str(k): float(v) for k, v in (value or {}).items()}
        else:
            kwargs[name] = value
    return cls(**kwargs)


def validate_feature_config(cfg: FeatureConfig) -> None:
    """Raise ConfigError for unsupported or unimplemented choices."""
    backend = cfg.segmentation.backend
    if backend in PLANNED_SEGMENTATION_BACKENDS:
        raise ConfigError(
            f"Segmentation backend '{backend}' is PLANNED but not implemented "
            "(DR-41 open; see docs/segmentation_model_card.md)."
        )
    if backend not in SEGMENTATION_BACKENDS:
        raise ConfigError(f"Unknown segmentation backend '{backend}'.")
    if cfg.cue_set not in CUE_SET_NAMES:
        raise ConfigError(f"Unknown cue_set '{cfg.cue_set}'; expected one of {CUE_SET_NAMES}.")
    pk = cfg.park
    if not 0 < pk.flare_height_m < pk.omega_height_m < pk.breast_height_m:
        raise ConfigError("park heights must satisfy 0 < flare < omega < breast height.")
    if pk.min_views_omega < 4:
        raise ConfigError(
            "park.min_views_omega must be >= 4 (leave-one-out ellipse needs 3 others)."
        )
    if cfg.thermal.t_ref_method not in T_REF_METHODS:
        raise ConfigError(f"Unknown thermal.t_ref_method '{cfg.thermal.t_ref_method}'.")
    if cfg.thermal.registration not in REGISTRATION_METHODS:
        raise ConfigError(f"Unknown thermal.registration '{cfg.thermal.registration}'.")
    if cfg.ground_plane.annulus_inner != "trunk_radius":
        raise ConfigError("ground_plane.annulus_inner currently supports only 'trunk_radius'.")
    if cfg.lean.min_views < 2:
        raise ConfigError("lean.min_views must be >= 2 (Eq. A needs two non-opposite views).")
    for frac_name in ("horizon_row_fraction", "principal_col_fraction"):
        val = getattr(cfg.ground_plane, frac_name)
        if not 0.0 < val < 1.0:
            raise ConfigError(f"ground_plane.{frac_name} must be in (0, 1), got {val}.")


def load_feature_config(path: Path | str | None = None) -> FeatureConfig:
    """Load FeatureConfig from YAML (defaults when path is None)."""
    if path is None:
        cfg = FeatureConfig()
    else:
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise ConfigError(f"Features configuration file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"Expected YAML mapping in {cfg_path}")
        cfg = _build(FeatureConfig, raw, "features")
    validate_feature_config(cfg)
    return cfg
