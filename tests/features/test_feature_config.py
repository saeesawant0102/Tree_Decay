"""Tests for configs/features.yaml loading and validation (synthetic-free, pure config)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from treescreen.common.config import ConfigError
from treescreen.features.config import FeatureConfig, load_feature_config, validate_feature_config

pytestmark = pytest.mark.synthetic


def test_repo_features_yaml_loads_and_matches_documented_defaults() -> None:
    cfg = load_feature_config("configs/features.yaml")
    assert cfg.feature_schema_version == "0.1.0-provisional"
    assert cfg.segmentation.backend == "color_threshold"
    assert cfg.thermal.include_tau is True
    assert cfg.ground_plane.front_half_only is True
    assert cfg.lean.min_views == 2
    assert cfg.to_dict()["segmentation"]["color_threshold"]["trunk_hsv_low"] == [5, 80, 40]


def test_defaults_without_file_are_valid() -> None:
    assert isinstance(load_feature_config(None), FeatureConfig)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "f.yaml"
    p.write_text("segmentation:\n  backend: color_threshold\n  typo_key: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="typo_key"):
        load_feature_config(p)


@pytest.mark.parametrize("backend", ["sam", "mask2former"])
def test_planned_backends_raise_not_implemented(backend: str) -> None:
    cfg = FeatureConfig()
    with pytest.raises(ConfigError, match="PLANNED"):
        validate_feature_config(
            replace(cfg, segmentation=replace(cfg.segmentation, backend=backend))
        )


def test_invalid_choices_raise() -> None:
    cfg = FeatureConfig()
    with pytest.raises(ConfigError):
        validate_feature_config(replace(cfg, thermal=replace(cfg.thermal, registration="magic")))
    with pytest.raises(ConfigError):
        validate_feature_config(replace(cfg, thermal=replace(cfg.thermal, t_ref_method="sky")))
    with pytest.raises(ConfigError):
        validate_feature_config(replace(cfg, lean=replace(cfg.lean, min_views=1)))
    with pytest.raises(ConfigError):
        validate_feature_config(
            replace(cfg, ground_plane=replace(cfg.ground_plane, horizon_row_fraction=1.2))
        )


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_feature_config(tmp_path / "nope.yaml")
