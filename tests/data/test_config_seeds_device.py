"""Unit tests for config, seeds, device fallback, and run manifest."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from treescreen.common.config import ConfigError, load_config, resolve_data_root
from treescreen.common.constants import (
    AZIMUTH_SLOTS_DEG,
    CUE_ORDER,
    LABEL_THRESHOLD_PRIMARY,
    LABEL_THRESHOLDS_SENSITIVITY,
    N_CUES,
    SCORE_DIRECTION,
    V_MAX,
)
from treescreen.common.device import select_device
from treescreen.common.logging import get_logger
from treescreen.common.manifest import build_run_manifest, write_run_manifest
from treescreen.common.seeds import derive_seed, seed_everything


@pytest.mark.synthetic
def test_constants_match_master_spec() -> None:
    assert CUE_ORDER == ("a", "s", "lambda", "tau")
    assert N_CUES == 4
    assert V_MAX == 6
    assert AZIMUTH_SLOTS_DEG == (0, 60, 120, 180, 240, 300)
    assert LABEL_THRESHOLD_PRIMARY == 0.30
    assert LABEL_THRESHOLDS_SENSITIVITY == (0.20, 0.40)
    assert SCORE_DIRECTION == "higher_is_more_anomalous"


@pytest.mark.synthetic
def test_missing_data_root_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TREESCREEN_DATA_ROOT", raising=False)
    with pytest.raises(ConfigError, match="TREESCREEN_DATA_ROOT"):
        resolve_data_root(None, require_exists=True)

    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(missing))
    with pytest.raises(ConfigError, match="does not exist"):
        resolve_data_root(None, require_exists=True)


@pytest.mark.synthetic
def test_load_config_resolves_env_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_synthetic_root: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("TREESCREEN_DATA_ROOT", str(tmp_synthetic_root))
    monkeypatch.setenv("TREESCREEN_OUTPUT_ROOT", str(tmp_path / "out"))
    cfg = load_config("configs/paths.yaml")
    assert cfg.data_root == tmp_synthetic_root.resolve()
    assert cfg.output_root == (tmp_path / "out").resolve()
    assert cfg.dataset.v_max == 6


@pytest.mark.synthetic
def test_derive_seed_is_deterministic() -> None:
    s1 = derive_seed(12345, "splits")
    s2 = derive_seed(12345, "splits")
    s3 = derive_seed(12345, "other")
    assert s1 == s2
    assert s1 != s3
    rng1 = seed_everything(12345, "test")
    rng2 = seed_everything(12345, "test")
    assert float(rng1.random()) == float(rng2.random())


@pytest.mark.synthetic
def test_device_cpu_fallback() -> None:
    res_cpu = select_device("cpu")
    assert res_cpu.resolved == "cpu"
    res_auto = select_device("auto")
    assert res_auto.resolved in ("cpu", "cuda")


@pytest.mark.synthetic
def test_manifest_reproducibility_excluding_timestamp(
    tmp_synthetic_root: Path, tmp_path: Path
) -> None:
    common_kwargs = {
        "config_dict": {"base_seed": 12345, "v_max": 6},
        "device": "cpu",
        "data_root": tmp_synthetic_root,
        "data_provenance": "synthetic",
        "seeds": {"base_seed": 12345},
    }
    m1 = build_run_manifest(**common_kwargs)
    m2 = build_run_manifest(**common_kwargs)

    out_path = write_run_manifest(tmp_path / "run_manifest.json", m1)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["data_provenance"] == "synthetic"

    assert "timestamp_utc" in m1
    for non_det in ("timestamp_utc",):
        m1.pop(non_det, None)
        m2.pop(non_det, None)
    assert m1 == m2


@pytest.mark.synthetic
def test_logger_and_invalid_device_error() -> None:
    logger = get_logger("treescreen.test", level=logging.DEBUG)
    assert logger.level == logging.DEBUG
    with pytest.raises(ValueError, match="Unsupported device preference"):
        select_device("tpu")  # type: ignore[arg-type]


@pytest.mark.synthetic
def test_load_config_invalid_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_config(tmp_path / "missing.yaml")
