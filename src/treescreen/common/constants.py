"""Locked and approved project-wide constants (MASTER_PROJECT.md §30)."""

from __future__ import annotations

CUE_ORDER: tuple[str, ...] = ("a", "s", "lambda", "tau")
N_CUES: int = 4
V_MAX: int = 6
AZIMUTH_SLOTS_DEG: tuple[int, ...] = (0, 60, 120, 180, 240, 300)
LABEL_THRESHOLD_PRIMARY: float = 0.30
LABEL_THRESHOLDS_SENSITIVITY: tuple[float, float] = (0.20, 0.40)
SCORE_DIRECTION: str = "higher_is_more_anomalous"

SCHEMA_VERSION_PROVISIONAL: str = "0.1.0-provisional"
ENV_DATA_ROOT: str = "TREESCREEN_DATA_ROOT"
ENV_OUTPUT_ROOT: str = "TREESCREEN_OUTPUT_ROOT"
