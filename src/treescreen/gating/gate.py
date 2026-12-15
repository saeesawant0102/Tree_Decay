"""Dynamic reliability gate module and configuration loader (P4-T07 / Contract C4).

Reuses ``treescreen.anomaly.gate.DynamicGate`` directly so Phase 3 and Phase 4
share a single class identity for Contract C4. Parameterisation choices
(learnability of gamma/delta, initialisation, rho detachment, cue scale) are
configurable proposals under DR-53 pending Lead + Person 5 approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from treescreen.anomaly.gate import DynamicGate
from treescreen.common.config import ConfigError
from treescreen.common.constants import N_CUES


@dataclass(frozen=True)
class GateConfig:
    """Configuration for ``DynamicGate`` loaded from ``configs/gate.yaml`` (DR-53)."""

    n_cues: int = N_CUES
    learn_gamma: bool = True
    learn_delta: bool = True
    init_gamma: float = 0.0
    init_delta: float = 0.0
    detach_rho: bool = False
    standardize_before_gating: bool = True


def load_gate_config(path: Path | str = "configs/gate.yaml") -> GateConfig:
    """Load and validate ``configs/gate.yaml``."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Gate configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Expected YAML mapping in {cfg_path}")

    n_cues = int(raw.get("n_cues", N_CUES))
    if n_cues != N_CUES:
        raise ConfigError(f"n_cues must be {N_CUES} for Contract C4, got {n_cues}")

    return GateConfig(
        n_cues=n_cues,
        learn_gamma=bool(raw.get("learn_gamma", True)),
        learn_delta=bool(raw.get("learn_delta", True)),
        init_gamma=float(raw.get("init_gamma", 0.0)),
        init_delta=float(raw.get("init_delta", 0.0)),
        detach_rho=bool(raw.get("detach_rho", False)),
        standardize_before_gating=bool(raw.get("standardize_before_gating", True)),
    )


def create_dynamic_gate(config: GateConfig | None = None) -> DynamicGate:
    """Instantiate ``DynamicGate`` with DR-53 parameterisation settings."""
    cfg = config or GateConfig()
    gate = DynamicGate(
        n_cues=cfg.n_cues,
        learn_gamma=cfg.learn_gamma,
        learn_delta=cfg.learn_delta,
    )
    with torch.no_grad():
        gate.gamma.fill_(cfg.init_gamma)
        gate.delta.fill_(cfg.init_delta)
    return gate


__all__ = [
    "DynamicGate",
    "GateConfig",
    "create_dynamic_gate",
    "load_gate_config",
]
