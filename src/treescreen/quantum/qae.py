"""Quantum Autoencoder detector and config loader (circuit execution blocked by DR-31).

Exposes the Contract C3 ``AnomalyDetector`` interface (``name = "quantum_ae"``,
``n_trainable_params = 32``, ``fit(fit_set, *, seed)``, ``distance(x)``) and
typed loading of ``configs/quantum.yaml``. Any call to ``fit`` or ``distance``
delegates to ``treescreen.quantum.circuit`` and therefore raises
``NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")`` until DR-31 is
approved by the project lead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from treescreen.anomaly.sound import SoundViewSet
from treescreen.common.config import ConfigError
from treescreen.quantum.circuit import DR31_BLOCK_MESSAGE, build_qae_qnode, is_circuit_approved
from treescreen.quantum.encoding import (
    N_LAYERS,
    N_PARAMS_PER_ROTATION,
    N_QUBITS,
    N_ROTATIONS,
    TOTAL_TRAINABLE_PARAMS,
    TRASH_WIRES,
    QuantumParameterBookkeeping,
    get_parameter_bookkeeping,
)


@dataclass(frozen=True)
class QuantumTrainingConfig:
    """Typed training configuration loaded from ``configs/quantum.yaml``."""

    execution_mode: str = "analytic"
    shots: int | None = None
    optimizer: str = "adam"
    learning_rate: float = 0.05
    steps: int = 200
    n_restarts: int = 1
    initialization: str = "gaussian"
    gaussian_std: float = 0.1
    early_stopping_patience: int | None = 25
    early_stopping_tol: float = 1e-6


@dataclass(frozen=True)
class QuantumEvaluationConfig:
    """Typed evaluation configuration loaded from ``configs/quantum.yaml``."""

    analytic: bool = True
    primary_shots: int = 10_000
    sensitivity_shots: tuple[int, int] = (1_000, 5_000)


@dataclass(frozen=True)
class QuantumConfig:
    """Top-level typed quantum configuration from ``configs/quantum.yaml``."""

    framework: str = "pennylane"
    device: str = "default.qubit"
    n_qubits: int = N_QUBITS
    n_rotations: int = N_ROTATIONS
    n_layers: int = N_LAYERS
    n_params_per_rotation: int = N_PARAMS_PER_ROTATION
    n_trainable_params: int = TOTAL_TRAINABLE_PARAMS
    trash_wires: tuple[int, int] = TRASH_WIRES
    dr31_approved: bool = False
    seed: int = 12345
    training: QuantumTrainingConfig = field(default_factory=QuantumTrainingConfig)
    evaluation: QuantumEvaluationConfig = field(default_factory=QuantumEvaluationConfig)
    noise_enabled: bool = False
    noise_channel: str = "depolarizing"
    noise_strength: float = 0.0
    noise_device: str = "default.mixed"
    output_subdir: str = "quantum_anomaly"


def load_quantum_config(path: Path | str = "configs/quantum.yaml") -> QuantumConfig:
    """Load and validate ``configs/quantum.yaml``."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Quantum configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Expected YAML mapping in {cfg_path}")

    tr = raw.get("training", {})
    ev = raw.get("evaluation", {})
    ns = raw.get("noise", {})
    out = raw.get("outputs", {})
    sens = ev.get("sensitivity_shots", [1000, 5000])
    if len(sens) != 2:
        raise ConfigError("evaluation.sensitivity_shots must contain exactly 2 integers")

    cfg = QuantumConfig(
        framework=str(raw.get("framework", "pennylane")),
        device=str(raw.get("device", "default.qubit")),
        n_qubits=int(raw.get("n_qubits", N_QUBITS)),
        n_rotations=int(raw.get("n_rotations", N_ROTATIONS)),
        n_layers=int(raw.get("n_layers", N_LAYERS)),
        n_params_per_rotation=int(raw.get("n_params_per_rotation", N_PARAMS_PER_ROTATION)),
        n_trainable_params=int(raw.get("n_trainable_params", TOTAL_TRAINABLE_PARAMS)),
        trash_wires=(
            int(raw.get("trash_wires", [2, 3])[0]),
            int(raw.get("trash_wires", [2, 3])[1]),
        ),
        dr31_approved=bool(raw.get("dr31_approved", False)),
        seed=int(raw.get("seed", 12345)),
        training=QuantumTrainingConfig(
            execution_mode=str(tr.get("execution_mode", "analytic")),
            shots=tr.get("shots", None),
            optimizer=str(tr.get("optimizer", "adam")),
            learning_rate=float(tr.get("learning_rate", 0.05)),
            steps=int(tr.get("steps", 200)),
            n_restarts=int(tr.get("n_restarts", 1)),
            initialization=str(tr.get("initialization", "gaussian")),
            gaussian_std=float(tr.get("gaussian_std", 0.1)),
            early_stopping_patience=tr.get("early_stopping_patience", 25),
            early_stopping_tol=float(tr.get("early_stopping_tol", 1e-6)),
        ),
        evaluation=QuantumEvaluationConfig(
            analytic=bool(ev.get("analytic", True)),
            primary_shots=int(ev.get("primary_shots", 10_000)),
            sensitivity_shots=(int(sens[0]), int(sens[1])),
        ),
        noise_enabled=bool(ns.get("enabled", False)),
        noise_channel=str(ns.get("channel", "depolarizing")),
        noise_strength=float(ns.get("strength", 0.0)),
        noise_device=str(ns.get("simulator_device", "default.mixed")),
        output_subdir=str(out.get("subdir", "quantum_anomaly")),
    )
    if cfg.n_qubits != N_QUBITS or cfg.n_rotations != N_ROTATIONS:
        raise ConfigError("n_qubits and n_rotations must remain 4 per DR-05")
    if cfg.n_trainable_params != TOTAL_TRAINABLE_PARAMS:
        raise ConfigError("n_trainable_params must equal 32 (4 rotations x 8 angles)")
    if cfg.training.shots is not None:
        raise ConfigError("DR-19 requires analytic training (training.shots must be null)")
    return cfg


class QuantumAutoencoder:
    """Four-qubit Quantum Autoencoder detector (Contract C3; blocked by DR-31).

    Until DR-31 is approved, ``fit()`` and ``distance()`` raise
    ``NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")``.
    """

    name: str = "quantum_ae"
    n_trainable_params: int = TOTAL_TRAINABLE_PARAMS

    def __init__(
        self,
        *,
        config: QuantumConfig | None = None,
        shots: int | None = None,
        device_name: str = "default.qubit",
    ) -> None:
        self.config = config or QuantumConfig(device=device_name)
        self.shots = shots
        self.device_name = self.config.device
        self.seed_: int | None = None
        self.weights_: np.ndarray | None = None
        self.loss_history_: list[list[float]] = []

    @property
    def bookkeeping(self) -> QuantumParameterBookkeeping:
        """Return parameter-count and simulator bookkeeping for this detector."""
        return get_parameter_bookkeeping(
            device=self.device_name,
            training_shots=self.config.training.shots,
            primary_eval_shots=self.config.evaluation.primary_shots,
            sensitivity_shots=self.config.evaluation.sensitivity_shots,
        )

    def metadata(self) -> dict[str, Any]:
        """Return structured metadata for manifests and Contract C3/C4 tracking."""
        return {
            "name": self.name,
            "n_trainable_params": self.n_trainable_params,
            "dr31_approved": is_circuit_approved(),
            "simulator": self.device_name,
            "analytic": self.shots is None,
            "shots": self.shots,
            "seed": self.seed_,
            "training": {
                "optimizer": self.config.training.optimizer,
                "learning_rate": self.config.training.learning_rate,
                "steps": self.config.training.steps,
                "n_restarts": self.config.training.n_restarts,
                "initialization": self.config.training.initialization,
                "shots": self.config.training.shots,
            },
        }

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> QuantumAutoencoder:
        """Fit QAE weights on training-fold sound views (blocked until DR-31 approval)."""
        del fit_set
        self.seed_ = int(seed)
        build_qae_qnode(shots=None, seed=self.seed_, device_name=self.device_name)
        raise NotImplementedError(DR31_BLOCK_MESSAGE)

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Compute max-over-rotations percentile anomaly distance (blocked until DR-31)."""
        del x
        if not is_circuit_approved():
            raise NotImplementedError(DR31_BLOCK_MESSAGE)
        raise NotImplementedError(DR31_BLOCK_MESSAGE)


__all__ = [
    "QuantumAutoencoder",
    "QuantumConfig",
    "QuantumEvaluationConfig",
    "QuantumTrainingConfig",
    "load_quantum_config",
]
