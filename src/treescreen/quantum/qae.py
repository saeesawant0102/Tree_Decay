"""Quantum Autoencoder detector and config loader (K6; use on real data blocked by DR-31).

``QuantumAutoencoder`` follows the Contract C3 detector interface (``name``,
``n_trainable_params = 32``, ``fit(fit_set, *, seed)``, ``distance(x)``). The circuit is a
proposal under review: see ``treescreen.quantum.circuit`` for the approval gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from treescreen.anomaly.quantum_math import finite_shot_estimate
from treescreen.anomaly.sound import SoundViewSet
from treescreen.common.config import ConfigError
from treescreen.common.seeds import derive_seed
from treescreen.quantum.circuit import (
    DEFAULT_ENTANGLER,
    ENTANGLERS,
    is_circuit_approved,
    require_circuit_approval,
    torch_state_probabilities,
)
from treescreen.quantum.encoding import (
    N_LAYERS,
    N_PARAMS_PER_ROTATION,
    N_QUBITS,
    N_ROTATIONS,
    TOTAL_TRAINABLE_PARAMS,
    TRASH_WIRES,
    QuantumParameterBookkeeping,
    cue_rotations,
    encode_cues,
    get_parameter_bookkeeping,
    rotation_percentiles,
    trash_distance,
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
    """Four-qubit Quantum Autoencoder detector (Contract C3, K6).

    ``fit`` trains four independent 8-angle circuits (one per cue-order rotation) on the
    local trash loss (Eq. B); ``distance`` returns the largest per-rotation percentile of
    the trash distance (Eq. C) among the fitting views. Training is analytic (DR-19).

    Blocked by DR-31: until the circuit is approved, ``fit`` and ``distance`` raise
    ``NotImplementedError`` unless ``allow_unapproved_circuit=True``, which is for
    synthetic software checks only.
    """

    name: str = "quantum_ae"
    n_trainable_params: int = TOTAL_TRAINABLE_PARAMS

    def __init__(
        self,
        *,
        config: QuantumConfig | None = None,
        shots: int | None = None,
        device_name: str = "default.qubit",
        entangler: str = DEFAULT_ENTANGLER,
        allow_unapproved_circuit: bool = False,
    ) -> None:
        if entangler not in ENTANGLERS:
            raise ValueError(f"unknown entangler {entangler!r}")
        self.config = config or QuantumConfig(device=device_name)
        self.shots = shots
        self.device_name = self.config.device
        self.entangler = entangler
        self.allow_unapproved_circuit = bool(allow_unapproved_circuit)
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
            "entangler": self.entangler,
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

    def _angles(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_QUBITS or not np.isfinite(x).all():
            raise ValueError("expected finite array of shape (N, 4)")
        return cue_rotations(encode_cues((x - self.mean_) / self.scale_))

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            p = torch_state_probabilities(
                torch.as_tensor(self._angles(x)),
                torch.as_tensor(self.weights_),
                entangler=self.entangler,
            ).numpy()
        return p / p.sum(axis=-1, keepdims=True)

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> QuantumAutoencoder:
        """Fit the 32 angles on training-fold sound views only."""
        self.seed_ = int(seed)
        require_circuit_approval(allow_unapproved=self.allow_unapproved_circuit)
        import torch

        cfg = self.config.training
        if cfg.optimizer != "adam" or cfg.initialization != "gaussian":
            raise ConfigError("only the Adam optimiser with Gaussian initialisation is implemented")
        if cfg.steps < 1 or cfg.n_restarts < 1:
            raise ConfigError("steps and n_restarts must be at least 1")
        x = np.asarray(fit_set.fit_views, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_QUBITS or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("fitting views must be a finite (N >= 2, 4) array")
        self.mean_, self.scale_ = x.mean(axis=0), x.std(axis=0)
        if np.any(self.scale_ <= 1e-12):
            raise ValueError("fitting cues must have nonzero variance")
        phi = torch.as_tensor(self._angles(x))
        index = torch.arange(16)
        zero2, zero3 = (index & 2) == 0, (index & 1) == 0

        best_loss = np.full(N_ROTATIONS, np.inf)
        best = np.zeros((N_ROTATIONS, N_LAYERS, N_QUBITS))
        self.loss_history_ = []
        for restart in range(cfg.n_restarts):
            start = np.stack(
                [
                    np.random.default_rng(
                        derive_seed(self.seed_, f"qae_rotation_{k}_restart_{restart}")
                    ).normal(0.0, cfg.gaussian_std, size=(N_LAYERS, N_QUBITS))
                    for k in range(N_ROTATIONS)
                ]
            )
            theta = torch.tensor(start, requires_grad=True)
            optimiser = torch.optim.Adam([theta], lr=cfg.learning_rate)
            reference, stale = np.full(N_ROTATIONS, np.inf), 0
            for _ in range(cfg.steps):
                optimiser.zero_grad()
                p = torch_state_probabilities(phi, theta, entangler=self.entangler)
                # Eq. B per rotation. The rotations share no parameter and Adam works
                # element by element, so summing them trains four separate circuits.
                loss = 1 - (p[..., zero2].sum(-1) + p[..., zero3].sum(-1)).mean(0) / 2
                values = loss.detach().numpy().copy()
                self.loss_history_.append(values.tolist())
                better = values < best_loss
                best_loss[better] = values[better]
                best[better] = theta.detach().numpy()[better]
                if cfg.early_stopping_patience is not None:
                    improved = values < reference - cfg.early_stopping_tol
                    reference[improved] = values[improved]
                    stale = 0 if improved.any() else stale + 1
                    if stale >= cfg.early_stopping_patience:
                        break
                loss.sum().backward()
                optimiser.step()
        self.weights_, self.final_loss_ = best, best_loss
        self.reference_distances_ = trash_distance(self._probabilities(x))
        return self

    def raw_distances(self, x: np.ndarray, *, shots: int | None = None, seed: int = 0):
        """Eq. C per view and rotation ``(N, 4)``: analytic, or a seeded shot simulation."""
        require_circuit_approval(allow_unapproved=self.allow_unapproved_circuit)
        if self.weights_ is None:
            raise RuntimeError("fit must be called before scoring")
        p = self._probabilities(x)
        if shots is None:
            return np.clip(trash_distance(p), 0.0, 1.0)
        return np.column_stack(
            [
                finite_shot_estimate(p[:, k], shots=shots, seed=derive_seed(seed, f"shots_{k}"))[0]
                for k in range(N_ROTATIONS)
            ]
        )

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Largest per-rotation percentile among fitting views, in [0, 1]."""
        raw = self.raw_distances(x, shots=self.shots, seed=self.seed_ or 0)
        return rotation_percentiles(np.clip(self.reference_distances_, 0.0, 1.0), raw)


__all__ = [
    "QuantumAutoencoder",
    "QuantumConfig",
    "QuantumEvaluationConfig",
    "QuantumTrainingConfig",
    "load_quantum_config",
]
