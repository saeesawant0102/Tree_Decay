"""Optional simulated-noise hook for robustness checks (P4-T08 / DR-56).

This module implements generic simulated noise channels on PennyLane
``default.mixed`` ONLY when explicitly enabled. It never fabricates hardware
calibration profiles and never presents simulated noise as quantum hardware.
Ideal analytic simulation on ``default.qubit`` remains the default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pennylane as qml

from treescreen.anomaly.quantum_control import control_distance

NoiseChannel = Literal["depolarizing", "bit_flip", "phase_flip", "amplitude_damping"]
SUPPORTED_NOISE_CHANNELS: tuple[str, ...] = (
    "depolarizing",
    "bit_flip",
    "phase_flip",
    "amplitude_damping",
)


@dataclass(frozen=True)
class SimulatedNoiseConfig:
    """Configuration for optional generic simulated-noise robustness experiments."""

    enabled: bool = False
    channel: NoiseChannel = "depolarizing"
    strength: float = 0.0
    simulator_device: str = "default.mixed"

    def __post_init__(self) -> None:
        if self.channel not in SUPPORTED_NOISE_CHANNELS:
            raise ValueError(
                f"unsupported noise channel {self.channel!r}; "
                f"expected one of {SUPPORTED_NOISE_CHANNELS}"
            )
        if not np.isfinite(self.strength) or self.strength < 0.0 or self.strength > 1.0:
            raise ValueError(f"noise strength must lie in [0, 1], got {self.strength}")
        if self.enabled and self.simulator_device != "default.mixed":
            raise ValueError("enabled simulated noise requires PennyLane 'default.mixed'")


def apply_noise_to_wire(channel: NoiseChannel, strength: float, wire: int) -> None:
    """Apply a single-qubit PennyLane generic noise channel to ``wire``."""
    if strength == 0.0:
        return
    if channel == "depolarizing":
        qml.DepolarizingChannel(strength, wires=wire)
    elif channel == "bit_flip":
        qml.BitFlip(strength, wires=wire)
    elif channel == "phase_flip":
        qml.PhaseFlip(strength, wires=wire)
    elif channel == "amplitude_damping":
        qml.AmplitudeDamping(strength, wires=wire)
    else:
        raise ValueError(f"unsupported noise channel: {channel!r}")


def evaluate_control_with_optional_noise(
    phi: np.ndarray,
    mu: np.ndarray,
    *,
    noise_config: SimulatedNoiseConfig | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate the unentangled 4-qubit control with optional generic simulated noise.

    When ``noise_config`` is ``None`` or ``enabled=False``, executes the ideal
    ``default.qubit`` circuit unchanged. When enabled, runs generic single-qubit
    simulated channels on ``default.mixed`` and flags outputs explicitly as
    simulated generic noise (not hardware calibration data).
    """
    cfg = noise_config or SimulatedNoiseConfig(enabled=False)
    if not cfg.enabled:
        distances = control_distance(phi, mu, shots=shots, seed=seed)
        return {
            "distances": distances,
            "noise_applied": False,
            "is_hardware_noise": False,
            "device": "default.qubit",
            "channel": None,
            "strength": 0.0,
            "shots": shots,
            "seed": int(seed),
            "mode": "analytic" if shots is None else "finite_shot",
        }

    phi_arr = np.asarray(phi, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    if phi_arr.ndim != 2 or phi_arr.shape[1] != 4 or mu_arr.shape != (4,):
        raise ValueError("expected phi (N, 4) and mu (4,)")
    if not np.isfinite(phi_arr).all() or not np.isfinite(mu_arr).all():
        raise ValueError("angles must be finite")
    if shots is not None and (isinstance(shots, bool) or not isinstance(shots, int) or shots < 1):
        raise ValueError("shots must be a positive integer or None")

    dev = qml.device("default.mixed", wires=4, seed=seed)

    @qml.qnode(dev)
    def noisy_circuit(angles):
        for wire in range(4):
            qml.RY(angles[wire], wires=wire)
            apply_noise_to_wire(cfg.channel, cfg.strength, wire)
            qml.RY(-mu_arr[wire], wires=wire)
            apply_noise_to_wire(cfg.channel, cfg.strength, wire)
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(4))

    runner = noisy_circuit if shots is None else qml.set_shots(noisy_circuit, shots=shots)
    distances = np.asarray([np.mean((1.0 - np.asarray(runner(row))) / 2.0) for row in phi_arr])
    return {
        "distances": distances,
        "noise_applied": True,
        "is_hardware_noise": False,
        "provenance_note": "SIMULATED_GENERIC_NOISE_NOT_HARDWARE",
        "device": "default.mixed",
        "channel": cfg.channel,
        "strength": float(cfg.strength),
        "shots": shots,
        "seed": int(seed),
        "mode": "analytic_simulated_noise" if shots is None else "finite_shot_simulated_noise",
    }


__all__ = [
    "SUPPORTED_NOISE_CHANNELS",
    "NoiseChannel",
    "SimulatedNoiseConfig",
    "apply_noise_to_wire",
    "evaluate_control_with_optional_noise",
]
