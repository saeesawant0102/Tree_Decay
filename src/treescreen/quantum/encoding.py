"""Fixed quantum encoding, cue-order rotations, Eq. B/C math, and parameter bookkeeping.

Reuses the single-source implementations in ``treescreen.anomaly.quantum_math`` so
Phase 3 and Phase 4 share identical encoding, cyclic left-shift rotations, and
trash-register equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from treescreen.anomaly.quantum_math import (
    cue_rotations,
    fixed_encoding,
    rotation_percentiles,
    trash_distance,
    trash_loss,
)
from treescreen.common.constants import CUE_ORDER, N_CUES

N_QUBITS: int = 4
N_ROTATIONS: int = 4
N_LAYERS: int = 2
N_PARAMS_PER_ROTATION: int = 8
TOTAL_TRAINABLE_PARAMS: int = N_ROTATIONS * N_PARAMS_PER_ROTATION  # 32
TRASH_WIRES: tuple[int, int] = (2, 3)  # 0-based PennyLane wires (qubits 3, 4 in 1-based notation)
ROLL_DIRECTION: str = "left"


def encode_cues(x: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
    """Encode finite standardised cues ``(..., 4)`` via ``phi = pi * tanh(x / 2)``.

    This encoding is strictly fixed (DR-04) with zero trainable parameters.
    Accepts either a single 4-cue vector ``(4,)`` or a batch ``(..., 4)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != N_CUES:
        raise ValueError(f"expected array with final dimension {N_CUES}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("input cues must be finite (no NaN or +/-inf)")
    return fixed_encoding(arr)


def generate_cue_rotations(angles: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
    """Generate all four cyclic left-shift cue-order permutations ``(..., 4, 4)``.

    For rotation ``k in {0, 1, 2, 3}``, ``np.roll(angles, -k, axis=-1)`` places
    ``angles[..., (w + k) % 4]`` onto wire ``w``.
    """
    return cue_rotations(angles)


def cue_wire_mapping() -> tuple[tuple[str, ...], ...]:
    """Return the exact ``(4 rotations, 4 wires)`` cue-name mapping for inspection."""
    return tuple(
        tuple(CUE_ORDER[(wire + k) % N_CUES] for wire in range(N_QUBITS))
        for k in range(N_ROTATIONS)
    )


@dataclass(frozen=True)
class QuantumParameterBookkeeping:
    """Immutable parameter-count and simulator bookkeeping for the 4-qubit QAE."""

    framework: str = "pennylane"
    device: str = "default.qubit"
    n_qubits: int = N_QUBITS
    n_rotations: int = N_ROTATIONS
    n_layers: int = N_LAYERS
    n_params_per_rotation: int = N_PARAMS_PER_ROTATION
    total_trainable_params: int = TOTAL_TRAINABLE_PARAMS
    n_fixed_encoding_angles: int = N_CUES
    trash_wires: tuple[int, int] = TRASH_WIRES
    cue_order: tuple[str, ...] = CUE_ORDER
    roll_direction: str = ROLL_DIRECTION
    training_shots: int | None = None
    primary_eval_shots: int = 10_000
    sensitivity_shots: tuple[int, int] = (1_000, 5_000)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary of parameter and simulator counts."""
        return {
            "framework": self.framework,
            "device": self.device,
            "n_qubits": self.n_qubits,
            "n_rotations": self.n_rotations,
            "n_layers": self.n_layers,
            "n_params_per_rotation": self.n_params_per_rotation,
            "total_trainable_params": self.total_trainable_params,
            "n_fixed_encoding_angles": self.n_fixed_encoding_angles,
            "trash_wires": list(self.trash_wires),
            "cue_order": list(self.cue_order),
            "roll_direction": self.roll_direction,
            "training_shots": self.training_shots,
            "primary_eval_shots": self.primary_eval_shots,
            "sensitivity_shots": list(self.sensitivity_shots),
        }


def get_parameter_bookkeeping(
    *,
    device: str = "default.qubit",
    training_shots: int | None = None,
    primary_eval_shots: int = 10_000,
    sensitivity_shots: tuple[int, int] = (1_000, 5_000),
) -> QuantumParameterBookkeeping:
    """Construct validated parameter-count and simulator bookkeeping."""
    bookkeeping = QuantumParameterBookkeeping(
        device=device,
        training_shots=training_shots,
        primary_eval_shots=primary_eval_shots,
        sensitivity_shots=sensitivity_shots,
    )
    if (
        bookkeeping.n_rotations * bookkeeping.n_params_per_rotation
        != bookkeeping.total_trainable_params
    ):
        raise ValueError("inconsistent trainable parameter bookkeeping")
    return bookkeeping


__all__ = [
    "N_LAYERS",
    "N_PARAMS_PER_ROTATION",
    "N_QUBITS",
    "N_ROTATIONS",
    "ROLL_DIRECTION",
    "TOTAL_TRAINABLE_PARAMS",
    "TRASH_WIRES",
    "QuantumParameterBookkeeping",
    "cue_rotations",
    "cue_wire_mapping",
    "encode_cues",
    "fixed_encoding",
    "generate_cue_rotations",
    "get_parameter_bookkeeping",
    "rotation_percentiles",
    "trash_distance",
    "trash_loss",
]
