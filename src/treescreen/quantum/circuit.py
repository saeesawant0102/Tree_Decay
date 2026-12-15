"""Four-qubit QAE circuit interface stub (BLOCKED BY DESIGN APPROVAL: DR-31).

The proposed gate layout, rotation axes, and CNOT connectivity are specified in
``docs/design/qae_circuit_spec.md`` for project-lead review. Per DR-31, no final
variational circuit implementation may exist here until DR-31 is explicitly approved.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DR31_BLOCK_MESSAGE: str = "BLOCKED BY DESIGN APPROVAL: DR-31"


def is_circuit_approved() -> bool:
    """Return False while DR-31 remains pending design approval."""
    return False


def build_qae_qnode(*, shots: int | None = None, seed: int = 0, device_name: str = "default.qubit"):
    """Stub for the approved four-qubit QAE PennyLane QNode (DR-31)."""
    del shots, seed, device_name
    raise NotImplementedError(DR31_BLOCK_MESSAGE)


def qae_state_probabilities(
    angles: np.ndarray,
    weights: np.ndarray,
    *,
    shots: int | None = None,
    seed: int = 0,
    device_name: str = "default.qubit",
) -> np.ndarray:
    """Stub for computing 16-state output probabilities under the approved QAE circuit."""
    del angles, weights, shots, seed, device_name
    raise NotImplementedError(DR31_BLOCK_MESSAGE)


def run_qae_circuit(*args: Any, **kwargs: Any) -> Any:
    """Stub for QAE circuit execution until DR-31 is approved."""
    del args, kwargs
    raise NotImplementedError(DR31_BLOCK_MESSAGE)


__all__ = [
    "DR31_BLOCK_MESSAGE",
    "build_qae_qnode",
    "is_circuit_approved",
    "qae_state_probabilities",
    "run_qae_circuit",
]
