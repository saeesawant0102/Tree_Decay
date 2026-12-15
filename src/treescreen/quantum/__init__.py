"""Quantum anomaly detection track (PennyLane default.qubit).

NOTE: The four-qubit QAE variational circuit (``circuit.py`` / ``qae.py``) is
**BLOCKED BY DESIGN APPROVAL (DR-31)** until ``docs/design/qae_circuit_spec.md``
is approved by the project lead. Fixed encoding, cyclic rotations, Eq. B/C math,
parameter bookkeeping, unentangled circuit control, finite-shot evaluation, and
the optional simulated-noise hook are available independently.
"""

from treescreen.quantum.circuit import DR31_BLOCK_MESSAGE, is_circuit_approved
from treescreen.quantum.encoding import (
    N_LAYERS,
    N_PARAMS_PER_ROTATION,
    N_QUBITS,
    N_ROTATIONS,
    ROLL_DIRECTION,
    TOTAL_TRAINABLE_PARAMS,
    TRASH_WIRES,
    QuantumParameterBookkeeping,
    cue_rotations,
    cue_wire_mapping,
    encode_cues,
    fixed_encoding,
    generate_cue_rotations,
    get_parameter_bookkeeping,
    rotation_percentiles,
    trash_distance,
    trash_loss,
)
from treescreen.quantum.noise import (
    SUPPORTED_NOISE_CHANNELS,
    SimulatedNoiseConfig,
    evaluate_control_with_optional_noise,
)
from treescreen.quantum.qae import (
    QuantumAutoencoder,
    QuantumConfig,
    QuantumEvaluationConfig,
    QuantumTrainingConfig,
    load_quantum_config,
)
from treescreen.quantum.shots import (
    ALL_SHOT_CONFIGS,
    PRIMARY_SHOTS,
    SENSITIVITY_SHOTS,
    evaluate_rotations_finite_shots,
    shot_variability_study,
)
from treescreen.quantum.unentangled_circuit import (
    UnentangledCircuitDetector,
    compare_analytic_vs_closed_form,
    quantify_finite_shot_deviations,
)

__all__ = [
    "ALL_SHOT_CONFIGS",
    "DR31_BLOCK_MESSAGE",
    "N_LAYERS",
    "N_PARAMS_PER_ROTATION",
    "N_QUBITS",
    "N_ROTATIONS",
    "PRIMARY_SHOTS",
    "ROLL_DIRECTION",
    "SENSITIVITY_SHOTS",
    "SUPPORTED_NOISE_CHANNELS",
    "TOTAL_TRAINABLE_PARAMS",
    "TRASH_WIRES",
    "QuantumAutoencoder",
    "QuantumConfig",
    "QuantumEvaluationConfig",
    "QuantumParameterBookkeeping",
    "QuantumTrainingConfig",
    "SimulatedNoiseConfig",
    "UnentangledCircuitDetector",
    "compare_analytic_vs_closed_form",
    "cue_rotations",
    "cue_wire_mapping",
    "encode_cues",
    "evaluate_control_with_optional_noise",
    "evaluate_rotations_finite_shots",
    "fixed_encoding",
    "generate_cue_rotations",
    "get_parameter_bookkeeping",
    "is_circuit_approved",
    "load_quantum_config",
    "quantify_finite_shot_deviations",
    "rotation_percentiles",
    "shot_variability_study",
    "trash_distance",
    "trash_loss",
]
