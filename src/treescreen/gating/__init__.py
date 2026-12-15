"""Dynamic reliability gating package (Contract C4)."""

from treescreen.gating.gate import DynamicGate, GateConfig, create_dynamic_gate, load_gate_config
from treescreen.gating.gated_features import (
    DETECTOR_MODEL_MAP,
    MODEL_DETECTOR_MAP,
    build_gated_inputs,
    build_gated_inputs_for_model,
    gate_view_arrays,
    resolve_detector_name,
)

__all__ = [
    "DETECTOR_MODEL_MAP",
    "MODEL_DETECTOR_MAP",
    "DynamicGate",
    "GateConfig",
    "build_gated_inputs",
    "build_gated_inputs_for_model",
    "create_dynamic_gate",
    "gate_view_arrays",
    "load_gate_config",
    "resolve_detector_name",
]
