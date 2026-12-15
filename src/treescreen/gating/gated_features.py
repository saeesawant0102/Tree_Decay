"""M0-M4 gated-feature builders for Contract C4 (P4-T07).

Reuses ``treescreen.anomaly.gate.build_gated_inputs`` and provides explicit
M0-M4 model mapping plus integration with Phase 2 ``ViewArrays``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import torch

from treescreen.anomaly.gate import DynamicGate, build_gated_inputs
from treescreen.features.store import ViewArrays

DetectorName = Literal["none", "mahalanobis", "classical_ae", "unentangled", "quantum_ae"]
ModelId = Literal["M0", "M1", "M2", "M3", "M4"]

MODEL_DETECTOR_MAP: dict[str, DetectorName] = {
    "M0": "none",
    "M1": "mahalanobis",
    "M2": "classical_ae",
    "M3": "unentangled",
    "M4": "quantum_ae",
}
DETECTOR_MODEL_MAP: dict[DetectorName, str] = {v: k for k, v in MODEL_DETECTOR_MAP.items()}


def resolve_detector_name(model_or_detector: str) -> DetectorName:
    """Map ``M0``..``M4`` or a canonical detector name to a Contract C4 detector name."""
    if model_or_detector in MODEL_DETECTOR_MAP:
        return MODEL_DETECTOR_MAP[model_or_detector]
    if model_or_detector in DETECTOR_MODEL_MAP:
        return model_or_detector  # type: ignore[return-value]
    raise ValueError(
        f"unknown model/detector {model_or_detector!r}; expected one of "
        f"{tuple(MODEL_DETECTOR_MAP)} or {tuple(DETECTOR_MODEL_MAP)}"
    )


def build_gated_inputs_for_model(
    model_or_detector: str,
    x: torch.Tensor,
    q: torch.Tensor,
    mask: torch.Tensor,
    *,
    gate: DynamicGate | None = None,
    scores: Mapping[str, torch.Tensor] | None = None,
    detach_rho: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build gated features ``(z, g)`` for ``M0``..``M4`` or a canonical detector name.

    For ``M0`` (``"none"``), returns identity-gated features with masked views zeroed.
    For ``M1``..``M4``, delegates to ``build_gated_inputs`` using the fold-local
    ``rho`` tensor from ``scores[detector_name]``, optionally detaching ``rho``
    according to DR-53 configuration.
    """
    detector_name = resolve_detector_name(model_or_detector)
    if detector_name == "none":
        return build_gated_inputs("none", x, q, mask)

    if scores is None or detector_name not in scores:
        raise ValueError(f"fold-local score tensor required for detector {detector_name!r}")

    rho = scores[detector_name]
    effective_scores = dict(scores)
    if detach_rho:
        effective_scores[detector_name] = rho.detach()

    return build_gated_inputs(
        detector_name,
        x,
        q,
        mask,
        gate=gate,
        scores=effective_scores,
    )


def gate_view_arrays(
    view_arrays: ViewArrays,
    *,
    model_or_detector: str,
    gate: DynamicGate | None = None,
    rho: np.ndarray | torch.Tensor | None = None,
    detach_rho: bool = False,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Phase 2 ``ViewArrays`` and fold-local ``rho`` into gated ``(z, g)`` tensors.

    Parameters
    ----------
    view_arrays:
        Contract C2 ``ViewArrays(X, mask, Q, azimuth, t, tree_ids)``.
    model_or_detector:
        One of ``M0``..``M4`` or ``none``, ``mahalanobis``, ``classical_ae``,
        ``unentangled``, ``quantum_ae``.
    gate:
        ``DynamicGate`` module (required for M1-M4).
    rho:
        Array or tensor of shape ``(N, V)`` in ``[0, 1]`` for valid views
        (required for M1-M4).
    detach_rho:
        Whether to detach ``rho`` from the computational graph (DR-53).
    device:
        Target torch device (defaults to gate parameter device if provided, else CPU).
    """
    detector_name = resolve_detector_name(model_or_detector)
    target_device: torch.device
    if device is not None:
        target_device = torch.device(device)
    elif gate is not None:
        target_device = gate.gamma.device
    else:
        target_device = torch.device("cpu")

    x_t = torch.as_tensor(view_arrays.X, dtype=torch.float32, device=target_device)
    q_t = torch.as_tensor(view_arrays.Q, dtype=torch.float32, device=target_device)
    mask_t = torch.as_tensor(view_arrays.mask, dtype=torch.bool, device=target_device)

    if detector_name == "none":
        return build_gated_inputs_for_model("none", x_t, q_t, mask_t)

    if rho is None:
        raise ValueError(f"rho array/tensor of shape (N, V) is required for {detector_name!r}")
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=target_device)
    return build_gated_inputs_for_model(
        detector_name,
        x_t,
        q_t,
        mask_t,
        gate=gate,
        scores={detector_name: rho_t},
        detach_rho=detach_rho,
    )


__all__ = [
    "DETECTOR_MODEL_MAP",
    "MODEL_DETECTOR_MAP",
    "DetectorName",
    "ModelId",
    "build_gated_inputs",
    "build_gated_inputs_for_model",
    "gate_view_arrays",
    "resolve_detector_name",
]
