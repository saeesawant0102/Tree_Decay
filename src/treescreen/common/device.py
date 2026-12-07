"""CPU-first device selection with lazy PyTorch import and tested CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class DeviceResolution:
    """Resolved compute device information."""

    requested: Literal["auto", "cpu", "cuda"]
    resolved: Literal["cpu", "cuda"]
    torch_available: bool
    cuda_available: bool
    torch_device: Any | None = None
    reason: str = ""


def select_device(preference: Literal["auto", "cpu", "cuda"] = "auto") -> DeviceResolution:
    """Select compute device (`auto` | `cpu` | `cuda`) with automatic CPU fallback.

    Imports PyTorch lazily so data-pipeline modules do not require PyTorch.
    """
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device preference: {preference!r}")

    try:
        import torch
    except ImportError:
        return DeviceResolution(
            requested=preference,
            resolved="cpu",
            torch_available=False,
            cuda_available=False,
            torch_device=None,
            reason="PyTorch not installed; falling back to CPU.",
        )

    cuda_ok = bool(torch.cuda.is_available())
    if preference == "cpu":
        return DeviceResolution(
            requested=preference,
            resolved="cpu",
            torch_available=True,
            cuda_available=cuda_ok,
            torch_device=torch.device("cpu"),
            reason="CPU explicitly requested.",
        )

    if cuda_ok:
        return DeviceResolution(
            requested=preference,
            resolved="cuda",
            torch_available=True,
            cuda_available=True,
            torch_device=torch.device("cuda"),
            reason="CUDA available and selected.",
        )

    reason = (
        "CUDA requested but unavailable; falling back to CPU."
        if preference == "cuda"
        else "CUDA unavailable; using CPU."
    )
    return DeviceResolution(
        requested=preference,
        resolved="cpu",
        torch_available=True,
        cuda_available=False,
        torch_device=torch.device("cpu"),
        reason=reason,
    )
