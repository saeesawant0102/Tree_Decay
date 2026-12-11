"""Dynamic reliability gate; parameter choices are provisional under DR-53."""

import torch
from torch import nn


class DynamicGate(nn.Module):
    def __init__(self, n_cues: int = 4, learn_gamma: bool = True, learn_delta: bool = True):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(n_cues), requires_grad=learn_gamma)
        self.delta = nn.Parameter(torch.zeros(n_cues), requires_grad=learn_delta)

    def forward(self, x, rho, q, mask):
        if x.ndim != 3 or q.shape != x.shape or rho.shape != x.shape[:2] or mask.shape != rho.shape:
            raise ValueError("expected x/q (B,V,C) and rho/mask (B,V)")
        if x.shape[-1] != self.gamma.numel() or mask.dtype != torch.bool:
            raise ValueError("cue count or mask dtype invalid")
        valid = mask.unsqueeze(-1)
        if not torch.isfinite(x[mask]).all() or not torch.isfinite(q[mask]).all():
            raise ValueError("valid x and q must be finite")
        if not torch.isfinite(rho[mask]).all() or ((rho[mask] < 0) | (rho[mask] > 1)).any():
            raise ValueError("valid rho must be finite and in [0,1]")
        if ((q[mask] < 0) | (q[mask] > 1)).any():
            raise ValueError("valid q must be in [0,1]")
        safe_x = torch.where(valid, x, torch.zeros_like(x))
        safe_q = torch.where(valid, q, torch.zeros_like(q))
        safe_rho = torch.where(mask, rho, torch.zeros_like(rho))
        g = 1 + torch.tanh(self.gamma * safe_rho.unsqueeze(-1) + self.delta * safe_q)
        return safe_x * g, g


def build_gated_inputs(detector_name, x, q, mask, *, gate=None, scores=None):
    """Apply the specified detector score to the gate, or M0 identity.

    Scores must have already been produced by a detector fitted inside the
    appropriate CV fold. This function does not fit, cache or detach them.
    """
    valid_detectors = {"mahalanobis", "classical_ae", "unentangled", "quantum_ae"}
    if detector_name == "none":
        if x.ndim != 3 or mask.shape != x.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("expected x (B,V,C) and boolean mask (B,V)")
        if not torch.isfinite(x[mask]).all():
            raise ValueError("valid x must be finite")
        return torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x)), torch.ones_like(x)
    if detector_name not in valid_detectors:
        raise ValueError("unknown detector")
    if gate is None or scores is None or detector_name not in scores:
        raise ValueError("gate and matching fold-local scores are required")
    return gate(x, scores[detector_name], q, mask)
