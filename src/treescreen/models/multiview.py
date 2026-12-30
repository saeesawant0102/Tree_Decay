"""Network and loss of the multi-view model (MASTER §8.3, Eq. D; DR-07, DR-08, DR-09)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nnf

from treescreen.gating.gate import create_dynamic_gate
from treescreen.gating.gated_features import build_gated_inputs_for_model, resolve_detector_name

N_VIEW_CHANNELS = 7  # 4 gated cues + view mask + 2 tree-level lean components


class MultiViewNet(nn.Module):
    """Gate -> circular Conv1D -> shared view encoder -> attention -> fusion -> logit.

    M0-M4 share every layer. M0 has no gate; M1-M4 have the same gate and differ only in
    which detector produced ``rho``. A tree without a usable view gets a zero view summary,
    so its score rests on the covariates alone.
    """

    def __init__(
        self,
        model_id: str,
        n_covariates: int,
        *,
        conv_channels: int = 16,
        conv_kernel: int = 3,
        view_hidden: int = 32,
        attention_hidden: int = 16,
        mlp_hidden: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if conv_kernel % 2 != 1:
            raise ValueError("conv_kernel must be odd so every view keeps its slot")
        self.model_id = model_id
        self.detector = resolve_detector_name(model_id)
        self.gate = None if self.detector == "none" else create_dynamic_gate()
        self.conv = nn.Conv1d(
            N_VIEW_CHANNELS,
            conv_channels,
            conv_kernel,
            padding=conv_kernel // 2,
            padding_mode="circular",
        )
        self.encoder = nn.Linear(conv_channels, view_hidden)
        self.attention = nn.Sequential(
            nn.Linear(view_hidden, attention_hidden),
            nn.Tanh(),
            nn.Linear(attention_hidden, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.Linear(view_hidden + n_covariates, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, x, q, mask, t, u, rho=None, *, return_details: bool = False):
        """Return logits ``(B,)``. Shapes: x, q (B,6,4); mask, rho (B,6); t (B,2); u (B,D)."""
        if self.gate is None:
            z, g = build_gated_inputs_for_model("M0", x, q, mask)
        else:
            if rho is None:
                raise ValueError(f"{self.model_id} needs the detector percentiles rho")
            z, g = build_gated_inputs_for_model(
                self.model_id, x, q, mask, gate=self.gate, scores={self.detector: rho}
            )
        valid = mask.unsqueeze(-1).to(z.dtype)
        lean = t.unsqueeze(1).expand(-1, z.shape[1], -1)
        h = self.conv(torch.cat((z, valid, lean), dim=-1).transpose(1, 2)).transpose(1, 2)
        h = torch.relu(self.encoder(h))
        logits = self.attention(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        has_view = mask.any(dim=1, keepdim=True)
        # A row of -inf would give NaN; such trees get zero attention everywhere instead.
        logits = torch.where(has_view, logits, torch.zeros_like(logits))
        alpha = torch.softmax(logits, dim=1) * mask.to(z.dtype)
        pooled = (alpha.unsqueeze(-1) * h).sum(dim=1)
        out = self.head(torch.cat((pooled, u), dim=1)).squeeze(-1)
        return (out, {"alpha": alpha, "gate": g, "z": z}) if return_details else out


def weighted_bce(logits, y, *, w1: float, w0: float):
    """Eq. D with sampling probability p_i = 1 (CR-3: the sampling was not documented)."""
    loss = -(w1 * y * nnf.logsigmoid(logits) + w0 * (1 - y) * nnf.logsigmoid(-logits))
    return loss.mean()
