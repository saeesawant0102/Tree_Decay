"""Unit tests for M0-M4 gated-feature builders and ViewArrays wiring (P4-T07)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from treescreen.features.store import ViewArrays
from treescreen.gating.gate import DynamicGate
from treescreen.gating.gated_features import (
    DETECTOR_MODEL_MAP,
    MODEL_DETECTOR_MAP,
    build_gated_inputs_for_model,
    gate_view_arrays,
)


def test_m0_through_m4_mapping_and_identity():
    assert MODEL_DETECTOR_MAP == {
        "M0": "none",
        "M1": "mahalanobis",
        "M2": "classical_ae",
        "M3": "unentangled",
        "M4": "quantum_ae",
    }
    assert DETECTOR_MODEL_MAP["none"] == "M0"

    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4]], dtype=torch.float32)
    q = torch.tensor([[[0.5] * 4, [0.0] * 4]], dtype=torch.float32)
    mask = torch.tensor([[True, False]], dtype=torch.bool)

    z_m0, g_m0 = build_gated_inputs_for_model("M0", x, q, mask)
    z_none, g_none = build_gated_inputs_for_model("none", x, q, mask)
    torch.testing.assert_close(z_m0, z_none)
    torch.testing.assert_close(g_m0, g_none)
    torch.testing.assert_close(z_m0[0, 0], x[0, 0])
    assert torch.equal(z_m0[0, 1], torch.zeros(4))
    assert torch.equal(g_m0, torch.ones_like(g_m0))


def test_m1_through_m4_differ_only_by_rho_and_support_detach():
    gate = DynamicGate()
    with torch.no_grad():
        gate.gamma.fill_(0.4)
        gate.delta.fill_(0.2)

    x = torch.ones((1, 2, 4), dtype=torch.float32)
    q = torch.full((1, 2, 4), 0.5, dtype=torch.float32)
    mask = torch.ones((1, 2), dtype=torch.bool)

    for model_id, det_name in (
        ("M1", "mahalanobis"),
        ("M2", "classical_ae"),
        ("M3", "unentangled"),
        ("M4", "quantum_ae"),
    ):
        rho = torch.tensor([[0.25, 0.75]], dtype=torch.float32, requires_grad=True)
        z, g = build_gated_inputs_for_model(
            model_id,
            x,
            q,
            mask,
            gate=gate,
            scores={det_name: rho},
            detach_rho=True,
        )
        z.sum().backward()
        assert rho.grad is None
        assert ((g > 0) & (g < 2)).all()


def test_gate_view_arrays_bridge_for_contract_c2_to_c4():
    va = ViewArrays(
        tree_ids=["t0", "t1"],
        X=np.array(
            [
                [[0.1, 0.2, 1.0, -0.5], [np.nan, np.nan, np.nan, np.nan]],
                [[0.3, 0.4, -1.0, 0.5], [0.2, 0.1, 0.0, 0.1]],
            ],
            dtype=np.float32,
        ),
        mask=np.array([[True, False], [True, True]], dtype=bool),
        Q=np.array(
            [
                [[0.9, 0.8, 0.7, 0.6], [0.0, 0.0, 0.0, 0.0]],
                [[0.8, 0.9, 0.8, 0.7], [0.6, 0.7, 0.8, 0.9]],
            ],
            dtype=np.float32,
        ),
        azimuth=np.array([[0.0, 60.0], [0.0, 60.0]], dtype=np.float32),
        t=np.array([[0.01, 0.02], [0.0, -0.01]], dtype=np.float32),
    )
    gate = DynamicGate()
    rho = np.array([[0.2, np.nan], [0.4, 0.8]], dtype=np.float32)
    z, g = gate_view_arrays(va, model_or_detector="M2", gate=gate, rho=rho)
    assert z.shape == (2, 2, 4)
    assert g.shape == (2, 2, 4)
    assert torch.equal(z[0, 1], torch.zeros(4))
    with pytest.raises(ValueError):
        gate_view_arrays(va, model_or_detector="M1", gate=gate, rho=None)
