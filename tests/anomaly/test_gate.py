import pytest
import torch

from treescreen.anomaly.gate import DynamicGate, build_gated_inputs


def test_identity_and_masked_nan():
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4]])
    q = torch.tensor([[[0.5] * 4, [float("nan")] * 4]])
    rho = torch.tensor([[0.4, float("nan")]])
    mask = torch.tensor([[True, False]])
    z, g = DynamicGate()(x, rho, q, mask)
    torch.testing.assert_close(z[0, 0], x[0, 0])
    assert torch.equal(z[0, 1], torch.zeros(4))
    assert torch.equal(g, torch.ones_like(g))


def test_gate_scores_gradients_and_identity_mask():
    x = torch.ones((1, 2, 4), requires_grad=True)
    q = torch.full((1, 2, 4), 0.5)
    rho = torch.tensor([[0.3, 0.8]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    gate = DynamicGate()
    with torch.no_grad():
        gate.gamma.fill_(0.5)
    z, g = build_gated_inputs("mahalanobis", x, q, mask, gate=gate, scores={"mahalanobis": rho})
    z.sum().backward()
    assert rho.grad[0, 0] > 0 and rho.grad[0, 1] == 0
    assert ((g > 0) & (g < 2)).all()
    identity, _ = build_gated_inputs("none", x, q, mask)
    assert torch.equal(identity[0, 1], torch.zeros(4))
    with pytest.raises(ValueError):
        build_gated_inputs("quantum_ae", x, q, mask, gate=gate, scores={})
