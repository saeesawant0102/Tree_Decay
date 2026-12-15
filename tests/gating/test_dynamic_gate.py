"""Unit tests for DynamicGate and Contract C4 tensor requirements (P4-T07)."""

from __future__ import annotations

import pytest
import torch

from treescreen.gating.gate import DynamicGate, create_dynamic_gate, load_gate_config


def test_gate_config_loading_and_identity_init():
    cfg = load_gate_config("configs/gate.yaml")
    assert cfg.n_cues == 4
    assert cfg.learn_gamma is True
    assert cfg.learn_delta is True
    assert cfg.init_gamma == 0.0
    assert cfg.init_delta == 0.0
    assert cfg.detach_rho is False
    assert cfg.standardize_before_gating is True

    gate = create_dynamic_gate(cfg)
    assert isinstance(gate, DynamicGate)
    assert gate.gamma.requires_grad is True
    assert gate.delta.requires_grad is True

    x = torch.randn((2, 6, 4), dtype=torch.float32)
    rho = torch.rand((2, 6), dtype=torch.float32)
    q = torch.rand((2, 6, 4), dtype=torch.float32)
    mask = torch.ones((2, 6), dtype=torch.bool)
    z, g = gate(x, rho, q, mask)
    assert z.shape == (2, 6, 4)
    assert g.shape == (2, 6, 4)
    assert z.dtype == torch.float32
    torch.testing.assert_close(g, torch.ones_like(g))
    torch.testing.assert_close(z, x)


def test_gate_range_and_masked_views_zero():
    gate = DynamicGate()
    with torch.no_grad():
        gate.gamma.copy_(torch.tensor([1.5, -1.0, 0.8, -0.4]))
        gate.delta.copy_(torch.tensor([0.6, 1.2, -0.5, 0.9]))

    x = torch.tensor(
        [
            [[1.0, -2.0, 0.5, 3.0], [float("nan")] * 4],
            [[0.2, 0.4, -0.6, 0.8], [float("nan")] * 4],
        ],
        dtype=torch.float32,
    )
    rho = torch.tensor([[0.9, float("nan")], [0.2, float("nan")]], dtype=torch.float32)
    q = torch.tensor(
        [
            [[0.8, 0.3, 1.0, 0.0], [float("nan")] * 4],
            [[0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[True, False], [True, False]], dtype=torch.bool)

    z, g = gate(x, rho, q, mask)
    assert ((g > 0.0) & (g < 2.0)).all()
    assert torch.equal(z[:, 1, :], torch.zeros((2, 4), dtype=torch.float32))
    torch.testing.assert_close(z[:, 0, :], x[:, 0, :] * g[:, 0, :])


def test_gate_rejects_bad_shapes_and_out_of_range_inputs():
    gate = DynamicGate()
    x = torch.ones((1, 2, 4), dtype=torch.float32)
    q = torch.full((1, 2, 4), 0.5, dtype=torch.float32)
    rho = torch.full((1, 2), 0.5, dtype=torch.float32)
    mask = torch.ones((1, 2), dtype=torch.bool)

    with pytest.raises(ValueError):
        gate(x, rho[:, :1], q, mask)
    with pytest.raises(ValueError):
        gate(x, torch.tensor([[1.2, 0.5]]), q, mask)
    with pytest.raises(ValueError):
        gate(x, rho, torch.full((1, 2, 4), -0.1), mask)
    with pytest.raises(ValueError):
        gate(x, rho, q, mask.to(torch.int64))


def test_gate_gradient_flow_for_gamma_delta_and_rho():
    gate = DynamicGate()
    with torch.no_grad():
        gate.gamma.fill_(0.5)
        gate.delta.fill_(0.25)

    x = torch.ones((1, 2, 4), requires_grad=True)
    rho = torch.tensor([[0.4, 0.9]], requires_grad=True)
    q = torch.full((1, 2, 4), 0.6)
    mask = torch.tensor([[True, False]])

    z, _ = gate(x, rho, q, mask)
    z.sum().backward()
    assert gate.gamma.grad is not None and (gate.gamma.grad > 0).all()
    assert gate.delta.grad is not None and (gate.delta.grad > 0).all()
    assert rho.grad is not None and rho.grad[0, 0] > 0 and rho.grad[0, 1] == 0


@pytest.mark.gpu
def test_gate_cpu_cuda_agreement():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; skipping GPU agreement test")
    gate_cpu = DynamicGate()
    with torch.no_grad():
        gate_cpu.gamma.copy_(torch.tensor([0.3, -0.4, 0.5, -0.2]))
        gate_cpu.delta.copy_(torch.tensor([0.2, 0.1, -0.3, 0.4]))
    gate_gpu = DynamicGate().to("cuda")
    gate_gpu.load_state_dict(gate_cpu.state_dict())

    x = torch.randn((3, 6, 4), dtype=torch.float32)
    rho = torch.rand((3, 6), dtype=torch.float32)
    q = torch.rand((3, 6, 4), dtype=torch.float32)
    mask = torch.ones((3, 6), dtype=torch.bool)
    z_cpu, g_cpu = gate_cpu(x, rho, q, mask)
    z_gpu, g_gpu = gate_gpu(x.to("cuda"), rho.to("cuda"), q.to("cuda"), mask.to("cuda"))
    torch.testing.assert_close(z_cpu, z_gpu.cpu(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_cpu, g_gpu.cpu(), atol=1e-6, rtol=1e-6)
