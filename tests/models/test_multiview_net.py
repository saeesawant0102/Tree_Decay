"""Shape, masking and symmetry checks of the multi-view network."""

import pytest
import torch

from treescreen.models.multiview import MultiViewNet, weighted_bce

pytestmark = pytest.mark.synthetic


def _batch(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(n, 6, dtype=torch.bool)
    mask[1, 2] = False
    mask[2] = False  # a tree without any usable view
    return {
        "x": torch.randn(n, 6, 4, generator=g),
        "q": torch.rand(n, 6, 4, generator=g),
        "mask": mask,
        "t": torch.randn(n, 2, generator=g),
        "u": torch.randn(n, 3, generator=g),
        "rho": torch.rand(n, 6, generator=g),
    }


@pytest.mark.parametrize("model_id", ["M0", "M1", "M2", "M3", "M4"])
def test_logits_are_finite_and_attention_covers_usable_views_only(model_id):
    torch.manual_seed(0)
    net = MultiViewNet(model_id, 3).eval()
    b = _batch()
    out, info = net(**b, return_details=True)
    assert out.shape == (5,) and torch.isfinite(out).all()
    assert (info["alpha"][~b["mask"]] == 0).all()
    total = info["alpha"].sum(dim=1)
    torch.testing.assert_close(total, torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]))
    assert (info["z"][~b["mask"]] == 0).all()


def test_masked_view_values_and_nan_never_reach_the_output():
    torch.manual_seed(0)
    net = MultiViewNet("M2", 3).eval()
    b = _batch()
    reference = net(**b)
    b["x"][1, 2], b["rho"][1, 2] = float("nan"), float("nan")
    torch.testing.assert_close(net(**b), reference)
    net(**b).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_bearing_order_is_circular():
    """Rotating all six slots together must not change the score."""
    torch.manual_seed(0)
    net = MultiViewNet("M1", 3).eval()
    b = _batch()
    turned = {k: (v.roll(2, dims=1) if k in {"x", "q", "mask", "rho"} else v) for k, v in b.items()}
    torch.testing.assert_close(net(**turned), net(**b))


def test_gated_model_starts_exactly_at_m0_and_differs_only_by_the_gate():
    torch.manual_seed(3)
    m0 = MultiViewNet("M0", 3).eval()
    m2 = MultiViewNet("M2", 3).eval()
    missing = m2.load_state_dict(m0.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"gate.gamma", "gate.delta"}
    b = _batch()
    torch.testing.assert_close(m2(**b), m0(**b))
    with torch.no_grad():
        m2.gate.gamma.fill_(-1.0)
    assert not torch.allclose(m2(**b), m0(**b))


def test_gated_model_requires_rho():
    b = _batch()
    b["rho"] = None
    with pytest.raises(ValueError, match="rho"):
        MultiViewNet("M3", 3)(**b)


def test_weighted_bce_matches_equation_d():
    logits, y = torch.tensor([0.3, -1.2, 2.0]), torch.tensor([1.0, 0.0, 0.0])
    p = torch.sigmoid(logits)
    expected = -(2.0 * p[0].log() + 0.5 * (1 - p[1]).log() + 0.5 * (1 - p[2]).log()) / 3
    torch.testing.assert_close(weighted_bce(logits, y, w1=2.0, w0=0.5), expected)
