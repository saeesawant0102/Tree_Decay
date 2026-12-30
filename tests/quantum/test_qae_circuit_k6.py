"""K6 checks of the proposed QAE circuit (synthetic; DR-31 not approved)."""

import numpy as np
import pytest
import torch

from treescreen.anomaly.sound import SoundViewSet
from treescreen.quantum.circuit import (
    DEFAULT_ENTANGLER,
    ENTANGLERS,
    qae_state_probabilities,
    torch_state_probabilities,
)
from treescreen.quantum.encoding import cue_rotations, encode_cues, trash_distance, trash_loss
from treescreen.quantum.qae import QuantumAutoencoder, QuantumConfig, QuantumTrainingConfig

pytestmark = [pytest.mark.synthetic, pytest.mark.quantum]
OK = {"allow_unapproved": True}


def _qae(**kwargs):
    cfg = QuantumConfig(training=QuantumTrainingConfig(steps=60))
    return QuantumAutoencoder(config=cfg, allow_unapproved_circuit=True, **kwargs)


def _sound(n=80, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, 4)) * [1, 2, 0.5, 3] + [0, 5, 1, -2]
    return SoundViewSet(x[: n - 20], x[n - 20 :], ("a",), ("b",))


@pytest.mark.parametrize("entangler", sorted(ENTANGLERS))
def test_fast_simulation_equals_the_pennylane_reference(entangler):
    rng = np.random.default_rng(1)
    phi, theta = rng.uniform(-3, 3, (3, 4, 4)), rng.normal(size=(4, 2, 4))
    reference = qae_state_probabilities(phi, theta, entangler=entangler, **OK)
    fast = torch_state_probabilities(
        torch.tensor(phi), torch.tensor(theta), entangler=entangler
    ).numpy()
    np.testing.assert_allclose(fast, reference, atol=1e-12)
    np.testing.assert_allclose(reference.sum(axis=-1), 1, atol=1e-12)


@pytest.mark.parametrize(
    ("entangler", "effective"), [("ring", 8), ("chain", 8), ("reverse_chain", 5), ("star", 8)]
)
def test_number_of_angles_that_affect_the_score(entangler, effective):
    phi = torch.tensor(np.random.default_rng(2).uniform(-3, 3, (60, 4, 4)))
    theta = torch.tensor(np.random.default_rng(3).normal(size=(4, 2, 4)))

    def fidelity(weights):
        p = torch_state_probabilities(phi, weights, entangler=entangler)
        return p[:, 0, ::4].sum(-1)

    jacobian = torch.autograd.functional.jacobian(fidelity, theta)
    rank = np.linalg.matrix_rank(jacobian[:, 0].reshape(60, 8).numpy(), tol=1e-9)
    assert rank == effective
    assert torch.count_nonzero(jacobian[:, 1:]) == 0  # rotations are independent
    assert DEFAULT_ENTANGLER == "star"


def test_training_lowers_equation_b_and_repeats_exactly():
    data = _sound()
    a, b = _qae().fit(data, seed=5), _qae().fit(data, seed=5)
    np.testing.assert_array_equal(a.weights_, b.weights_)
    assert a.weights_.size == a.n_trainable_params == 32
    assert (a.final_loss_ < np.array(a.loss_history_[0]) - 1e-3).all()
    z = (data.fit_views - a.mean_) / a.scale_
    p = qae_state_probabilities(cue_rotations(encode_cues(z)), a.weights_, **OK)
    recomputed = [trash_loss(p[:, k]) for k in range(4)]
    np.testing.assert_allclose(recomputed, a.final_loss_, atol=1e-9)
    np.testing.assert_allclose(trash_distance(p), a.reference_distances_, atol=1e-9)


def test_distance_is_a_percentile():
    data = _sound()
    distance = _qae().fit(data, seed=1).distance(data.heldback_views)
    assert ((distance >= 0) & (distance <= 1)).all()


@pytest.mark.parametrize(
    ("entangler", "trash"), [("ring", 0), ("chain", 0), ("reverse_chain", 3), ("star", 3)]
)
def test_where_each_layout_sends_the_all_abnormal_state(entangler, trash):
    """With zero angles, |1111> must not end with trash wires 00 (index % 4 == 0)."""
    phi = torch.full((1, 4, 4), np.pi, dtype=torch.float64)
    p = torch_state_probabilities(phi, torch.zeros(4, 2, 4, dtype=phi.dtype), entangler=entangler)
    assert set((p[0].argmax(dim=-1) % 4).tolist()) == {trash}


def test_proposed_layout_flags_views_with_several_abnormal_cues():
    """Regression test for the ring/chain blind spot, in both directions."""
    data = _sound(200)
    qae = _qae().fit(data, seed=1)
    base = qae.distance(data.heldback_views).mean()
    for sign in (-1, 1):
        for cues in ([0, 1, 2, 3], [0, 3], [0, 1, 3]):
            shifted = data.heldback_views.copy()
            shifted[:, cues] += sign * 3 * qae.scale_[cues]
            assert qae.distance(shifted).mean() > base + 0.2


def test_finite_shots_converge_to_the_analytic_distance():
    data = _sound()
    qae = _qae().fit(data, seed=1)
    exact = qae.raw_distances(data.heldback_views)
    few = qae.raw_distances(data.heldback_views, shots=1_000, seed=3)
    many = qae.raw_distances(data.heldback_views, shots=100_000, seed=3)
    assert np.abs(many - exact).max() < np.abs(few - exact).max() < 0.1
    assert np.abs(many - exact).max() < 0.01


def test_invalid_inputs_fail():
    qae = _qae()
    with pytest.raises(RuntimeError, match="fit"):
        qae.distance(np.zeros((1, 4)))
    with pytest.raises(ValueError, match="variance"):
        qae.fit(SoundViewSet(np.ones((5, 4)), np.ones((2, 4)), (), ()))
    with pytest.raises(ValueError, match="entangler"):
        QuantumAutoencoder(entangler="unknown")
