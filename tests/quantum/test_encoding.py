"""Unit tests for fixed cue encoding, trash loss, and parameter bookkeeping (P4-T02)."""

from __future__ import annotations

import numpy as np
import pytest

from treescreen.quantum.encoding import (
    TOTAL_TRAINABLE_PARAMS,
    TRASH_WIRES,
    encode_cues,
    get_parameter_bookkeeping,
    trash_distance,
    trash_loss,
)


def test_encode_cues_fixed_formula_and_dimensions():
    x1d = np.array([0.0, 2.0, -2.0, 4.0])
    phi1d = encode_cues(x1d)
    assert phi1d.shape == (4,)
    assert phi1d.dtype == np.float64
    np.testing.assert_allclose(phi1d, np.pi * np.tanh(x1d / 2.0))
    assert phi1d[0] == 0.0
    assert np.all(np.abs(phi1d) < np.pi)

    x2d = np.array([[0.5, -1.0, 1.5, -3.0], [1.0, 1.0, 1.0, 1.0]])
    phi2d = encode_cues(x2d)
    assert phi2d.shape == (2, 4)
    np.testing.assert_allclose(phi2d, np.pi * np.tanh(x2d / 2.0))
    # Deterministic across calls with zero trainable parameters
    np.testing.assert_array_equal(phi2d, encode_cues(x2d))


@pytest.mark.parametrize(
    "bad_input",
    [
        np.array([1.0, 2.0, 3.0]),  # wrong cue count
        np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]),  # 5 cues
        np.array([1.0, np.nan, 0.0, 0.0]),  # NaN
        np.array([1.0, np.inf, 0.0, 0.0]),  # +inf
        np.array([1.0, -np.inf, 0.0, 0.0]),  # -inf
    ],
)
def test_encode_cues_rejects_invalid_inputs(bad_input: np.ndarray):
    with pytest.raises(ValueError):
        encode_cues(bad_input)


def test_trash_loss_and_distance_equations():
    # Basis order: |w0 w1 w2 w3>, trash wires are (2, 3) -> bit 2 (w2) and bit 1 (w3).
    p = np.zeros((4, 16), dtype=np.float64)
    p[0, 0b0000] = 1.0  # w2=0, w3=0 -> dist=0, loss term=0
    p[1, 0b0010] = 1.0  # w2=1, w3=0 -> dist=1, loss term=0.5
    p[2, 0b0001] = 1.0  # w2=0, w3=1 -> dist=1, loss term=0.5
    p[3, 0b0011] = 1.0  # w2=1, w3=1 -> dist=1, loss term=1.0

    np.testing.assert_allclose(trash_distance(p), [0.0, 1.0, 1.0, 1.0])
    assert trash_loss(p) == pytest.approx(0.5)

    # Known non-degenerate probability distribution
    p_mix = np.zeros((1, 16), dtype=np.float64)
    p_mix[0, 0b0000] = 0.6
    p_mix[0, 0b0100] = 0.1  # w2=0, w3=0 as well (w1=1)
    p_mix[0, 0b0010] = 0.2  # w2=1, w3=0
    p_mix[0, 0b0011] = 0.1  # w2=1, w3=1
    # Pr(w2=0) = 0.7, Pr(w3=0) = 0.9 -> Eq B = 1 - (0.7 + 0.9)/2 = 0.2
    assert trash_loss(p_mix) == pytest.approx(0.2)
    # Pr(w2w3=00) = 0.7 -> Eq C = 1 - 0.7 = 0.3
    np.testing.assert_allclose(trash_distance(p_mix), [0.3])


def test_trash_loss_rejects_invalid_probabilities():
    bad_sum = np.zeros((1, 16))
    bad_sum[0, 0] = 0.5
    with pytest.raises(ValueError):
        trash_loss(bad_sum)

    neg = np.zeros((1, 16))
    neg[0, 0] = 1.1
    neg[0, 1] = -0.1
    with pytest.raises(ValueError):
        trash_distance(neg)


def test_parameter_bookkeeping_counts():
    bk = get_parameter_bookkeeping()
    assert bk.n_qubits == 4
    assert bk.n_rotations == 4
    assert bk.n_layers == 2
    assert bk.n_params_per_rotation == 8
    assert bk.total_trainable_params == TOTAL_TRAINABLE_PARAMS == 32
    assert bk.n_fixed_encoding_angles == 4
    assert bk.trash_wires == TRASH_WIRES == (2, 3)
    assert bk.training_shots is None
    assert bk.primary_eval_shots == 10_000
    assert bk.sensitivity_shots == (1_000, 5_000)
    d = bk.as_dict()
    assert d["total_trainable_params"] == 32
    assert d["trash_wires"] == [2, 3]
