import numpy as np
import pytest

from treescreen.anomaly.quantum_math import (
    cue_rotations,
    finite_shot_estimate,
    fixed_encoding,
    rotation_percentiles,
    trash_distance,
    trash_loss,
)


def test_fixed_angles_and_rotations_are_explicit():
    x = np.array([[0.0, 1.0, 2.0, 3.0]])
    angles = fixed_encoding(x)
    rotations = cue_rotations(angles)
    assert rotations.shape == (1, 4, 4)
    np.testing.assert_array_equal(rotations[0, 1], angles[0, [1, 2, 3, 0]])
    assert angles[0, 0] == 0
    assert np.all(np.abs(angles) < np.pi)


def test_loss_and_fidelity_use_last_two_wires():
    p = np.zeros((3, 16))
    p[0, 0] = 1  # both trash zero
    p[1, 1] = 1  # last wire one
    p[2, 3] = 1  # both trash one
    np.testing.assert_allclose(trash_distance(p), [0, 1, 1])
    assert trash_loss(p) == pytest.approx(0.5)
    p[0, 0] = 0.5
    with pytest.raises(ValueError):
        trash_distance(p)


def test_rotation_percentiles_are_strict_and_take_max():
    ref = np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.5, 0.8]])
    x = np.array([[0.1, 0.2, 0.4, 0.8], [0.3, 0.1, 0.1, 0.1]])
    np.testing.assert_array_equal(rotation_percentiles(ref, x), [0.5, 1.0])


def test_shots_deterministic_and_converge_on_simple_distribution():
    p = np.zeros((1, 16))
    p[0, 0], p[0, 1] = 0.7, 0.3
    d, se = finite_shot_estimate(p, shots=10000, seed=11)
    d2, se2 = finite_shot_estimate(p, shots=10000, seed=11)
    np.testing.assert_array_equal(d, d2)
    np.testing.assert_array_equal(se, se2)
    assert d[0] == pytest.approx(0.3, abs=0.03)
    assert 0 < se[0] < 0.01
