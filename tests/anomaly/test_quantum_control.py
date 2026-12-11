import numpy as np

from treescreen.anomaly.quantum_control import control_distance


def test_analytic_control_matches_closed_form():
    rng = np.random.default_rng(88)
    phi = rng.uniform(-np.pi, np.pi, (5, 4))
    mu = rng.uniform(-np.pi, np.pi, 4)
    expected = (np.sin((phi - mu) / 2) ** 2).mean(axis=1)
    np.testing.assert_allclose(control_distance(phi, mu), expected, atol=1e-12)


def test_shot_mode_is_seeded_and_approximately_analytic():
    phi = np.array([[0.3, -0.7, 1.2, -1.6]])
    mu = np.array([0.1, 0.2, -0.1, 0.4])
    exact = control_distance(phi, mu)
    sampled = control_distance(phi, mu, shots=10000, seed=44)
    np.testing.assert_array_equal(sampled, control_distance(phi, mu, shots=10000, seed=44))
    np.testing.assert_allclose(sampled, exact, atol=0.03)
