"""Unentangled four-qubit control, not the unspecified quantum autoencoder."""

import numpy as np
import pennylane as qml


def control_distance(phi: np.ndarray, mu: np.ndarray, *, shots: int | None = None, seed: int = 0):
    phi = np.asarray(phi, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    if phi.ndim != 2 or phi.shape[1] != 4 or mu.shape != (4,):
        raise ValueError("expected phi (N,4) and mu (4,)")
    if not np.isfinite(phi).all() or not np.isfinite(mu).all():
        raise ValueError("angles must be finite")
    if shots is not None and (isinstance(shots, bool) or not isinstance(shots, int) or shots < 1):
        raise ValueError("shots must be a positive integer or None")
    device = qml.device("default.qubit", wires=4, seed=seed)

    @qml.qnode(device)
    def circuit(angles):
        for wire in range(4):
            qml.RY(angles[wire], wires=wire)
            qml.RY(-mu[wire], wires=wire)
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(4))

    measure = circuit if shots is None else qml.set_shots(circuit, shots=shots)
    return np.asarray([np.mean((1 - np.asarray(measure(row))) / 2) for row in phi])
