"""Circuit-independent parts of the provisional quantum anomaly pipeline.

All arrays of state probabilities use binary wire order 0, 1, 2, 3, where
the last two wires are the trash qubits. No variational topology is assumed.
"""

import numpy as np


def fixed_encoding(x):
    """Convert finite, standardised cues (..., 4) to fixed RY angles."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("expected finite cues with final dimension 4")
    return np.pi * np.tanh(x / 2)


def cue_rotations(angles):
    """Four cyclic left shifts in explicit k=0,1,2,3 order.

    Direction is a provisional mapping convention and must be kept identical
    during fitting and evaluation. Output shape is (..., 4 rotations, 4 wires).
    """
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim < 1 or angles.shape[-1] != 4 or not np.isfinite(angles).all():
        raise ValueError("expected finite angles with final dimension 4")
    return np.stack([np.roll(angles, -k, axis=-1) for k in range(4)], axis=-2)


def _probabilities(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 16 or not np.isfinite(p).all():
        raise ValueError("expected finite state probabilities with final dimension 16")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=-1), 1, atol=1e-8, rtol=0):
        raise ValueError("probabilities must be in [0,1] and sum to one")
    return p


def trash_loss(probabilities):
    """Equation B averaged over the supplied fitting-view distribution."""
    p = _probabilities(probabilities).reshape(-1, 16)
    if not len(p):
        raise ValueError("at least one fitting view is required")
    indices = np.arange(16)
    p_wire2_zero = p[:, (indices & 2) == 0].sum(axis=1)
    p_wire3_zero = p[:, (indices & 1) == 0].sum(axis=1)
    return float(1 - (p_wire2_zero + p_wire3_zero).mean() / 2)


def trash_distance(probabilities):
    """Equation C: 1 minus probability that both trash wires measure zero."""
    p = _probabilities(probabilities)
    return 1 - p[..., ::4].sum(axis=-1)


def rotation_percentiles(reference_distances, distances):
    """Strict empirical per-rotation percentiles, then maximum across rotations."""
    ref = np.asarray(reference_distances, dtype=np.float64)
    values = np.asarray(distances, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[1] != 4 or len(ref) == 0:
        raise ValueError("reference must have shape (N,4), N > 0")
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("distances must have shape (N,4)")
    if not np.isfinite(ref).all() or not np.isfinite(values).all():
        raise ValueError("distances must be finite")
    if ((ref < 0) | (ref > 1)).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("quantum distances must be in [0,1]")
    p = np.column_stack(
        [
            np.searchsorted(np.sort(ref[:, k]), values[:, k], side="left") / len(ref)
            for k in range(4)
        ]
    )
    return p.max(axis=1)


def finite_shot_estimate(probabilities, *, shots, seed):
    """Seeded multinomial sampling of measured distributions, not hardware data.

    Returns per-view estimated Eq. C distances and their binomial standard
    errors, conditional on the supplied analytic probabilities.
    """
    p = _probabilities(probabilities)
    if p.ndim != 2 or not len(p):
        raise ValueError("expected nonempty probabilities with shape (N,16)")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    rng = np.random.default_rng(seed)
    counts = np.stack([rng.multinomial(shots, row / row.sum()) for row in p])
    d = 1 - counts[:, ::4].sum(axis=1) / shots
    se = np.sqrt(d * (1 - d) / shots)
    return d, se
