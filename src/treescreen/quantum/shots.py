"""Reproducible finite-shot evaluation and repeated-trial variability analysis (P4-T05 / DR-19).

Required shot configurations:
- Primary: 10,000 shots
- Sensitivity: 1,000 and 5,000 shots

Analytic and finite-shot outputs are always kept strictly separate. All
evaluations here are classical simulations, never quantum hardware results.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from treescreen.anomaly.quantum_math import finite_shot_estimate, trash_distance
from treescreen.common.seeds import derive_seed
from treescreen.quantum.encoding import N_ROTATIONS

PRIMARY_SHOTS: int = 10_000
SENSITIVITY_SHOTS: tuple[int, int] = (1_000, 5_000)
ALL_SHOT_CONFIGS: tuple[int, int, int] = (1_000, 5_000, 10_000)


def _validate_shots(shots: int) -> int:
    if isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0:
        raise ValueError(f"shots must be a positive integer, got {shots!r}")
    return shots


def _validate_rotation_probabilities(probabilities_per_rotation: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities_per_rotation, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (N_ROTATIONS, 16) or not len(p):
        raise ValueError(f"expected nonempty array of shape (N, {N_ROTATIONS}, 16), got {p.shape}")
    return p


def evaluate_rotations_finite_shots(
    probabilities_per_rotation: np.ndarray,
    *,
    shots: int = PRIMARY_SHOTS,
    seed: int = 12345,
) -> dict[str, Any]:
    """Estimate Eq. C distances with finite shots separately for all four rotations.

    Parameters
    ----------
    probabilities_per_rotation:
        Analytic 16-state probability array of shape ``(N, 4, 16)`` across the
        four cue-order rotations.
    shots:
        Number of measurement shots (e.g. 10,000 primary; 1,000 or 5,000 sensitivity).
    seed:
        Base RNG seed; per-rotation seeds are deterministically derived via
        ``treescreen.common.seeds.derive_seed``.
    """
    n_shots = _validate_shots(shots)
    p = _validate_rotation_probabilities(probabilities_per_rotation)

    n_views = p.shape[0]
    analytic_distances = np.zeros((n_views, N_ROTATIONS), dtype=np.float64)
    shot_distances = np.zeros((n_views, N_ROTATIONS), dtype=np.float64)
    standard_errors = np.zeros((n_views, N_ROTATIONS), dtype=np.float64)
    abs_errors = np.zeros((n_views, N_ROTATIONS), dtype=np.float64)
    per_rotation: list[dict[str, Any]] = []

    for k in range(N_ROTATIONS):
        rot_seed = derive_seed(seed, f"finite_shots_rot{k}_n{n_shots}")
        analytic_k = trash_distance(p[:, k, :])
        shot_k, se_k = finite_shot_estimate(p[:, k, :], shots=n_shots, seed=rot_seed)
        err_k = np.abs(shot_k - analytic_k)

        analytic_distances[:, k] = analytic_k
        shot_distances[:, k] = shot_k
        standard_errors[:, k] = se_k
        abs_errors[:, k] = err_k

        per_rotation.append(
            {
                "rotation": k,
                "shots": n_shots,
                "seed": int(seed),
                "rotation_seed": int(rot_seed),
                "mode": "finite_shot",
                "mae_vs_analytic": float(err_k.mean()),
                "max_abs_error_vs_analytic": float(err_k.max()),
                "mean_binomial_se": float(se_k.mean()),
            }
        )

    return {
        "mode": "finite_shot",
        "simulator": "default.qubit",
        "is_hardware_result": False,
        "shots": n_shots,
        "seed": int(seed),
        "n_views": int(n_views),
        "n_rotations": N_ROTATIONS,
        "analytic_distances": analytic_distances,
        "shot_distances": shot_distances,
        "standard_errors": standard_errors,
        "abs_errors": abs_errors,
        "overall_mae": float(abs_errors.mean()),
        "overall_max_abs_error": float(abs_errors.max()),
        "per_rotation": per_rotation,
    }


def shot_variability_study(
    probabilities_per_rotation: np.ndarray,
    *,
    shot_configs: tuple[int, ...] = ALL_SHOT_CONFIGS,
    n_trials: int = 20,
    base_seed: int = 12345,
) -> list[dict[str, Any]]:
    """Quantify sampling variability across repeated trials for each shot count."""
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2 to quantify variability")
    p = _validate_rotation_probabilities(probabilities_per_rotation)

    summaries: list[dict[str, Any]] = []
    for shots in shot_configs:
        n_shots = _validate_shots(shots)
        trial_estimates = []
        trial_abs_errors = []
        for t in range(n_trials):
            trial_seed = derive_seed(base_seed, f"trial_{t}_shots_{n_shots}")
            res = evaluate_rotations_finite_shots(p, shots=n_shots, seed=trial_seed)
            trial_estimates.append(res["shot_distances"])
            trial_abs_errors.append(res["abs_errors"])

        stacked = np.stack(trial_estimates, axis=0)  # (n_trials, N, 4)
        err_stacked = np.stack(trial_abs_errors, axis=0)
        trial_std = stacked.std(axis=0, ddof=1)  # (N, 4)
        summaries.append(
            {
                "mode": "finite_shot",
                "shots": n_shots,
                "n_trials": int(n_trials),
                "base_seed": int(base_seed),
                "mean_trial_std": float(trial_std.mean()),
                "per_rotation_mean_std": [
                    float(trial_std[:, k].mean()) for k in range(N_ROTATIONS)
                ],
                "mean_abs_error": float(err_stacked.mean()),
                "max_abs_error": float(err_stacked.max()),
            }
        )
    return summaries


__all__ = [
    "ALL_SHOT_CONFIGS",
    "PRIMARY_SHOTS",
    "SENSITIVITY_SHOTS",
    "evaluate_rotations_finite_shots",
    "shot_variability_study",
]
