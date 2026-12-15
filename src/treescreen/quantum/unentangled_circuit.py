"""Four-qubit unentangled quantum circuit control (P4-T04 / DR-06 / DR-24).

Reuses Person 3's closed-form ``UnentangledDetector`` for fold-local cue
standardisation and circular means ``mu_j`` (no duplicated math) and executes
the four-qubit ``RY(phi_j)`` + ``RY(-mu_j)`` circuit via
``treescreen.anomaly.quantum_control.control_distance``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from treescreen.anomaly.classical import UnentangledDetector
from treescreen.anomaly.quantum_control import control_distance
from treescreen.anomaly.sound import SoundViewSet
from treescreen.quantum.encoding import encode_cues


class UnentangledCircuitDetector:
    """PennyLane ``default.qubit`` realisation of the four-cue unentangled control.

    Implements the Contract C3 ``AnomalyDetector`` interface with 0 trainable
    circuit parameters. Analytic distances match ``UnentangledDetector`` within
    floating-point tolerance; finite-shot distances differ due to sampling.
    """

    name: str = "unentangled_circuit"
    n_trainable_params: int = 0

    def __init__(self, *, shots: int | None = None, seed: int = 0) -> None:
        if shots is not None and (
            isinstance(shots, bool) or not isinstance(shots, int) or shots < 1
        ):
            raise ValueError("shots must be a positive integer or None")
        self.shots = shots
        self.seed = int(seed)
        self._closed_form = UnentangledDetector()
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.mu_: np.ndarray | None = None

    @property
    def analytic(self) -> bool:
        """Whether evaluation uses exact analytic expectation values."""
        return self.shots is None

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> UnentangledCircuitDetector:
        """Fit standardisation and circular means strictly from ``fit_set``."""
        self.seed = int(seed)
        self._closed_form.fit(fit_set, seed=self.seed)
        self.mean_ = self._closed_form.mean_.copy()
        self.scale_ = self._closed_form.scale_.copy()
        self.mu_ = self._closed_form.mu_.copy()
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Standardise raw ``(N, 4)`` cues using fit statistics and apply fixed encoding."""
        if self.mean_ is None or self.scale_ is None or self.mu_ is None:
            raise RuntimeError("detector must be fitted before calling distance or encode")
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4 or not np.isfinite(arr).all():
            raise ValueError("expected finite array of shape (N, 4)")
        return encode_cues((arr - self.mean_) / self.scale_)

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Return ``mean_j P(q_j = 1)`` across all four qubits."""
        phi = self.encode(x)
        assert self.mu_ is not None
        return control_distance(phi, self.mu_, shots=self.shots, seed=self.seed)

    def metadata(self) -> dict[str, Any]:
        """Return simulator and shot metadata for provenance manifests."""
        return {
            "name": self.name,
            "n_trainable_params": self.n_trainable_params,
            "simulator": "default.qubit",
            "analytic": self.analytic,
            "shots": self.shots,
            "seed": self.seed,
        }


def compare_analytic_vs_closed_form(
    fit_set: SoundViewSet,
    x: np.ndarray,
    *,
    seed: int = 0,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Compare analytic circuit distances against Person 3's closed-form scorer."""
    closed = UnentangledDetector().fit(fit_set, seed=seed)
    circuit = UnentangledCircuitDetector(shots=None, seed=seed).fit(fit_set, seed=seed)
    d_closed = closed.distance(x)
    d_circuit = circuit.distance(x)
    abs_diff = np.abs(d_circuit - d_closed)
    return {
        "closed_form_distances": d_closed,
        "analytic_circuit_distances": d_circuit,
        "max_abs_diff": float(abs_diff.max()) if abs_diff.size else 0.0,
        "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
        "analytic_equivalent": bool(np.allclose(d_circuit, d_closed, atol=atol, rtol=0.0)),
        "atol": atol,
    }


def quantify_finite_shot_deviations(
    fit_set: SoundViewSet,
    x: np.ndarray,
    *,
    shot_counts: tuple[int, ...] = (1_000, 5_000, 10_000),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Quantify finite-shot sampling deviations against the analytic reference.

    Finite-shot evaluations are simulator sampling experiments, never exact
    analytic equality and never hardware results.
    """
    analytic_det = UnentangledCircuitDetector(shots=None, seed=seed).fit(fit_set, seed=seed)
    analytic_d = analytic_det.distance(x)
    closed_d = UnentangledDetector().fit(fit_set, seed=seed).distance(x)

    records: list[dict[str, Any]] = []
    for shots in shot_counts:
        shot_det = UnentangledCircuitDetector(shots=shots, seed=seed).fit(fit_set, seed=seed)
        shot_d = shot_det.distance(x)
        err_vs_analytic = shot_d - analytic_d
        abs_err = np.abs(err_vs_analytic)
        records.append(
            {
                "mode": "finite_shot",
                "simulator": "default.qubit",
                "shots": int(shots),
                "seed": int(seed),
                "mae_vs_analytic": float(abs_err.mean()) if abs_err.size else 0.0,
                "rmse_vs_analytic": (
                    float(np.sqrt(np.mean(err_vs_analytic**2))) if err_vs_analytic.size else 0.0
                ),
                "max_abs_error_vs_analytic": float(abs_err.max()) if abs_err.size else 0.0,
                "max_abs_error_vs_closed_form": (
                    float(np.abs(shot_d - closed_d).max()) if shot_d.size else 0.0
                ),
                "analytic_distances": analytic_d,
                "shot_distances": shot_d,
            }
        )
    return records


__all__ = [
    "UnentangledCircuitDetector",
    "compare_analytic_vs_closed_form",
    "quantify_finite_shot_deviations",
]
