"""Unit tests for the four-qubit unentangled quantum control (P4-T04 / DR-24)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.classical import UnentangledDetector
from treescreen.anomaly.sound import SoundViewSet
from treescreen.quantum.noise import SimulatedNoiseConfig, evaluate_control_with_optional_noise
from treescreen.quantum.unentangled_circuit import (
    UnentangledCircuitDetector,
    compare_analytic_vs_closed_form,
    quantify_finite_shot_deviations,
)

pytestmark = pytest.mark.quantum


def _make_fit_set(seed: int = 21) -> SoundViewSet:
    rng = np.random.default_rng(seed)
    rows = [
        [f"t{i}", f"t{i}_v{v}", True, *rng.normal(size=4)] for i in range(6) for v in range(4)
    ]
    views = pd.DataFrame(
        rows, columns=["tree_id", "view_id", "mask", "cue_a", "cue_s", "cue_lambda", "cue_tau"]
    )
    labels = pd.DataFrame(
        {
            "tree_id": [f"t{i}" for i in range(6)],
            "compromised_fraction": [0.1] * 6,
            "quality_ok": [True] * 6,
        }
    )
    return SoundViewSet.from_tables(
        views, labels, [f"t{i}" for i in range(6)], threshold=0.3, seed=seed
    )


def test_analytic_unentangled_circuit_matches_phase3_closed_form():
    fit_set = _make_fit_set()
    x = fit_set.heldback_views
    comp = compare_analytic_vs_closed_form(fit_set, x, seed=12345, atol=1e-10)
    assert comp["analytic_equivalent"] is True
    assert comp["max_abs_diff"] < 1e-10

    # Also verify all four cues influence the circuit output (no blind-wire regression)
    det = UnentangledCircuitDetector(shots=None, seed=12345).fit(fit_set, seed=12345)
    base = det.distance(det.mean_[None, :])[0]
    for j in range(4):
        perturbed = det.mean_[None, :].copy()
        perturbed[0, j] += 3.0 * det.scale_[j]
        assert det.distance(perturbed)[0] > base


def test_finite_shot_deviations_quantified_and_seeded():
    fit_set = _make_fit_set()
    x = fit_set.heldback_views

    det_a = UnentangledCircuitDetector(shots=10_000, seed=99).fit(fit_set, seed=99)
    det_b = UnentangledCircuitDetector(shots=10_000, seed=99).fit(fit_set, seed=99)
    np.testing.assert_array_equal(det_a.distance(x), det_b.distance(x))

    reports = quantify_finite_shot_deviations(
        fit_set, x, shot_counts=(1_000, 5_000, 10_000), seed=99
    )
    assert [r["shots"] for r in reports] == [1_000, 5_000, 10_000]
    for r in reports:
        assert r["mode"] == "finite_shot"
        assert r["simulator"] == "default.qubit"
        assert np.isfinite(r["mae_vs_analytic"])
        assert np.isfinite(r["max_abs_error_vs_analytic"])
        # Finite shots deviate from exact analytic values within realistic sampling bounds
        assert r["max_abs_error_vs_analytic"] < 0.15


def test_optional_simulated_noise_hook_keeps_ideal_default():
    fit_set = _make_fit_set()
    closed = UnentangledDetector().fit(fit_set, seed=5)
    det = UnentangledCircuitDetector(shots=None, seed=5).fit(fit_set, seed=5)
    phi = det.encode(fit_set.heldback_views)

    ideal = evaluate_control_with_optional_noise(phi, closed.mu_, noise_config=None, seed=5)
    assert ideal["noise_applied"] is False
    assert ideal["is_hardware_noise"] is False
    assert ideal["device"] == "default.qubit"
    np.testing.assert_allclose(ideal["distances"], closed.distance(fit_set.heldback_views), atol=1e-10)

    noisy = evaluate_control_with_optional_noise(
        phi,
        closed.mu_,
        noise_config=SimulatedNoiseConfig(enabled=True, channel="depolarizing", strength=0.05),
        seed=5,
    )
    assert noisy["noise_applied"] is True
    assert noisy["is_hardware_noise"] is False
    assert noisy["device"] == "default.mixed"
    assert noisy["provenance_note"] == "SIMULATED_GENERIC_NOISE_NOT_HARDWARE"
    assert noisy["distances"].shape == (len(phi),)
    assert np.all((noisy["distances"] >= 0.0) & (noisy["distances"] <= 1.0))
