"""Unit tests for finite-shot evaluation and repeated-trial variance (P4-T05)."""

from __future__ import annotations

import numpy as np
import pytest

from treescreen.quantum.shots import (
    ALL_SHOT_CONFIGS,
    PRIMARY_SHOTS,
    SENSITIVITY_SHOTS,
    evaluate_rotations_finite_shots,
    shot_variability_study,
)


def _sample_rotation_probs(n_views: int = 4, seed: int = 33) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.1, 1.0, size=(n_views, 4, 16))
    return raw / raw.sum(axis=-1, keepdims=True)


def test_shot_constants_match_dr19():
    assert PRIMARY_SHOTS == 10_000
    assert SENSITIVITY_SHOTS == (1_000, 5_000)
    assert ALL_SHOT_CONFIGS == (1_000, 5_000, 10_000)


@pytest.mark.parametrize("shots", ALL_SHOT_CONFIGS)
def test_finite_shot_configurations_and_metadata(shots: int):
    probs = _sample_rotation_probs()
    res1 = evaluate_rotations_finite_shots(probs, shots=shots, seed=12345)
    res2 = evaluate_rotations_finite_shots(probs, shots=shots, seed=12345)

    assert res1["mode"] == "finite_shot"
    assert res1["is_hardware_result"] is False
    assert res1["shots"] == shots
    assert res1["seed"] == 12345
    assert res1["n_rotations"] == 4
    assert len(res1["per_rotation"]) == 4
    assert res1["shot_distances"].shape == (4, 4)
    assert res1["analytic_distances"].shape == (4, 4)
    np.testing.assert_array_equal(res1["shot_distances"], res2["shot_distances"])
    np.testing.assert_array_equal(res1["standard_errors"], res2["standard_errors"])
    for k, rot_meta in enumerate(res1["per_rotation"]):
        assert rot_meta["rotation"] == k
        assert rot_meta["shots"] == shots
        assert rot_meta["seed"] == 12345
        assert rot_meta["mode"] == "finite_shot"


def test_repeated_trial_variability_decreases_with_higher_shots():
    probs = _sample_rotation_probs(n_views=5, seed=77)
    summary = shot_variability_study(
        probs,
        shot_configs=(1_000, 5_000, 10_000),
        n_trials=30,
        base_seed=2026,
    )
    assert [s["shots"] for s in summary] == [1_000, 5_000, 10_000]
    std_1k = summary[0]["mean_trial_std"]
    std_5k = summary[1]["mean_trial_std"]
    std_10k = summary[2]["mean_trial_std"]
    assert std_1k > std_5k > std_10k
    assert summary[0]["mean_abs_error"] > summary[2]["mean_abs_error"]
