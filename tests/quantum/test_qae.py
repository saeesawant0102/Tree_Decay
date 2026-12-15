"""Tests for QuantumAutoencoder config, metadata, and DR-31 block (P4-T03 / P4-T08)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.sound import SoundViewSet
from treescreen.quantum.circuit import DR31_BLOCK_MESSAGE
from treescreen.quantum.qae import QuantumAutoencoder, load_quantum_config


def _sound_set() -> SoundViewSet:
    rng = np.random.default_rng(7)
    rows = [[f"t{i}", f"t{i}_v{v}", True, *rng.normal(size=4)] for i in range(6) for v in range(3)]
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
        views, labels, [f"t{i}" for i in range(6)], threshold=0.3, seed=7
    )


def test_quantum_config_loads_and_matches_locked_counts():
    cfg = load_quantum_config("configs/quantum.yaml")
    assert cfg.framework == "pennylane"
    assert cfg.device == "default.qubit"
    assert cfg.n_qubits == 4
    assert cfg.n_rotations == 4
    assert cfg.n_trainable_params == 32
    assert cfg.trash_wires == (2, 3)
    assert cfg.training.shots is None
    assert cfg.evaluation.primary_shots == 10_000
    assert cfg.evaluation.sensitivity_shots == (1_000, 5_000)
    assert cfg.dr31_approved is False
    assert cfg.noise_enabled is False


def test_qae_detector_interface_and_dr31_block():
    cfg = load_quantum_config("configs/quantum.yaml")
    qae = QuantumAutoencoder(config=cfg)
    assert qae.name == "quantum_ae"
    assert qae.n_trainable_params == 32
    meta = qae.metadata()
    assert meta["dr31_approved"] is False
    assert meta["n_trainable_params"] == 32
    assert meta["simulator"] == "default.qubit"

    fit_set = _sound_set()
    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        qae.fit(fit_set, seed=12345)
    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        qae.distance(fit_set.heldback_views)
