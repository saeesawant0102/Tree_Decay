"""Unit tests for the four cyclic cue-order rotations (P4-T02)."""

from __future__ import annotations

import numpy as np

from treescreen.common.constants import CUE_ORDER
from treescreen.quantum.encoding import cue_wire_mapping, generate_cue_rotations


def test_four_distinct_rotations_and_cyclic_left_shift():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    rotations = generate_cue_rotations(angles)
    assert rotations.shape == (4, 4)

    # Explicit cyclic left shift: np.roll(angles, -k)
    expected = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.2, 0.3, 0.4, 0.1],
            [0.3, 0.4, 0.1, 0.2],
            [0.4, 0.1, 0.2, 0.3],
        ]
    )
    np.testing.assert_allclose(rotations, expected)

    # Every rotation row is distinct
    unique_rows = {tuple(row.tolist()) for row in rotations}
    assert len(unique_rows) == 4


def test_every_cue_appears_in_every_qubit_position():
    mapping = cue_wire_mapping()
    assert len(mapping) == 4
    assert mapping[0] == CUE_ORDER
    assert mapping[1] == ("s", "lambda", "tau", "a")
    assert mapping[2] == ("lambda", "tau", "a", "s")
    assert mapping[3] == ("tau", "a", "s", "lambda")

    for wire in range(4):
        cues_at_wire = {mapping[k][wire] for k in range(4)}
        assert cues_at_wire == set(CUE_ORDER)
    for k in range(4):
        assert len(set(mapping[k])) == 4


def test_batch_cue_rotations_preserve_leading_dimensions():
    angles = np.arange(12, dtype=np.float64).reshape(3, 4) * 0.1
    rotations = generate_cue_rotations(angles)
    assert rotations.shape == (3, 4, 4)
    for k in range(4):
        np.testing.assert_allclose(rotations[:, k, :], np.roll(angles, -k, axis=-1))
