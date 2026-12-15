"""Tests confirming DR-31 circuit block before project-lead approval (P4-T01/P4-T03)."""

from __future__ import annotations

import numpy as np
import pytest

from treescreen.quantum.circuit import (
    DR31_BLOCK_MESSAGE,
    build_qae_qnode,
    is_circuit_approved,
    qae_state_probabilities,
    run_qae_circuit,
)


def test_circuit_module_explicitly_blocked_until_dr31_approval():
    assert is_circuit_approved() is False
    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        build_qae_qnode()
    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        qae_state_probabilities(np.zeros(4), np.zeros((4, 2, 4)))
    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        run_qae_circuit()
