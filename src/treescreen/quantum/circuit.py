"""Four-qubit QAE circuit (K6 / DR-31): implemented as a reviewable proposal.

The locked parts (DR-04, DR-05) are unchanged: fixed ``RY(phi)`` encoding, two layers of
one trainable ``RY`` per wire (8 angles per rotation, 32 in total), trash wires 2 and 3. Only
the CNOT pattern was open. Four patterns are kept so the comparison can be repeated:

* ``"ring"``          - ``0->1, 1->2, 2->3, 3->0`` (``docs/design/qae_circuit_spec.md``);
* ``"chain"``         - ``0->1, 1->2, 2->3`` (CR-3 §9);
* ``"reverse_chain"`` - ``3->2, 2->1, 1->0``;
* ``"star"``          - ``0->2, 0->3, 1->2, 1->3`` (**proposed**; listed as an alternative
  in the design spec, §22).

Ring and chain have a blind spot. A view with all four cues far from normal is encoded close
to ``|1111>``, and their CNOTs carry that state to ``|1100>``: the trash wires read ``00``,
the "perfectly normal" result. The other two leave the trash wires at ``11``. In the reverse
chain, however, only 5 of the 8 angles per rotation affect the score and the cue on wire 0
is ignored. The star has neither problem. Numbers: ``docs/decisions/DR-31-qae-circuit.md``,
made by ``scripts/31_qae_layout_study.py``.

**Approval gate.** ``DR31_APPROVED`` stays ``False`` until a second team member approves the
pull request (IMPLEMENTATION_PLAN §6). Until then every entry point raises
``NotImplementedError`` unless the caller passes ``allow_unapproved=True``, which is meant
for synthetic software tests only. Approving means changing ``DR31_APPROVED`` here *and*
``dr31_approved`` in ``configs/quantum.yaml`` in one reviewed commit.

The PennyLane QNode is the reference. ``torch_state_probabilities`` is a batched
state-vector version of the same circuit, used for training because it runs all views and
rotations at once; the tests check that both give the same probabilities. All results are
classical simulations, never quantum-hardware results.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DR31_BLOCK_MESSAGE: str = "BLOCKED BY DESIGN APPROVAL: DR-31"
DR31_APPROVED: bool = False

ENTANGLERS: dict[str, tuple[tuple[int, int], ...]] = {
    "ring": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "chain": ((0, 1), (1, 2), (2, 3)),
    "reverse_chain": ((3, 2), (2, 1), (1, 0)),
    "star": ((0, 2), (0, 3), (1, 2), (1, 3)),
}
DEFAULT_ENTANGLER: str = "star"

_N_WIRES = 4
_N_LAYERS = 2


def is_circuit_approved() -> bool:
    """True only after DR-31 has been approved in a reviewed commit."""
    return DR31_APPROVED


def require_circuit_approval(*, allow_unapproved: bool = False) -> None:
    """Raise unless DR-31 is approved or the caller runs a synthetic software check."""
    if not is_circuit_approved() and not allow_unapproved:
        raise NotImplementedError(DR31_BLOCK_MESSAGE)


def _cnots(entangler: str) -> tuple[tuple[int, int], ...]:
    if entangler not in ENTANGLERS:
        raise ValueError(f"unknown entangler {entangler!r}; expected one of {tuple(ENTANGLERS)}")
    return ENTANGLERS[entangler]


def build_qae_qnode(
    *,
    shots: int | None = None,
    seed: int = 0,
    device_name: str = "default.qubit",
    entangler: str = DEFAULT_ENTANGLER,
    allow_unapproved: bool = False,
):
    """PennyLane QNode ``f(phi (4,), theta (2,4)) -> probs (16,)`` for one rotation."""
    require_circuit_approval(allow_unapproved=allow_unapproved)
    import pennylane as qml

    pairs = _cnots(entangler)
    device = qml.device(device_name, wires=_N_WIRES, seed=seed)

    def circuit(phi, theta):
        for w in range(_N_WIRES):
            qml.RY(phi[w], wires=w)
        for layer in range(_N_LAYERS):
            for w in range(_N_WIRES):
                qml.RY(theta[layer, w], wires=w)
            for control, target in pairs:
                qml.CNOT(wires=[control, target])
        return qml.probs(wires=list(range(_N_WIRES)))

    qnode = qml.QNode(circuit, device)
    return qnode if shots is None else qml.set_shots(qnode, shots=shots)


def qae_state_probabilities(
    angles: np.ndarray,
    weights: np.ndarray,
    *,
    shots: int | None = None,
    seed: int = 0,
    device_name: str = "default.qubit",
    entangler: str = DEFAULT_ENTANGLER,
    allow_unapproved: bool = False,
) -> np.ndarray:
    """Reference PennyLane probabilities ``(N, 4 rotations, 16)``.

    ``angles`` are the rotated encoding angles ``(N, 4, 4)`` from ``cue_rotations``;
    ``weights`` are the trained angles ``(4 rotations, 2 layers, 4 wires)``.
    """
    require_circuit_approval(allow_unapproved=allow_unapproved)
    phi, theta = _check_shapes(angles, weights)
    qnode = build_qae_qnode(
        shots=shots,
        seed=seed,
        device_name=device_name,
        entangler=entangler,
        allow_unapproved=allow_unapproved,
    )
    return np.stack(
        [
            np.stack([np.asarray(qnode(phi[n, k], theta[k]), dtype=float) for k in range(4)])
            for n in range(len(phi))
        ]
    )


def torch_state_probabilities(phi, theta, *, entangler: str = DEFAULT_ENTANGLER):
    """Differentiable batched probabilities ``(N, 4, 16)`` for torch ``phi``/``theta``.

    RY and CNOT are real, so the state is a real 16-vector. Wire 0 is the most
    significant bit, as in PennyLane.
    """
    import torch

    n, k = phi.shape[:2]
    state = torch.zeros((n, k, 2, 2, 2, 2), dtype=phi.dtype, device=phi.device)
    state[:, :, 0, 0, 0, 0] = 1.0

    def ry(psi, angle, wire):
        # angle: (N, k) or (k,) broadcast over views
        c = torch.cos(angle / 2).expand(n, k)[..., None, None, None]
        s = torch.sin(angle / 2).expand(n, k)[..., None, None, None]
        zero, one = psi.unbind(dim=2 + wire)
        return torch.stack((c * zero - s * one, s * zero + c * one), dim=2 + wire)

    def cnot(psi, control, target):
        off, on = psi.unbind(dim=2 + control)
        axis = 2 + target - (1 if target > control else 0)
        return torch.stack((off, torch.flip(on, dims=(axis,))), dim=2 + control)

    for w in range(_N_WIRES):
        state = ry(state, phi[:, :, w], w)
    for layer in range(_N_LAYERS):
        for w in range(_N_WIRES):
            state = ry(state, theta[:, layer, w], w)
        for control, target in _cnots(entangler):
            state = cnot(state, control, target)
    return state.reshape(n, k, 16) ** 2


def _check_shapes(angles: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi = np.asarray(angles, dtype=np.float64)
    theta = np.asarray(weights, dtype=np.float64)
    if phi.ndim != 3 or phi.shape[1:] != (4, _N_WIRES) or not np.isfinite(phi).all():
        raise ValueError("expected finite rotated angles with shape (N, 4, 4)")
    if theta.shape != (4, _N_LAYERS, _N_WIRES) or not np.isfinite(theta).all():
        raise ValueError("expected finite weights with shape (4, 2, 4)")
    return phi, theta


def run_qae_circuit(*args: Any, **kwargs: Any) -> Any:
    """Alias of :func:`qae_state_probabilities`, blocked in the same way."""
    if not is_circuit_approved() and not kwargs.get("allow_unapproved", False):
        raise NotImplementedError(DR31_BLOCK_MESSAGE)
    return qae_state_probabilities(*args, **kwargs)


__all__ = [
    "DEFAULT_ENTANGLER",
    "DR31_APPROVED",
    "DR31_BLOCK_MESSAGE",
    "ENTANGLERS",
    "build_qae_qnode",
    "is_circuit_approved",
    "qae_state_probabilities",
    "require_circuit_approval",
    "run_qae_circuit",
    "torch_state_probabilities",
]
