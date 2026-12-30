# Quantum and gate handoff — provisional components

> **Update, 30 December 2026:** the QAE and M4 now exist as a proposal under review (`docs/decisions/DR-31-qae-circuit.md`, `docs/model_spec.md`). M4 still must not be reported as available for real data.

These components are software scaffolding tested on synthetic inputs, **not a scientific result or a tree-safety certification**. The project does not specify the variational QAE gate layout (DR-31); no QAE training or circuit has been implemented and M4 must not be reported as available.

## Available functions

- `treescreen.anomaly.quantum_math.fixed_encoding`: fixed `π tanh(x/2)` on already standardised cues; `cue_rotations` uses explicit cyclic **left** shifts, a provisional direction that must be preserved between training and inference.
- `trash_loss` and `trash_distance`: equations B and C for complete 16-state probability arrays. State index bits correspond to wires 0–3, with wires 2 and 3 as trash. `rotation_percentiles` calculates the strict fraction of fitting-reference values below each distance for each rotation and takes the maximum; held-back sound calibration remains a separate second step.
- `finite_shot_estimate`: seed-controlled multinomial sampling of supplied state probabilities; returns distance and plug-in binomial standard error. This is a simulator experiment, **not a hardware result**. Its plug-in standard error is zero at observed extremes, which does not establish zero uncertainty.
- `quantum_control.control_distance`: PennyLane `default.qubit` circuit for the four-cue unentangled control, with analytic or finite-shot evaluation. It is not a QAE. Analytic equivalence to the closed form and seeded finite-shot behavior are tested.
- `gate.DynamicGate` and `build_gated_inputs`: M0 identity or a named detector's already-computed fold-local scores. `gamma` and `delta` start at zero and are learnable by default; tensors are not detached. Invalid/masked entries are zeroed and do not feed gradients. The meaning of the input cue scale, tuning and detachment remain experimental decisions under DR-53.

## Integration requirements

Fit cue standardisation, detector parameters, rotation references and held-back calibration strictly inside each relevant CV training partition. Never use test trees or globally precomputed scores for model selection. Record rotations, per-rotation parameter counts, optimizer and restart budgets, shots, seeds, simulator mode, provenance and fold identity. The QAE has 32 trainable values in the planned design; the classical 4→2→4 autoencoder has 22, so comparisons must disclose this difference. Obtain or establish the actual gate-level circuit specification before implementing or claiming QAE results. Evaluate uncertainty and repeatability on real data before any research claim.

`python -m pytest tests/anomaly/test_quantum_math.py tests/anomaly/test_quantum_control.py tests/anomaly/test_gate.py -q` passed **8 tests** locally on Python 3.11.17. This is not a complete phase or system-level validation.
