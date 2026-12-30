# DR-31: gate layout of the quantum autoencoder (K6)

Status: **PROPOSED. Needs review by one other team member in the pull request** (IMPLEMENTATION_PLAN §6). Until then the code refuses to run this circuit on real data.

## Decision proposed

Use the **star** CNOT pattern in both layers: `0->2, 0->3, 1->2, 1->3`. Each kept wire (0, 1) controls each trash wire (2, 3).

Everything locked in MASTER §7 and §15 stays the same: four qubits, fixed `RY(π tanh(x/2))` encoding, two layers with one trainable `RY` per wire, four cue-order rotations, 8 angles per rotation (32 in total), trash wires 2 and 3, loss Eq. B, distance Eq. C, largest percentile over the rotations.

## Why the earlier layouts are not proposed

The project had two different proposals: a ring (`docs/design/qae_circuit_spec.md`) and a chain (CR-3 §9). Both have the same fault: **when several cues are abnormal at once, they tend to rate the view as normal.**

The reason is simple. The encoding turns a cue far from normal, in either direction, into a qubit close to `|1>`. Four abnormal cues give a state close to `|1111>`. Near the starting angles, the ring and the chain both carry `|1111>` to `|1100>`. The trash wires then read `00`, which is the result for a perfectly normal view. All four cue-order rotations see the same state, so taking the largest percentile does not help. The audit planned in DR-51 shifts one cue at a time and cannot show this.

A decayed trunk could well be abnormal in several cues together, so this matters for M4.

## Evidence

`python scripts/31_qae_layout_study.py` (30 synthetic data sets: independent, correlated and skewed cues, 10 of each; 400 fitting views, 150 unseen views). **Synthetic data, not a scientific result.** The table gives the ROC-AUC for telling shifted views (±3 SD) from normal ones. 0.5 means blind; below 0.5 means shifted views look *more* normal.

| Detector | Angles that affect the score, per rotation | One cue shifted: worst case, mean over data sets | Two or more cues shifted: worst case, mean over data sets | All four cues +3 SD |
|---|---|---|---|---|
| QAE ring | 8 of 8 | 0.67 | **0.11** | 0.20 |
| QAE chain | 8 of 8 | 0.69 | **0.39** | 0.48 |
| QAE reverse chain (`3->2, 2->1, 1->0`) | **5 of 8** | 0.85 | 0.91 | 0.99 |
| **QAE star (proposed)** | 8 of 8 | 0.84 | 0.91 | 0.99 |
| Mahalanobis (M1) | none trained | 0.90 | 0.96 | 0.99 |
| Classical autoencoder (M2) | 22 weights | 0.80 | 0.87 | 0.99 |
| Unentangled control (M3) | none trained | 0.75 | 0.92 | 1.00 |

- The star beat the ring and the chain in all 30 data sets, on both worst-case columns.
- The reverse chain scores the same, but three of its eight angles do nothing and one cue per rotation is ignored, so it would not be the 32-parameter model the plan describes.
- Mahalanobis, which trains nothing, beat the star on single-cue shifts in all 30 data sets. **This gives no reason to expect a quantum advantage.** M4 against M2 stays a non-inferiority question.

## Limits

- The layout was chosen on invented data. The paper must say so, as MASTER §15 already requires for the four-rotation design.
- No real photo, cue or label was used, so the choice does not touch the preregistration.
- Three synthetic distributions do not cover everything the real cues may do.
- The DR-51 pass mark is still open. The star is above 0.8 on average, but its worst single data set reached 0.66. Fix the mark before any real run, and add joint shifts to the audit.

## How to approve

In one reviewed commit: set `DR31_APPROVED = True` in `src/treescreen/quantum/circuit.py`, set `dr31_approved: true` in `configs/quantum.yaml`, change the status line above with the reviewer's name and date, and update the tests that check the block (`tests/quantum/test_circuit.py`, `tests/quantum/test_qae.py`, `tests/integration/test_phase3_phase4.py`, `tests/models/test_step0_multiview.py`). `scripts/05_run_quantum_anomaly.py --mode qae` still contains its own refusal and would need its QAE branch written; M4 in the cross-validation runner does not use that script.
