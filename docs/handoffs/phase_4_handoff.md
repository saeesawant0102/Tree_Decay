# Phase 4 Handoff (Quantum Anomaly Detection & Dynamic Gating) — 2026-12-14

- **Author:** Person 4 (Quantum & Gating Track; implemented with AI coding agent)
- **CR-2 Track Mapping:** `MASTER_PROJECT.md` v0.2.0 groups this work into the **Quantum and Gating Track of Phase 3** (`P3-T02`, `P3-T09`–`P3-T15`, `P3-T17`), corresponding to tasks `P4-T01`–`P4-T09` in the original five-phase breakdown.
- **Branch / base commit:** Working on local `main` at `9de0c96` (`phase3: add fold-local anomaly and baseline pipelines`); changes are **uncommitted** pending user review (`H7`).
- **Merged into `develop`:** No (`origin/develop` remains at `2ef8908`, `KI-15`).
- **Overall status:** **PARTIAL / UNIT- & INTEGRATION-TESTED (SYNTHETIC ONLY)** — **NOT `COMPLETED`**. All non-circuit components, configs, docs, gating, unentangled circuit control, finite-shot evaluation, optional noise hook, and CLI refusal/control modes are implemented and synthetic-tested; **QAE circuit & M4 training remain `BLOCKED BY DESIGN APPROVAL` (DR-31)**.

---

## 1. What Was Completed (with file paths)

| Task | Deliverable | File Paths |
|---|---|---|
| P4-T01 (`P3-T02`) | QAE circuit design specification (22 sections, Mermaid diagram, alternatives, DR-31 approval gate) | `docs/design/qae_circuit_spec.md` |
| P4-T02 (`P3-T09`) | Fixed encoding `phi = pi*tanh(x/2)`, 4 cyclic left-shift cue rotations, Eq. B/C math (reusing `treescreen.anomaly.quantum_math`), 32-parameter bookkeeping | `src/treescreen/quantum/__init__.py`, `src/treescreen/quantum/encoding.py` |
| P4-T03 (`P3-T10`) | Blocked DR-31 circuit stub & Contract C3 `QuantumAutoencoder` wrapper + `QuantumConfig` loader | `src/treescreen/quantum/circuit.py`, `src/treescreen/quantum/qae.py` |
| P4-T04 (`P3-T11`) | PennyLane `default.qubit` unentangled 4-qubit control (`UnentangledCircuitDetector`), analytic equivalence check vs Phase 3 `UnentangledDetector`, finite-shot deviation quantification | `src/treescreen/quantum/unentangled_circuit.py` |
| P4-T05 (`P3-T12`) | Reproducible finite-shot evaluation at `10,000` (primary) and `1,000` / `5,000` (sensitivity) across all 4 rotations + repeated-trial variability study | `src/treescreen/quantum/shots.py` |
| P4-T06 (`P3-T13`) | Quantum (32 params) vs Classical AE (22 params) training-budget parity documentation (DR-54, DR-55) | `docs/quantum_training_budget.md` |
| P4-T07 (`P3-T14`) | `DynamicGate` config/loader (reusing `treescreen.anomaly.gate.DynamicGate`), `M0`–`M4` mapping, `build_gated_inputs_for_model`, `gate_view_arrays` (`ViewArrays` bridge), gating spec | `src/treescreen/gating/__init__.py`, `src/treescreen/gating/gate.py`, `src/treescreen/gating/gated_features.py`, `docs/gating_spec.md` |
| P4-T08 (`P3-T15`) | Quantum & gate YAML configs + optional generic simulated-noise hook on `default.mixed` (ideal `default.qubit` remains default, DR-56) | `configs/quantum.yaml`, `configs/gate.yaml`, `src/treescreen/quantum/noise.py` |
| CLI | Quantum anomaly CLI (validates C2 tables, C1/C2 provenance & spatial splits; refuses `qae` mode under DR-31; runs `unentangled_control` mode) | `scripts/05_run_quantum_anomaly.py` |
| P4-T09 (`P3-T17`) | Unit tests, Phase 3–4 integration tests, status tracker update, this handoff | `tests/quantum/*.py`, `tests/gating/*.py`, `tests/integration/test_phase3_phase4.py`, `IMPLEMENTATION_STATUS.md`, `docs/handoffs/phase_4_handoff.md` |

---

## 2. What Was NOT Completed / Deferred (Owner & Reason)

- **Approved QAE variational circuit & training (`P4-T03` / `P3-T10`, `M4`):** **Owner:** Person 4 → Project Lead approval. **Reason:** `DR-31` is `BLOCKED BY DESIGN APPROVAL`. `src/treescreen/quantum/circuit.py` raises `NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")`. Once the lead approves `docs/design/qae_circuit_spec.md`, implement the approved QNode in `circuit.py` and the optimisation loop in `qae.py`, then unlock `M4`.
- **Open methodology approvals (`DR-52`–`DR-56`):** Documented as explicit proposals pending Project Lead / Person 5 approval.
- **Real-data validation:** No real RGB, thermal, or tomography data exist (`KI-01`). All tests executed on synthetic data only.
- **GPU execution test:** `test_gate_cpu_cuda_agreement` skipped (`CUDA unavailable` on the current CPU environment).

---

## 3. Public Interfaces Exposed (Contracts C3 & C4)

### Quantum Package (`treescreen.quantum`)
- `encode_cues(x) -> np.ndarray`: accepts `(4,)` or `(..., 4)` finite `float64` array in `CUE_ORDER = ("a", "s", "lambda", "tau")`, returns `pi * tanh(x / 2)`.
- `generate_cue_rotations(angles) -> np.ndarray`: returns `(..., 4 rotations, 4 wires)` via cyclic left shifts `np.roll(angles, -k, axis=-1)` for `k = 0..3`.
- `trash_loss(probabilities) -> float` / `trash_distance(probabilities) -> np.ndarray` / `rotation_percentiles(reference_distances, distances) -> np.ndarray`: Eq. B, Eq. C, and strict per-rotation max percentile over 16-state big-endian probability arrays (trash wires `(2, 3)`).
- `get_parameter_bookkeeping(...) -> QuantumParameterBookkeeping`: verifies 4 qubits, 4 rotations, 2 layers, 8 trainable angles/rotation = `32` total trainable angles, trash wires `(2, 3)`.
- `QuantumAutoencoder(config=None, shots=None, device_name="default.qubit")`: Contract C3 `AnomalyDetector` (`name = "quantum_ae"`, `n_trainable_params = 32`); `fit(fit_set, *, seed)` and `distance(x)` raise `NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")` until DR-31 approval.
- `UnentangledCircuitDetector(shots=None, seed=0)`: Contract C3 detector (`name = "unentangled_circuit"`, `n_trainable_params = 0`), analytically equivalent to `UnentangledDetector`.
- `evaluate_rotations_finite_shots(probabilities_per_rotation, *, shots=10_000, seed=12345)` and `shot_variability_study(...)`: finite-shot estimators for `(1_000, 5_000, 10_000)` shots.
- `evaluate_control_with_optional_noise(phi, mu, *, noise_config=None, shots=None, seed=0)`: optional `default.mixed` generic simulated-noise hook (disabled by default).

### Gating Package (`treescreen.gating` — Contract C4)
- `DynamicGate(n_cues=4, learn_gamma=True, learn_delta=True)` (re-exported from `treescreen.anomaly.gate`):
  - `forward(x, rho, q, mask) -> (z, g)`
  - `x`: `float32 (B, V, 4)`, `rho`: `float32 (B, V)` in `[0, 1]` on valid views, `q`: `float32 (B, V, 4)` in `[0, 1]` on valid views, `mask`: `bool (B, V)`.
  - Returns `z: float32 (B, V, 4)` (`0.0` where `mask == False`) and `g: float32 (B, V, 4)` in `(0, 2)`.
- `build_gated_inputs_for_model(model_or_detector, x, q, mask, *, gate=None, scores=None, detach_rho=False) -> (z, g)`: supports `"M0"`–`"M4"` and `"none"`, `"mahalanobis"`, `"classical_ae"`, `"unentangled"`, `"quantum_ae"`.
- `gate_view_arrays(view_arrays, *, model_or_detector, gate=None, rho=None, detach_rho=False, device=None) -> (z, g)`: consumes Phase 2 `ViewArrays` directly.
- `load_gate_config(path="configs/gate.yaml") -> GateConfig`, `create_dynamic_gate(config=None) -> DynamicGate`.

---

## 4. Tests Run (Python 3.11.17, `.venv`, Synthetic Data Only)

*(Executed on 2026-12-14; all results below are **synthetic software checks, not scientific results**.)*

- `.\.venv\Scripts\python.exe -m pytest tests/quantum tests/gating tests/integration/test_phase3_phase4.py tests/anomaly/test_quantum_math.py tests/anomaly/test_quantum_control.py tests/anomaly/test_gate.py -v`
  - Observed: **40 passed, 1 skipped** (`test_gate_cpu_cuda_agreement` skipped: CUDA unavailable).
- `.\.venv\Scripts\python.exe -m ruff check src tests scripts`
  - Observed: **All checks passed!**
- `.\.venv\Scripts\python.exe -m black --check src tests scripts`
  - Observed: **94 files would be left unchanged.**

*(Note: during baseline verification of pre-existing Phase 1–3 tests in this Windows/OneDrive `.venv`, `subprocess.run([sys.executable, ...])` inside pytest hit `PermissionError: [WinError 5] Access is denied` on 9 pre-existing CLI subprocess tests; `scripts/05_run_quantum_anomaly.py` was verified in-process via `cli_mod.main(...)` in `test_phase3_phase4.py`.)*

---

## 5. Data Used

Synthetic only: `tests/conftest.py::scene_root` / `scene_extraction` (8 pinhole-rendered synthetic trees, seed `2026`, `data_provenance = "synthetic"`) and in-memory synthetic numpy/torch fixtures. **No real tree images, thermal frames, or tomography records exist.**

---

## 6. Decisions Made / Changed

| ID | Status | Summary |
|---|---|---|
| **DR-19** | APPROVED (followed) | PennyLane `default.qubit`, analytic training (`shots=None`), `10,000` primary / `1,000` & `5,000` sensitivity shots, configurable seeds, no hardware. |
| **DR-31** | **BLOCKED BY DESIGN APPROVAL** | `docs/design/qae_circuit_spec.md` submitted for Lead review; `circuit.py` stubbed. |
| **DR-52** | OPEN | Documented neutral-value vs 3-cue fallback options in `docs/gating_spec.md` §6; currently fail-closed requiring 4 finite cues. |
| **DR-53** | OPEN (proposals in `configs/gate.yaml`) | Proposed `learn_gamma=True`, `learn_delta=True`, zero init (`g=1`), `detach_rho=False` (configurable), `standardize_before_gating=True`. |
| **DR-54** | OPEN | Documented QAE (32 params) vs Classical AE (22 params) training-budget parity in `docs/quantum_training_budget.md`. |
| **DR-55** | OPEN (proposals in `configs/quantum.yaml`) | Proposed `Adam`, `lr=0.05`, `steps=200`, `n_restarts=1`, Gaussian `N(0, 0.1^2)` init. |
| **DR-56** | OPEN (hook implemented, off by default) | Ideal `default.qubit` default; optional `default.mixed` generic channels in `src/treescreen/quantum/noise.py`. |

---

## 7. Known Issues

- `DR-31` blocks `M4` (QAE training/inference) until the project lead approves `docs/design/qae_circuit_spec.md`.
- `origin/develop` (`2ef8908`) has not been synced with `main` (`KI-15`).
- `DynamicGate` requires valid (`mask == True`) entries of `x` to be finite; Phase 5 must build `effective_mask = view_arrays.mask & np.isfinite(view_arrays.X).all(axis=-1)` before calling `gate_view_arrays` (unless DR-52 approves an imputation/3-cue policy).

---

## 8. Exact Starting Point for Person 5 (Phase 4 / Evaluation)

1. Read `docs/gating_spec.md`, `docs/anomaly_interface.md`, and `src/treescreen/gating/gated_features.py`.
2. Activate `.venv` (`Python 3.11.17`) and verify `pytest tests/quantum tests/gating tests/integration/test_phase3_phase4.py -v`.
3. In `models/tensors.py`, compute **fold-local** `rho` inside every outer and inner training partition via Phase 3 `SoundViewSet` + detector + `PercentileScorer` (Contract C3), construct `effective_mask = mask & all_cues_finite`, and pass `(X_std, Q, effective_mask, rho)` into `treescreen.gating.gate_view_arrays(...)` (Contract C4).
4. Evaluate `B1`–`B2` and `M0`–`M3` immediately; integrate `M4` and report the primary `M4 vs M2` contrast **only after** `DR-31` is approved and `circuit.py` / `qae.py` are implemented.
5. Align DR-53 (`detach_rho`, `standardize_before_gating`) and DR-58 (`ViewTensors` cue standardisation) with the project lead before final training.
