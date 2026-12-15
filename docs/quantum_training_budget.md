# Quantum vs. Classical Autoencoder Training-Budget Parity (DR-54 / DR-55)

| Field | Value |
|---|---|
| Decision Register IDs | **DR-54** (parity documentation), **DR-55** (quantum optimiser & initialisation), **DR-31** (QAE circuit — currently **BLOCKED BY DESIGN APPROVAL**) |
| Classical AE source inspected | `src/treescreen/anomaly/classical.py` (`ClassicalAutoencoder`) |
| Quantum AE config / spec | `configs/quantum.yaml`, `docs/design/qae_circuit_spec.md` |

> **Honesty & Capacity Notice (`KI-03`, `MASTER_PROJECT.md` §15):**
> The four-qubit QAE has **32 trainable parameters** (`4 rotations × 8 angles`), whereas the Phase 3 classical `4 -> 2 -> 4` autoencoder (`ClassicalAutoencoder`) has **22 trainable parameters**. Equal step counts or equal optimiser names **do not** imply equal representational capacity, and the four-rotation QAE structure was originally motivated on synthetic data in the project's reference PDF. Every `M4 vs M2` comparison must report both parameter counts and full optimisation budgets transparently.

---

## 1. Side-by-Side Architecture and Budget Comparison

| Dimension | Classical Autoencoder (`M2`) — Implemented | Quantum Autoencoder (`M4`) — Proposed (DR-31 Blocked) |
|---|---|---|
| **Module** | `treescreen.anomaly.classical.ClassicalAutoencoder` | `treescreen.quantum.qae.QuantumAutoencoder` (stubbed) |
| **Status** | Implemented & synthetic unit-tested | **BLOCKED BY DESIGN APPROVAL (DR-31)** |
| **Input preprocessing** | Standardised cues `(N, 4)` from `fit_set.fit_views` (`float32`) | Standardised cues `(N, 4)` from `fit_set.fit_views` + fixed `phi = pi * tanh(x / 2)` (`float64`, 0 trainable params) |
| **Architecture** | `Linear(4, 2) -> Tanh -> Linear(2, 4)` | 4 cue-order rotations × 2-layer 4-qubit variational ansatz (proposed `RY` + CNOT ring, trash wires `2, 3`) |
| **Trainable parameters** | **22** (`4×2 + 2 = 10` encoder + `2×4 + 4 = 12` decoder) | **32** (`4 rotations × 8 angles`; 0 trainable encoder parameters) |
| **Loss function** | Mean squared reconstruction error `mean((x_hat - x)^2)` | Local trash-register loss Eq. B: `1 - mean(Pr(q_2=0) + Pr(q_3=0)) / 2` |
| **Optimiser** | `torch.optim.Adam` | `Adam` (DR-55 proposal, awaiting approval) |
| **Learning rate** | `0.01` | `0.05` (DR-55 proposal, awaiting approval) |
| **Training steps / epochs** | `200` epochs (full batch over `fit_views`) | `200` steps per rotation (DR-55 proposal, full batch over `fit_views`) |
| **Number of restarts** | `1` | `1` (DR-55 proposal; multi-restart configurable via `n_restarts`) |
| **Initialisation method** | PyTorch default `nn.Linear` uniform `(-1/sqrt(in_features), +1/sqrt(in_features))` | Gaussian `N(0, 0.1^2)` seeded from `seed` (DR-55 proposal, citing Zhang et al. [20]) |
| **Stopping criteria** | Fixed `200` epochs (no early stopping) | Max `200` steps + optional early stopping (`patience=25`, `tol=1e-6`) |
| **Random seeds** | Controlled via `fit(fit_set, seed=...)` using `torch.random.fork_rng` | Derived deterministically per rotation from central `seed` via `derive_seed` |
| **Execution mode** | Exact deterministic float32 CPU forward/backward pass | Training: analytic statevector (`shots=None`); Eval: analytic + `10,000` primary / `1,000` & `5,000` sensitivity shots |
| **Total gradient updates** | `200` steps × 1 network = `200` updates | `200` steps × 4 independent rotations = up to `800` circuit-family updates |

---

## 2. Procedural Differences and Why Capacity Is Not Equal

1. **Parameter count mismatch (32 vs. 22):**
   - `ClassicalAutoencoder` uses a 2-unit tanh bottleneck (`10 + 12 = 22` parameters) that reconstructs all 4 cues jointly in one forward pass.
   - The QAE trains 4 separate 8-parameter circuits (32 parameters total) because a single two-layer 4-qubit circuit exhibited a positional blind spot on qubit 3 in the PDF's prototype note (DR-05).
2. **Optimisation landscape & learning rate:**
   - Classical MSE on standardised Euclidean vectors has a different gradient scale than quantum probability-amplitude derivatives bounded in `[0, 1]`. Using identical learning rates (`0.01` vs `0.05`) or identical step counts does not guarantee equal convergence speed.
   - If the lead approves tuning `learning_rate` / `steps` in inner CV under DR-61, **equal hyperparameter search budgets** must be given to M2 and M4 rather than tuning M4 more heavily.
3. **Post-fit percentile calibration:**
   - Both detectors are calibrated identically onto `[0, 1]` using Phase 3's `PercentileScorer` on disjoint `fit_set.heldback_views`, ensuring the `DynamicGate` receives identically scaled `rho` inputs.
   - Additionally, the QAE applies an internal per-rotation percentile step over `fit_views` before taking `max_k` (Contract C3).

---

## 3. Open Decisions Recorded Here

| DR ID | Decision Question | Options | Recommendation | Status |
|---|---|---|---|---|
| **DR-54** | Training-budget parity protocol | (a) Fixed default budgets (`200` steps each) with both param counts disclosed; (b) Inner-CV equal-trials hyperparameter budget for both M2 and M4 | **(b)** for final Phase 5 evaluation + always disclose 32 vs 22 params (`KI-03`) | **OPEN — awaiting Lead approval** |
| **DR-55** | Quantum optimiser & initialisation | Optimiser: `Adam` vs `L-BFGS` vs `SGD`; Init: Gaussian `N(0, 0.1^2)` vs uniform `[-pi, pi]` | **`Adam` (`lr=0.05`, `steps=200`, `n_restarts=1`) + Gaussian `N(0, 0.1^2)`** | **OPEN — proposal awaiting Lead approval** |
