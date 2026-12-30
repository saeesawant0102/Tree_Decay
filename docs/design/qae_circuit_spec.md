# Quantum Autoencoder (QAE) Circuit Design Specification â€” DR-31

> **Update, 30 December 2026 (K6):** the ring in §8 and §10 is no longer the proposal. It rates views with several abnormal cues as normal. See [`DR-31-qae-circuit.md`](../decisions/DR-31-qae-circuit.md) for the proposed layout and the comparison. The rest of this document still applies.

| Field | Value |
|---|---|
| Decision Register ID | **DR-31** |
| Status | **BLOCKED BY DESIGN APPROVAL** |
| Author | Person 4 (Quantum & Gating Track) |
| Approver Required | Project Lead |
| Methodology Source | `MASTER_PROJECT.md` Â§7 (DR-03, DR-04, DR-05), Â§8.2, Â§15, Â§30.3; PDF Â§V-E, Â§VI-C |
| Target Implementation | `src/treescreen/quantum/circuit.py`, `src/treescreen/quantum/qae.py` (stubbed until approval) |

> **Approval Gate (DR-31):** This document proposes the exact four-qubit Quantum Autoencoder circuit topology for project-lead review. **No final circuit topology may be implemented or trained until DR-31 is explicitly approved.** Until approval, `src/treescreen/quantum/circuit.py` contains only a stub raising `NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")`.

---

## 1. Purpose of the Four-Qubit Quantum Autoencoder

The four-qubit Quantum Autoencoder (QAE) computes a fold-local anomaly score for each usable multi-view tree observation $x_v = [a_v, s_v, \lambda_v, \tau_v]$ relative to tomography-confirmed sound-tree views in the current training partition (DR-03). Its calibrated percentile score $\rho_v \in [0, 1]$ drives the dynamic reliability gate in model **M4**, enabling a controlled comparison against:

- **M0** (no gate / identity),
- **M1** (Mahalanobis gate),
- **M2** (classical `4 -> 2 -> 4` autoencoder gate â€” primary contrast `M4 vs M2`, DR-11), and
- **M3** (unentangled four-qubit control gate).

No quantum advantage is assumed a priori; a null result on `M4 vs M2` is an acceptable scientific outcome.

---

## 2. Four-Qubit Input State

Each circuit acts on four qubits initialized in the computational zero state:

$$|\psi_0\rangle = |0000\rangle = |0\rangle_0 \otimes |0\rangle_1 \otimes |0\rangle_2 \otimes |0\rangle_3$$

using **zero-based wire indexing** `wires = [0, 1, 2, 3]` in PennyLane (corresponding to qubits 1, 2, 3, 4 in one-based notation in `MASTER_PROJECT.md` Â§8.2).

---

## 3. Fixed Input Encoding

Input cues $x_v \in \mathbb{R}^4$ (for views with `mask == True` and all four cues finite) are first standardised using the mean $\mu_{\text{fit}} \in \mathbb{R}^4$ and standard deviation $\sigma_{\text{fit}} \in \mathbb{R}_{>0}^4$ computed **strictly from the fitting sound views** of the active training fold (DR-16):

$$\tilde{x}_{vj} = \frac{x_{vj} - \mu_{\text{fit}, j}}{\sigma_{\text{fit}, j}}, \qquad j \in \{0, 1, 2, 3\}.$$

The standardised cues are mapped deterministically to rotation angles via the **locked fixed encoding** (DR-04):

$$\phi_{vj} = \pi \tanh\!\left(\frac{\tilde{x}_{vj}}{2}\right) \in (-\pi, \pi).$$

- **No trainable encoder is permitted** (DR-04). Introducing a trainable linear/affine pre-encoder creates a trivial zero-loss collapse ($W_e = 0, b_e = 0, \theta = 0 \implies$ every input maps to $|0000\rangle$ with $\mathcal{L} = 0$).
- The encoding is applied by single-qubit $R_Y(\phi)$ gates on each wire from $|0000\rangle$.

---

## 4. Cue-to-Qubit Mapping

The project's canonical cue order is locked in `treescreen.common.constants.CUE_ORDER`:

| Index $j$ | Cue Symbol | Column in `features_views.parquet` | Physical Meaning |
|---:|---|---|---|
| `0` | `a` | `cue_a` | Visible decay-cue trunk area ratio |
| `1` | `s` | `cue_s` | Ground-plane-corrected root-zone sealing ratio |
| `2` | `lambda` | `cue_lambda` | Per-view component of fitted 3D trunk lean (deg) |
| `3` | `tau` | `cue_tau` | Evening-minus-morning trunk thermal residual |

Before rotation ($k = 0$), cue $j$ is placed on wire $j$ (`a -> wire 0`, `s -> wire 1`, `lambda -> wire 2`, `tau -> wire 3`).

---

## 5. Four Cue-Order Rotations

To prevent positional blind spots observed in the PDF's prototype note (where a single two-layer four-qubit circuit barely detected unusual values on one wire, AUC $\approx 0.5$), the QAE evaluates **four independent circuits** indexed by $k \in \{0, 1, 2, 3\}$ (DR-05). Each rotation $k$ permutes the cue-to-qubit assignment so that every cue appears on every wire position (both latent wires `0, 1` and trash wires `2, 3`) across the four circuits.

---

## 6. Exact Cyclic Permutation / Roll Direction

Consistent with `treescreen.anomaly.quantum_math.cue_rotations`, rotation $k$ applies a **cyclic left shift** by $k$ positions (`np.roll(phi, -k, axis=-1)`):

$$\phi^{(k)}_w = \phi_{(w + k) \bmod 4}, \qquad w \in \{0, 1, 2, 3\}.$$

Explicit cue-to-wire table:

| Rotation $k$ | Wire 0 (Latent) | Wire 1 (Latent) | Wire 2 (Trash) | Wire 3 (Trash) |
|---:|---|---|---|---|
| `0` | `a` | `s` | `lambda` | `tau` |
| `1` | `s` | `lambda` | `tau` | `a` |
| `2` | `lambda` | `tau` | `a` | `s` |
| `3` | `tau` | `a` | `s` | `lambda` |

This roll direction **must** remain identical across fitting, calibration, audit, and inference.

---

## 7. Variational Circuit Structure

For each rotation $k \in \{0, 1, 2, 3\}$, the quantum state prior to measurement is:

$$|\psi^{(k)}(v; \theta_k)\rangle = U(\theta_k) \left( \bigotimes_{w=0}^{3} R_Y\!\left(\phi^{(k)}_{vw}\right) \right) |0000\rangle$$

where $U(\theta_k)$ is a **two-layer** variational ansatz (`L = 2`) with **8 trainable angles per rotation** ($\theta_k \in \mathbb{R}^{2 \times 4}$), yielding **$4 \times 8 = 32$ trainable angles total** across the four rotations (DR-05).

---

## 8. Proposed Gate Order for Each Layer *(Awaiting DR-31 Approval)*

For each rotation $k \in \{0, 1, 2, 3\}$:

1. **Encoding block (fixed, 0 trainable parameters):**
   - `qml.RY(phi_k[0], wires=0)`
   - `qml.RY(phi_k[1], wires=1)`
   - `qml.RY(phi_k[2], wires=2)`
   - `qml.RY(phi_k[3], wires=3)`
2. **Variational Layer $l = 0$ (4 trainable parameters + 4 CNOTs):**
   - `qml.RY(theta[k, 0, 0], wires=0)`
   - `qml.RY(theta[k, 0, 1], wires=1)`
   - `qml.RY(theta[k, 0, 2], wires=2)`
   - `qml.RY(theta[k, 0, 3], wires=3)`
   - `qml.CNOT(wires=[0, 1])`
   - `qml.CNOT(wires=[1, 2])`
   - `qml.CNOT(wires=[2, 3])`
   - `qml.CNOT(wires=[3, 0])`
3. **Variational Layer $l = 1$ (4 trainable parameters + 4 CNOTs):**
   - `qml.RY(theta[k, 1, 0], wires=0)`
   - `qml.RY(theta[k, 1, 1], wires=1)`
   - `qml.RY(theta[k, 1, 2], wires=2)`
   - `qml.RY(theta[k, 1, 3], wires=3)`
   - `qml.CNOT(wires=[0, 1])`
   - `qml.CNOT(wires=[1, 2])`
   - `qml.CNOT(wires=[2, 3])`
   - `qml.CNOT(wires=[3, 0])`

---

## 9. Rotation Axis for Every Trainable Parameter

Every trainable parameter $\theta_{k, l, w}$ ($k \in \{0,1,2,3\}$, $l \in \{0,1\}$, $w \in \{0,1,2,3\}$) parameterises a **`RY` rotation** around the $Y$-axis on wire $w$:

- $\theta_{k, 0, w} \mapsto R_Y(\theta_{k, 0, w})$ on wire $w$ in Layer 0,
- $\theta_{k, 1, w} \mapsto R_Y(\theta_{k, 1, w})$ on wire $w$ in Layer 1.

Because the fixed encoding uses $R_Y(\phi^{(k)}_{vw})$ and CNOT is a real orthogonal permutation in the computational basis, restricting trainable gates to $R_Y$ keeps the entire circuit state within the real-amplitude subspace $\mathbb{R}^{16}$ while providing entangling real orthogonal mixing between qubits across two ring-entangled layers (with 8 parameters, it is a hardware-efficient ansatz rather than universal over $SO(16)$, which has dimension 120).

---

## 10. Exact CNOT Connectivity

Each layer applies a directed **4-qubit cyclic ring** of CNOT gates:

$$\text{CNOT}(0 \to 1),\quad \text{CNOT}(1 \to 2),\quad \text{CNOT}(2 \to 3),\quad \text{CNOT}(3 \to 0).$$

- Coupling `(1 -> 2)` directly entangles latent wire `1` with trash wire `2`.
- Coupling `(3 -> 0)` closes the ring between trash wire `3` and latent wire `0`, preventing wire `3` from acting as an isolated sink and allowing information from all four input cues to reach the trash register within two layers.

---

## 11. Trash-Qubit Locations

- **Latent (kept) register:** wires `0` and `1` (zero-based) / qubits `1` and `2` (one-based).
- **Trash register:** wires **`2` and `3`** (zero-based) / qubits **`3` and `4`** (one-based), as specified in `MASTER_PROJECT.md` Â§8.2 and Â§15.

---

## 12. Compression and Reconstruction Interpretation

The variational unitary $U(\theta_k)$ acts as the encoder of a 4-to-2 qubit Quantum Autoencoder. If the encoder compresses sound-tree states onto the 2-qubit latent subsystem (wires `0, 1`), the trash subsystem (wires `2, 3`) is driven toward $|00\rangle_{23}$. Re-preparing fresh trash qubits $|00\rangle_{23}$ and applying $U^\dagger(\theta_k)$ yields a reconstructed 4-qubit state whose overlap with the original input state is proportional to the trash fidelity $F_{vk} = \Pr(q_2 q_3 = 00 \mid v; \theta_k)$. Measuring only the trash register therefore yields the reconstruction-error proxy $1 - F_{vk}$ directly without explicitly executing $U^\dagger$.

---

## 13. Exact Loss Calculation

Training minimises the **local trash-register loss** (`MASTER_PROJECT.md` Â§8.2 Eq. B) separately for each rotation $k \in \{0, 1, 2, 3\}$ over the fitting sound-view set $S$:

$$\mathcal{L}(\theta_k) = 1 - \frac{1}{2|S|} \sum_{v \in S} \sum_{w \in \{2, 3\}} \Pr(q_w = 0 \mid v; \theta_k).$$

(In one-based indexing, the sum runs over $k_{\text{qubit}} \in \{3, 4\}$.)

This local single-qubit marginal loss is implemented independently of circuit execution in `treescreen.quantum.encoding.trash_loss` (reusing `treescreen.anomaly.quantum_math.trash_loss`), where for state probability vector $p \in [0,1]^{16}$ ordered by big-endian computational basis `(w0, w1, w2, w3)`:

- $\Pr(q_2 = 0) = \sum_{idx:\, (idx \,\&\, 2) == 0} p_{idx}$,
- $\Pr(q_3 = 0) = \sum_{idx:\, (idx \,\&\, 1) == 0} p_{idx}$.

---

## 14. Anomaly-Distance Calculation

For any valid view $v$ and rotation $k$:

1. **Per-rotation raw trash distance** (`MASTER_PROJECT.md` Â§8.2 Eq. C):
   $$d_{vk} = 1 - F_{vk}, \qquad F_{vk} = \Pr(q_2 q_3 = 00 \mid v; \theta_k) \in [0, 1].$$
   In big-endian 16-state ordering `(w0, w1, w2, w3)`, both trash bits are zero iff `idx % 4 == 0`, so $F_{vk} = \sum_{m=0}^{3} p_{4m}$.

2. **Per-rotation fitting-set percentile** (`MASTER_PROJECT.md` Â§8.2 item 4, Contract C3):
   $$p_{vk} = \frac{1}{|S|} \sum_{u \in S} \mathbf{1}[d_{uk} < d_{vk}] \in [0, 1],$$
   where $\{d_{uk}\}_{u \in S}$ are the raw distances on the fitting sound views under rotation $k$ (strict inequality `<`).

3. **Combined QAE distance** (Contract C3 `QuantumAutoencoder.distance(x)`):
   $$d_v = \max_{k \in \{0, 1, 2, 3\}} p_{vk} \in [0, 1].$$

4. **Held-back calibration**: The common `PercentileScorer` (Contract C3) is fitted on $\{d_u\}_{u \in S_{\text{heldback}}}$ and maps $d_v \mapsto \rho_v \in [0, 1]$, where higher $\rho_v$ indicates greater anomaly.

---

## 15. Measurement Procedure

At the end of each rotation circuit $k$, the trash register `(wire 2, wire 3)` is measured in the computational ($Z$) basis.

- During training (Eq. B), single-qubit marginal probabilities $\Pr(q_2 = 0)$ and $\Pr(q_3 = 0)$ are evaluated.
- During scoring/evaluation (Eq. C), the joint trash-register computational basis probability $\Pr(q_2 q_3 = 00)$ is evaluated (or computed from `qml.probs(wires=[0, 1, 2, 3])` / `qml.probs(wires=[2, 3])`).

---

## 16. Analytic Statevector Measurement

Training and primary analytic reference evaluation use PennyLane `default.qubit` with `shots=None`:

- `dev = qml.device("default.qubit", wires=4)` (analytic mode).
- Exact marginal probabilities `qml.probs(wires=2)` and `qml.probs(wires=3)` (for Eq. B loss) or `qml.probs(wires=[2, 3])` / `qml.probs(wires=[0, 1, 2, 3])` (for Eq. C distance) are obtained directly from the statevector $|\psi^{(k)}(v; \theta_k)\rangle$ with zero sampling noise.
- Gradients with respect to $\theta_k$ are exact via PennyLane backpropagation (`diff_method="backprop"` on `default.qubit`).

---

## 17. Finite-Shot Measurement Estimator

For finite-shot evaluation (DR-19: primary `10,000` shots; sensitivity `1,000` and `5,000` shots):

- `dev = qml.device("default.qubit", wires=4, seed=seed)` with `qml.set_shots(qnode, shots=N_shots)` (or seeded multinomial sampling from exact analytic probabilities in `treescreen.quantum.shots` / `treescreen.anomaly.quantum_math.finite_shot_estimate`).
- From $N_{\text{shots}}$ projective measurements on trash wires `(2, 3)`, let $N_{00}$ be the count of `00` outcomes. Then:
  $$\hat{F}_{vk} = \frac{N_{00}}{N_{\text{shots}}}, \qquad \hat{d}_{vk} = 1 - \hat{F}_{vk}, \qquad \widehat{\text{SE}}(\hat{d}_{vk}) = \sqrt{\frac{\hat{d}_{vk}(1 - \hat{d}_{vk})}{N_{\text{shots}}}}.$$
- Finite-shot distances are evaluated per rotation $k \in \{0,1,2,3\}$ and combined against the fitting reference distances using `rotation_percentiles`.
- **Analytic and finite-shot outputs are always recorded separately**, with `shots`, `seed`, and `mode` (`"analytic"` vs `"finite_shot"`) in metadata. Finite-shot estimates are simulator results, never hardware results.

---

## 18. Parameter-Count Calculation

| Component | Per Rotation $k$ | Across 4 Rotations ($k=0..3$) | Trainable? |
|---|---:|---:|---|
| Fixed encoding $R_Y(\phi_j)$ | 4 angles | 16 fixed angles | **No (0 trainable)** |
| Layer 0 $R_Y(\theta_{k,0,w})$ | 4 angles | 16 angles | **Yes** |
| Layer 0 CNOT ring | 4 CNOTs | 16 CNOTs | **No (0 trainable)** |
| Layer 1 $R_Y(\theta_{k,1,w})$ | 4 angles | 16 angles | **Yes** |
| Layer 1 CNOT ring | 4 CNOTs | 16 CNOTs | **No (0 trainable)** |
| **Total trainable parameters** | **8** | **32** | **Yes (32 total)** |

This matches the locked requirement of $4 \times 8 = 32$ trainable parameters (`DR-05`).

---

## 19. Training Procedure

Once DR-31 is approved:

1. Validate `fit_set: SoundViewSet` (training-fold tomography-confirmed sound views only, `mask == True`, all 4 cues finite).
2. Fit cue mean and SD on `fit_set.fit_views`; compute fixed angles $\phi$.
3. Generate all 4 cyclic left-shifted cue arrays $\phi^{(k)}$ ($k = 0..3$).
4. For each rotation $k \in \{0, 1, 2, 3\}$ independently:
   - Initialise $\theta_k \in \mathbb{R}^{2 \times 4}$ deterministically from `seed` (derived per rotation from `base_seed`, DR-55 proposal).
   - Optimise $\theta_k$ with analytic statevector execution (`shots=None`) to minimise Eq. B loss $\mathcal{L}(\theta_k)$ over `fit_set.fit_views` for configured steps/learning rate/restarts (optional early stopping on fitting loss plateau).
   - Record loss history and final $\theta_k$.
5. Compute raw distances $d_{uk}$ on `fit_set.fit_views` for all $k \in \{0..3\}$ and store as the fitting percentile reference `(N_fit, 4)`.
6. Expose `fit(fit_set, *, seed)`, `distance(x)` (returning max-over-rotations percentile in `[0, 1]`), and save/load support for trained parameters and metadata.

---

## 20. Reproducibility and Simulator Assumptions

- **Simulator:** PennyLane `default.qubit` (CPU-first, Python 3.11).
- **Training mode:** Analytic statevector (`shots=None`), deterministic given `seed`.
- **Shot evaluation:** Seeded finite-shot sampling (`10,000` primary; `1,000` and `5,000` sensitivity).
- **No hardware execution:** Results are classical quantum-circuit simulations, never quantum-hardware results.
- **Noise:** Ideal noiseless simulation by default; optional generic simulated noise (DR-56) is separated in `src/treescreen/quantum/noise.py` and never invents hardware calibration data.

---

## 21. Proposed Circuit Diagram (Single Rotation $k$)

```mermaid
flowchart LR
    subgraph INIT["Initial State |0000>"]
        W0["Wire 0: |0>"]
        W1["Wire 1: |0>"]
        W2["Wire 2 (Trash): |0>"]
        W3["Wire 3 (Trash): |0>"]
    end

    subgraph ENC["Fixed Encoding (0 trainable)"]
        E0["RY(phi_k[0])"]
        E1["RY(phi_k[1])"]
        E2["RY(phi_k[2])"]
        E3["RY(phi_k[3])"]
    end

    subgraph L0["Layer 0: RY (4 params) + CNOT Ring"]
        R00["RY(theta[k,0,0])"]
        R01["RY(theta[k,0,1])"]
        R02["RY(theta[k,0,2])"]
        R03["RY(theta[k,0,3])"]
        C0["CNOT(0->1, 1->2, 2->3, 3->0)"]
    end

    subgraph L1["Layer 1: RY (4 params) + CNOT Ring"]
        R10["RY(theta[k,1,0])"]
        R11["RY(theta[k,1,1])"]
        R12["RY(theta[k,1,2])"]
        R13["RY(theta[k,1,3])"]
        C1["CNOT(0->1, 1->2, 2->3, 3->0)"]
    end

    subgraph MEAS["Trash Measurement"]
        M2["Measure Wire 2 (q_3)"]
        M3["Measure Wire 3 (q_4)"]
    end

    W0 --> E0 --> R00 --> C0 --> R10 --> C1
    W1 --> E1 --> R01 --> C0 --> R11 --> C1
    W2 --> E2 --> R02 --> C0 --> R12 --> C1 --> M2
    W3 --> E3 --> R03 --> C0 --> R13 --> C1 --> M3
```

---

## 22. Alternatives Considered and Rationale

| Design Aspect | Proposed Option | Alternatives Considered | Rationale for Proposal |
|---|---|---|---|
| **Single-qubit rotation axes** | `RY` in both layers (8 params/rotation) | (a) `RY` in Layer 0 + `RZ` in Layer 1; (b) `RX` + `RY` + `RZ` | With 4 qubits, 2 layers, and the locked budget of **8 trainable angles per rotation** (`DR-05`), each qubit gets 1 trainable gate per layer. Since the input state $\bigotimes R_Y(\phi)|0\rangle$ has purely real amplitudes, `RY` + `CNOT` explores real orthogonal state transformations directly. Switching Layer 1 to `RZ` (which applies phases without changing computational-basis probabilities unless followed by another `RY`/`RX`) would waste Layer 1 parameters right before $Z$-basis trash measurement! |
| **CNOT connectivity** | Cyclic ring `(0->1, 1->2, 2->3, 3->0)` per layer | (a) Linear chain `(0->1, 1->2, 2->3)`; (b) Star `(0->2, 0->3, 1->2, 1->3)` | Linear chain leaves wire `3` with no outgoing CNOT back to kept wires; bipartite star misses `(0->1)` and `(2->3)` intra-register mixing. The 4-CNOT ring couples all adjacent wires symmetrically across both layers, matching standard hardware-efficient ansatzes. |
| **Parameter sharing** | 4 independent $\theta_k$ (`4 Ã— 8 = 32` params) | Shared $\theta$ across rotations (8 params) | Locked by DR-05 (`32` trainable angles total). Independent $\theta_k$ allows each rotation to adapt to the cue placed in its trash register. |
| **Trash measurement** | Local single-qubit marginals for training (Eq. B); joint `00` fidelity for distance (Eq. C) | Global `1 - Pr(00)` for training | Locked by `MASTER_PROJECT.md` Â§8.2 Eq. B and Eq. C; local cost mitigates barren plateaus during training. |

---

## 23. Approval Record (DR-31)

| Item | Status |
|---|---|
| Specification drafted | Complete (2026-12-14, Person 4 / AI coding agent) |
| DR-31 Project Lead Review | **PENDING â€” BLOCKED BY DESIGN APPROVAL** |
| Final circuit implementation in `src/treescreen/quantum/circuit.py` | **BLOCKED** until explicit lead approval above |
