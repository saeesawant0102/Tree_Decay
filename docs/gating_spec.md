# Dynamic Reliability Gate Specification — DR-53 & Contract C4

| Field | Value |
|---|---|
| Decision Register IDs | **DR-07** (LOCKED gate equation), **DR-11** (LOCKED M0–M4 contrasts), **DR-52** (OPEN thermal-excluded handling), **DR-53** (OPEN parameterisation & detachment) |
| Implementation | `src/treescreen/gating/gate.py`, `src/treescreen/gating/gated_features.py` (reusing `treescreen.anomaly.gate`) |
| Configuration | `configs/gate.yaml` |
| Consumed by | Phase 5 multi-view neural model (`Contract C4 -> Contract C5`) |

---

## 1. Mathematical Gate Equation (Locked — DR-07)

For tree view $v \in \{0, \dots, V-1\}$ and cue $j \in \{0, 1, 2, 3\}$ in `CUE_ORDER = ("a", "s", "lambda", "tau")`:

$$g_{vj} = 1 + \tanh(\gamma_j \rho_v + \delta_j q_{vj}) \in (0, 2)$$

$$z_{vj} = g_{vj} \cdot x_{vj}$$

where:
- $x_{vj}$ is the input cue value (see §6 for standardisation under DR-53),
- $\rho_v \in [0, 1]$ is the fold-local calibrated anomaly percentile for view $v$ (`higher = more anomalous`, DR-15),
- $q_{vj} \in [0, 1]$ is the per-cue reliability quality score (`1 = best`, `0` where cue is invalid, DR-43/44),
- $\gamma \in \mathbb{R}^4$ is the anomaly-score gate parameter vector,
- $\delta \in \mathbb{R}^4$ is the cue-quality gate parameter vector,
- $g_{vj} \in (0, 2)$ is the multiplicative dynamic gate (`g = 1` when $\gamma = \delta = 0$), and
- $z_{vj}$ is the gated feature passed to the multi-view model.

---

## 2. Contract C4 Interface and Tensor Shapes

Implemented in `treescreen.gating.gate.DynamicGate` (re-exporting `treescreen.anomaly.gate.DynamicGate` for single-source class identity):

```python
class DynamicGate(torch.nn.Module):
    def __init__(self, n_cues: int = 4, learn_gamma: bool = True, learn_delta: bool = True): ...
    def forward(
        self,
        x: torch.Tensor,     # (B, V, 4) float32
        rho: torch.Tensor,   # (B, V)    float32 in [0, 1] on valid views
        q: torch.Tensor,     # (B, V, 4) float32 in [0, 1] on valid views
        mask: torch.Tensor,  # (B, V)    bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # returns (z, g), both shape (B, V, 4)
```

| Tensor | Shape | Dtype | Range / Rule |
|---|---|---|---|
| `x` | `(B, V, 4)` | `float32` | Finite on `mask == True`; may be `NaN` on `mask == False` |
| `rho` | `(B, V)` | `float32` | Finite and in `[0, 1]` on `mask == True`; may be `NaN` on `mask == False` |
| `q` | `(B, V, 4)` | `float32` | Finite and in `[0, 1]` on `mask == True`; `0` where cue invalid |
| `mask` | `(B, V)` | `bool` | `True` = usable view |
| **`z` (output)** | `(B, V, 4)` | `float32` | `g * x` on valid views; **strictly `0.0`** where `mask == False` |
| **`g` (output)** | `(B, V, 4)` | `float32` | `1 + tanh(gamma * safe_rho + delta * safe_q) in (0, 2)` |

---

## 3. M0–M4 Model-to-Detector Mapping

Implemented in `treescreen.gating.gated_features.build_gated_inputs_for_model` and `MODEL_DETECTOR_MAP`:

| Model ID | Detector Key | Gate Behaviour | Status |
|---|---|---|---|
| **`M0`** | `"none"` | Identity gating: `g = 1`, `z = x` on `mask == True`, `z = 0` on `mask == False` | Available |
| **`M1`** | `"mahalanobis"` | `DynamicGate` using fold-local Mahalanobis `rho` | Available |
| **`M2`** | `"classical_ae"` | `DynamicGate` using fold-local 4→2→4 Classical AE `rho` (primary comparator) | Available |
| **`M3`** | `"unentangled"` | `DynamicGate` using fold-local unentangled control `rho` | Available |
| **`M4`** | `"quantum_ae"` | `DynamicGate` using fold-local QAE `rho` | **BLOCKED BY DR-31** (wiring ready) |

`M1`–`M4` differ **only** in the detector supplying `rho`. No detector outputs are combined or averaged.

---

## 4. Missing-View Behaviour and Masking

- When `mask[b, v] == False`, `x`, `rho`, and `q` may contain `NaN` in upstream tables (`FeatureTables.view_matrix` sets `X` to `NaN` and `Q` to `0` on absent slots).
- `DynamicGate.forward` validates finiteness and `[0, 1]` bounds **only** where `mask == True`, then replaces masked entries with `0.0` (`torch.where`) before computing `g` and `safe_x * g`.
- Therefore:
  1. Masked views produce exact `z[b, v, :] == 0.0`.
  2. Masked views produce **zero gradients** with respect to `x`, `rho`, `gamma`, and `delta` (no `NaN` gradient propagation).

> **Important Contract C2 vs C4 note:** A view can have `mask == True` in `features_views.parquet` while one cue (e.g. `cue_tau` or `cue_lambda`) is `NaN` (`docs/feature_spec.md` §4). Because `DynamicGate` requires valid (`mask == True`) entries of `x` to be finite, the Phase 5 `ViewTensors` builder (`P4-T02`) must define the effective usable-view mask as `mask & all_required_cues_finite` (unless DR-52 specifies a thermal-excluded policy).

---

## 5. DR-53 Open Design Decisions (Explicitly Pending Approval)

| Decision Aspect | Current Code / Proposal (`configs/gate.yaml`) | Alternatives | Technical Consequence | Approval Status |
|---|---|---|---|---|
| **1. `gamma` learnable?** | `learn_gamma: true` (`nn.Parameter`, 4 params) | Fixed constant `gamma` | Matches PDF's 32-scalar accounting (`gamma` counted as 4 learned weights); allows per-cue anomaly sensitivity | **OPEN — proposal awaiting Lead + P5 approval** |
| **2. `delta` learnable?** | `learn_delta: true` (`nn.Parameter`, 4 params) | Fixed `delta` or `delta = 0` | Allows cue quality `q_vj` to modulate gate jointly with `rho_v`; setting `learn_delta=False` disables quality gating | **OPEN — proposal awaiting Lead + P5 approval** |
| **3. Initial values** | `init_gamma = 0.0`, `init_delta = 0.0` | Small random or positive init | Zero init guarantees `g = 1 + tanh(0) = 1.0` (exact identity start, smooth transition from `M0`) | **OPEN — proposal awaiting Lead + P5 approval** |
| **4. Parameter constraints** | Unconstrained real parameters; `tanh` bounds `g in (0, 2)` | Sign-constrained (e.g. `gamma <= 0` so anomalous cues are always down-weighted) | Unconstrained allows model to learn either down-weighting or up-weighting; `tanh` keeps `g` bounded in `(0, 2)` | **OPEN — proposal awaiting Lead + P5 approval** |
| **5. `rho` detachment** | `detach_rho: false` by default in `DynamicGate`, configurable via `detach_rho` flag in `build_gated_inputs_for_model` / `gate_view_arrays` | `detach_rho: true` (stop-gradient on `rho`) | In practice, upstream Phase 3/4 detectors output non-differentiable percentile `rho` tensors (`requires_grad=False`), so `∂rho/∂x = 0` unless an end-to-end differentiable scorer is passed. `detach_rho=True` enforces stop-gradient explicitly per the PDF's gradient note (`MASTER_PROJECT.md` §8.3) | **OPEN — proposal awaiting Lead + P5 approval** |
| **6. Standardisation order** | `standardize_before_gating: true` (standardise `x` on train-fold stats before `z = g * x_tilde`) | Gate raw `x` then standardise `z` | Scaling `x_tilde` around zero means `g * x_tilde` scales deviations symmetrically; gating raw `[0, 1]` cues preserves non-negativity. Must be matched with Person 5's `ViewTensors` (`DR-58`) | **OPEN — proposal awaiting Lead + P5 approval** |

---

## 6. DR-52 Open Decision — Handling Excluded Thermal Cue (`tau`)

If pilot repeatability fails DR-14 and `tau` is excluded (`cue_tau = NaN`, `q_tau = 0`), a four-cue detector / four-qubit QAE cannot simply drop the fourth input without a policy:

1. **Option A (Neutral-value + zero-reliability masking):** Substitute `x_tau = 0.0` (neutral standardised cue mean) and `q_tau = 0.0`, or fit 3-cue classical detectors + 3-qubit QAE circuit.
   - *Consequence for QAE:* Passing constant `0.0` on wire 3 makes `RY(0)|0> = |0>` on one wire across all rotations, altering entanglement utilisation; a 3-qubit QAE would change parameter counts and require a revised circuit spec.
2. **Option B (Explicit 3-cue fallback branch):** Train separate 3-cue classical detectors (`M1–M3`) and flag `M4` as requiring a 3-qubit spec revision if `tau` is dropped.

**Status of DR-52:** **OPEN — awaiting Lead approval before Phase 5 robustness execution.** Currently `SoundViewSet` and `score_views` require all 4 cues finite (fail closed, no silent imputation).

---

## 7. Integration with Phase 5 (`ViewTensors`, Contract C5)

Phase 5 (`models/tensors.py`, `models/multiview.py`) should consume Phase 4 gating as follows:

1. Load `FeatureTables` (`Contract C2`) and call `view_arrays = ft.view_matrix(tree_ids)`.
2. Compute **fold-local** `rho` `(N, V)` for the active training/validation/test partition using the fitted detector + `PercentileScorer` (never globally fitted).
3. Construct the effective usable-view mask: `effective_mask = view_arrays.mask & np.isfinite(view_arrays.X).all(axis=-1)`.
4. Standardise `X` using **training-fold statistics only** (subject to DR-53/DR-58 alignment), fill invalid slots cleanly, and call `gate_view_arrays(view_arrays, model_or_detector="M2", gate=gate, rho=rho, detach_rho=cfg.detach_rho)`.
5. Concatenate `(z, effective_mask.unsqueeze(-1), t_repeated)` to form the `(B, V, 7)` input tensor for `Conv1D(..., padding_mode="circular")`.
