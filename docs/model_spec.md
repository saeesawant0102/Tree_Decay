# Multi-view models M0–M4 (K2, K4, K7)

Status: implemented and tested on synthetic data only. The architecture is locked (DR-07 to DR-09). The settings marked *proposal* need team approval before registration.

| File | Content |
|---|---|
| `src/treescreen/models/multiview.py` | `MultiViewNet` (the network) and `weighted_bce` (Eq. D) |
| `src/treescreen/models/step0_multiview.py` | `MultiViewModel`: the network behind the shared `TreeModel` interface |
| `src/treescreen/models/registry.py` | Names for the command line, and `make_multiview_spec` for tuning |
| `configs/model.yaml` | Settings (MASTER §17 starting values) |

## 1. Which model is which

| Model | Source of the anomaly score ρ | Detector parameters |
|---|---|---|
| M0 | none, no gate | – |
| M1 | Mahalanobis distance | 0 |
| M2 | classical autoencoder 4→2→4 | 22 |
| M3 | unentangled control | 0 |
| M4 | quantum autoencoder (DR-31) | 32 |

All five share every layer. M1–M4 add the same gate, with 8 more parameters (γ and δ, four each). The gate starts at exactly 1, so an untrained M1–M4 equals M0. A test checks this.

## 2. Data flow and shapes

`B` trees, 6 view slots, 4 cues in the order of the feature manifest.

| Step | Shape |
|---|---|
| Standardised cues `x`, quality `q` | `(B, 6, 4)` |
| View mask, ρ | `(B, 6)` |
| Gate: `z = x · (1 + tanh(γρ + δq))` | `(B, 6, 4)` |
| Add mask and the tree's lean `(t_x, t_y)` | `(B, 6, 7)` |
| Circular Conv1D over the bearings, ReLU encoder | `(B, 6, 32)` |
| Attention over usable views, weighted sum | `(B, 32)` |
| Add covariates `u` (height, DBH, genus, leaf type) → MLP → sigmoid | `(B,)` |

## 3. Rules

1. **Usable view:** `mask` is true *and* all four cues are present. M0 follows the same rule, so M0 and M1–M4 always see the same views.
2. **Tree without a usable view:** it still gets a score, from the covariates alone, because the interface requires one for every test tree.
3. **Detector:** fitted by `fit_sound_detector` on sound training trees only; its percentiles come from other sound training trees held back for that purpose.
4. **Epochs:** the training trees are split again by whole groups (the plan's inner folds). Scaling and detector are refitted inside each split. The median best epoch is used for the final networks.
5. **Final score:** mean output of 10 class-balanced networks with different seeds. It is a score for ranking, **not a probability** (§6). With `calibrate: true` the model returns Platt-scaled probabilities instead, for a separate run that reports the Brier score and reliability.
6. **M4 on real data:** refused with `PermissionError` until DR-31 is approved.

## 4. Choices that need approval

| Item | Proposal |
|---|---|
| DR-52, view with a missing cue | View is not used. See the DR-73 remark in `docs/analysis_plan_v1.md` §12.5 |
| DR-53, gate | γ and δ learned, start at 0, own learning rate 0.02 (§6), applied to standardised cues; ρ is a constant input |
| DR-58, cue scaling | Mean and SD of all usable views of the training trees |
| DR-59, class weights | `n / (2 n₁)` and `n / (2 n₀)` |
| DR-60, calibration | Rank on the uncalibrated score; report calibration from a separate calibrated run (§6) |
| DR-61, tuning grid | **Open.** The registered names run one fixed setting. B1-cov, B1, B2 and M0–M4 need the same number of candidates |

## 5. Interface for the other streams

```python
from treescreen.models import MultiViewModel, make_multiview_spec

model = MultiViewModel("M2").fit(train)   # train: TrainData
scores = model.score(test)                # test: TestData -> Series, higher = more likely decayed
model.metadata()                          # settings, epochs, gate values; no tree IDs

spec = make_multiview_spec("M2", [{"view_hidden": 16}, {"view_hidden": 32}])
```

From the command line, for I2 (add `--shuffle global`):

```bash
python scripts/20_run_cv.py --bundle <BUNDLE_DIR> --out outputs/<run_id> --run-id <run_id> \
  --model treescreen.models:B1cov --model treescreen.models:M0 --model treescreen.models:M1 \
  --model treescreen.models:M2 --model treescreen.models:M3 --model treescreen.models:M4 \
  --evaluate
```

## 6. What the synthetic study showed

`scripts/30_model_sanity_study.py` makes invented data of the real study's size (143 trees, 31 groups, 39 decayed) and runs 5-fold grouped cross-validation. **Synthetic data, not a scientific result.**

| Model | No signal (16 data sets): ROC-AUC, mean ± SD | Cue signal added (6 data sets): ROC-AUC | Cue signal added: recall at 30 % budget |
|---|---|---|---|
| B1-cov | 0.483 ± 0.077 | 0.473 | 0.30 |
| M0 | 0.488 ± 0.043 | 0.658 | 0.48 |
| M1 | not run | 0.675 | 0.48 |
| M2 | 0.487 ± 0.045 | 0.675 | 0.48 |
| M3 | not run | 0.676 | 0.48 |
| M4 | 0.486 ± 0.044 | 0.675 | 0.48 |

The models stay at chance when there is nothing to find, and find a cue signal that the covariates do not carry. The signal was put there on purpose, so its size says nothing about real trees.

Three points came out of earlier runs of this study and changed the design:

1. **Calibrated scores must not be ranked across folds.** With Platt scaling, M0 averaged an AUC of 0.40 on data without signal. A calibrated score carries the decay rate of its training folds, and that rate is high exactly when the test fold has few decayed trees. The uncalibrated score of the same networks gave 0.49. B1-cov had the same fault (0.445 over 60 data sets; 0.480 once class-balanced), so the registered baselines are class-balanced too. `Stage1Baseline` keeps its old behaviour unless `class_weight="balanced"` is passed.
2. **The gate needs its own learning rate.** At the common rate of 0.001 its parameters stayed below 0.1, and M1–M4 were M0 in all but name. At 0.02 they reach about 0.6.
3. **M4 and M2 are still almost the same model here.** Their AUCs differed by at most 0.012 in any data set, with a standard deviation of 0.002 (signal) and 0.005 (no signal). The −0.05 non-inferiority margin is more than ten times that. A passed test would therefore say little by itself; report `M2 − M0` and `M4 − M0` with it. These invented data contain nothing for an anomaly gate to use, so the real data may behave differently.

