# Phase 3 anomaly interface — draft for joint review

**Status: provisional implementation.** On 2026-12-11 Tanish directed phase 3 work to proceed without waiting for team approval. The choices below are implementation assumptions, not claims of research validation or agreement by other team members. The QAE circuit remains unspecified (DR-31). Source: `MASTER_PROJECT.md` §§14–15, 21, 27.2 and 30.3; Phase 2 handoff and `docs/feature_spec.md`.

## Input and eligibility

- Consume Contract C2 via `load_feature_tables`; cue order is `(cue_a, cue_s, cue_lambda, cue_tau)`. Convert eligible rows to `float64` shape `(N, 4)`. A usable view has `mask == True` **and all four required cues finite**. A true mask alone does not imply finite thermal or lean cues.
- Preserve `tree_id` and `view_id` and validate uniqueness before joining results back. Preserve original row order; invalid rows receive NaN for distance and percentile, not zero. No imputation or thermal-excluded variant is specified here (DR-52).
- Fitting and calibration use only training-fold trees with tomography-confirmed sound labels at the active threshold, subject to the lead's DR-47 definition. Unlabelled, ambiguous, held-out and test trees must never become sound by default.
- Construct `SoundViewSet` with explicit training tree IDs, labels, threshold and seed. Assert membership, eligibility and soundness; fail closed on missing or conflicting labels. Split fit and held-back sound views disjointly as specified by the eventual DR-48 decision. **Grouping and fraction are undecided:** in particular, view-level disjointness alone does not establish tree-level independence. Record IDs and split seed for auditing.

## Detector and calibration contract

```python
class AnomalyDetector(Protocol):
    name: str
    n_trainable_params: int
    def fit(self, fit_set: SoundViewSet, *, seed: int) -> AnomalyDetector: ...
    def distance(self, x: np.ndarray) -> np.ndarray: ...

class PercentileScorer:
    def fit(self, d_heldback: np.ndarray) -> PercentileScorer: ...
    def transform(self, d: np.ndarray) -> np.ndarray: ...
```

`distance` accepts raw C2 cues `(N, 4)` and returns finite non-negative `float64` `(N,)`, larger meaning more anomalous. Standardisation is internal and learned only from fitting views; calibration and evaluation data do not update it. Detector-specific minimum sample requirements, zero-variance handling and invalid input errors must be specified and tested before implementation; never silently fit on another fold.

The percentile reference consists of distances on held-back sound views, computed using the detector fitted on fit views. For each finite distance `d`, `rho = count(reference < d) / len(reference)`: strict inequality, including ties, gives a value in `[0, 1]`. An empty or non-finite reference is an error. The quantum detector follows the specified two stages: its distance is the maximum of per-rotation fitting-reference percentiles; the common scorer then calibrates that distance using held-back sound views. The per-rotation reference must itself be restricted to the relevant fitting fold.

`score_views` returns `view_id`, `detector`, `distance`, `rho`, with invalid rows retained and scores NaN. A production artifact must also retain enough tree/session identity and metadata to trace joins and folds; the exact artifact format is pending joint agreement. Refit every detector, scaler and percentile reference within each CV training partition, including inner folds; never reuse a globally fitted artifact. Record fold identity, training IDs or their fingerprint, threshold, data provenance, configuration and seed. Quantum results additionally record shots, seed, analytic/finite-shot mode and parameter count.

## Unentangled control

The proposed shared convention is `phi = pi * tanh(x_standardised / 2)` and `mu_j = atan2(mean(sin(phi_j)), mean(cos(phi_j)))` from fit views. Classical distance is `mean_j sin²((phi_j - mu_j)/2)` across all four cues. The circuit track proposes `RY(-mu_j)` and the mean probability of measuring 1 across all four qubits. Analytic equivalence must be tested; finite-shot deviation must be measured and reported. Circular means with a vanishing resultant need an explicit jointly agreed error policy before coding.

## Review and handoff questions

1. Lead: approve the sound-label and ambiguity rule for every active tomography threshold (DR-47).
2. Lead and both track owners: decide held-back fraction and grouping, including the minimum number of independent sound trees and failure behavior (DR-48).
3. Both track owners: agree score identity, ordering, duplicate-ID handling, standardisation edge cases, calibration and the unentangled convention above in writing (P3-T01).
4. Lead: resolve remaining relevant choices in DR-49–57 before their dependent work. Circuit design remains separately blocked by DR-31 approval.

## Local implementation choices (2026-12-11)

The initial code uses unambiguous tomography fractions strictly below the active threshold as sound, reserves 25% of eligible sound trees for calibration with a seeded tree-level split (at least one tree on each side), rejects zero-variance cues, and uses diagonal covariance regularization of `1e-6`. The classical autoencoder uses tanh, mean squared error, Adam, 200 epochs and learning rate 0.01; it has 22 parameters. These are configurable or provisional engineering choices, not validated research findings. The gate starts at identity with learnable gamma and delta; it gates the input passed by its caller. No claim is made about the unresolved real-data protocol or the QAE circuit. Tests and full integration must pass before describing phase 3 as complete.

`SoundViewSet.from_tables` requires an explicitly prepared label table with `compromised_fraction` in [0,1] and `quality_ok` boolean. The C1 adapter `prepare_tomography_labels` converts `compromised_pct` in [0,100] and requires the caller to provide a nonempty set of accepted `quality_flag` values; missing and unrecognised flags are rejected. The project has not yet specified those accepted values, and the CLI currently requires a prepared table. The provisional B1/B2 helpers accept finite tree-level feature rows and optional positive weights; a separate provisional median-aggregation helper reports omitted trees. They do not implement imputation or nested CV. B2 averages histogram boosting and random forest probabilities. Fitted transforms and models must not be run across all trees before splitting.

## Required verification

Tests should cover fold leakage and unsound/unlabelled rejection, tree and view split disjointness according to the approved DR-48 rule, finite-input filtering and row alignment, strict percentile ties and bounds, deterministic seeds, train-only scaling, shifted-input direction, and analytic control equivalence. Synthetic tests establish software behavior only; they are not scientific evidence of tree decay detection.
