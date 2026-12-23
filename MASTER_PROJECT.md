# MASTER_PROJECT.md — Urban Tree Internal-Decay Screening

> **Document role:** *What the project is, how it works, and what must be built.*
> Companion documents: [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) (what has actually been built and tested) and [`README.md`](README.md) (how to set up, run, test and contribute).

| Field | Value |
|---|---|
| Document version | 0.2.0 (2026-12-11: four-phase plan per CR-2; Phase 2 decisions recorded) — was 0.1.0 initial blueprint |
| Created | 2026-12-06 |
| Technical authority | `Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf` (dated 5 Dec 2026), referred to below as **"the PDF"** |
| Project decisions authority | Project-lead decisions of 2026-12-06 (recorded in §36 Decision Register as *APD*) |
| Team | Person 1 … Person 5 (placeholders; replace later without changing responsibilities). Since CR-2 there are **four phases**: Persons 3 and 4 share Phase 3 (two tracks); Person 5 owns Phase 4 |
| Repository | `<REPO_NAME>` at `<GITHUB_URL_PENDING>` (see DR-68) |
| Python | 3.11, CPU-first |

---

## 0. How to read and use this document

### 0.1 Evidence vocabulary (used in all three documents)

Every capability is described using **exactly one** level of the evidence ladder. A higher level never implies a lower level was skipped, and a passing synthetic test is never scientific validation.

| Level | Meaning | Who may assert it |
|---|---|---|
| **PLANNED** | Specified in a document; no code exists | Anyone |
| **IMPLEMENTED** | Code exists in the repository and was inspected | Phase owner, confirmed by reviewer |
| **UNIT-TESTED** | Unit tests exist, were run, and passed (output observed) | Phase owner with test log |
| **INTEGRATION-TESTED** | Interface to adjacent phase exercised by a passing test | Phase owner + consuming phase owner |
| **SYNTHETIC-VERIFIED** | Pipeline runs end-to-end on *synthetic* data only | Phase owner |
| **REAL-IMAGE-VERIFIED** | Ran on actual tree images/thermal files, outputs inspected | Phase owner + lead |
| **LABEL-VALIDATED** | Compared with tomography-confirmed labels | Person 5 + lead |
| **HELD-OUT EVALUATED** | Evaluated on held-out street blocks / wards under the protocol of §19 | Person 5 + lead |

Only **HELD-OUT EVALUATED** results on **real** data may be described as findings about the methods. Synthetic runs only show that code executes.

### 0.2 Phase and file status vocabulary

Phase status: `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `IMPLEMENTED`, `TESTED`, `COMPLETED`.
`COMPLETED` requires the full handoff checklist of §27.4 — code existing is never sufficient.

Pending-information status: `PENDING REAL-DATA CONFIRMATION`, `BLOCKED BY DESIGN APPROVAL`, `PLANNED — BLOCKED BY …`.

### 0.3 Precedence rules (for people and agents)

1. **The actual repository (code and observed test results) outranks `IMPLEMENTATION_STATUS.md`.** If they disagree, trust the repository and correct the status document.
2. **The PDF outranks this document** on research methodology. If this document and the PDF disagree, record the conflict in §36/`IMPLEMENTATION_STATUS.md` §5.6; do not silently resolve it.
3. Later *approved* decisions supersede earlier ones only if explicitly recorded in the Decision Register.
4. Anything the PDF does not specify is a **design decision** with an owner (see §36). Do not present design decisions as established research.

---

## 1. Project overview

This project builds a **screening and inspection-prioritisation system** for urban trees. From multi-view RGB images, thermal images captured at about 08:30 and 18:30, and tree/site covariates, it computes four physically grounded cue descriptors per view, scores how unusual each view is relative to *tomography-confirmed sound trees* (four detector variants, including a four-qubit quantum autoencoder), uses that anomaly score to dynamically weight the cues, and feeds a multi-view neural model that ranks trees by probability of significant internal decay.

**The system prioritises trees for arborist inspection. It must never certify a tree as safe.** Any tree with a severe visible defect goes to an arborist regardless of model score (PDF, Algorithm 4, step 9).

**Primary prediction target (locked):** `y = 1` if tomography shows ≥ 30 % compromised cross-sectional area, else `y = 0`. The 20 % and 40 % thresholds are sensitivity analyses only. Monsoon tree failure is a secondary *exploratory* outcome.

**Honest state of the project (as of 2026-12-06):**
- The PDF reports a first Python prototype of Algorithms 1–4 with 11 passing unit tests, run end-to-end on made-up data. **Status here: REPORTED, UNVERIFIED — SOURCE CODE NOT AVAILABLE FOR INSPECTION.**
- No real image, thermal, tomography or inspection-rating data has been confirmed available. All such items are **PENDING REAL-DATA CONFIRMATION**.
- The exact QAE circuit gate layout is **BLOCKED BY DESIGN APPROVAL** (DR-31).

---

## 2. Research motivation

Per the PDF's claim check (civic reporting, outside the IEEE/top-conference reference list; verify original sources before any publication):

- Mumbai recorded 655, 687, 653 and 855 tree falls in 2022–2025, and 830 falls between 22 June and 6 July 2026, 480 of them on private premises. The PDF notes that the yearly figures must be confirmed to cover the same season before being compared.
- The PDF lists three deaths in 30 June–6 July 2026 (cite its reference [10] of the *proposal*, not [13]).
- The city was reported to lack an arborist; BMC has since been reported working with an arborist firm starting with 5,000 trees in Bandra West, and a new tree census began in May 2026. These are *possible* label sources and collaborations, **not confirmed project data**.

Arborists cannot inspect every tree. A cheap, camera-based screen that ranks trees for tomography and expert inspection could focus limited capacity.

## 3. Problem statement

Given, for each tree *i*, a variable number of usable views *v = 1…V* (azimuths θ_v, usable mask m_v), cue vectors **x_v** = [a, s, λ_v, τ], cue-quality vectors **q_v**, and tree/site covariates **u**, estimate the probability that tomography would show ≥ 30 % compromised cross-section, and rank trees so that a limited inspection budget *b* captures as many truly decayed trees as possible (weighted for non-uniform tomography sampling).

## 4. Research gap

Suggested gap statement (PDF): *"In the recent IEEE and top-conference literature examined, we found no study that validates multi-view, street-level visual, geometric and thermal cues of urban trees against tomography-measured internal decay. It is also untested whether an anomaly score learned from sound trees improves the weighting of those cues, and whether a quantum implementation adds anything over simple classical scores."*

Caveats from the PDF: the search was a targeted narrative review, not systematic. Evidence on thermal imaging for trunk decay, visible defects vs failure, and Mumbai tree falls lives mostly in arboriculture/forestry/hazard journals and civic reporting, outside the venue rule. **A systematic IEEE Xplore search is required before claiming novelty.**

## 5. Objectives

| ID | Objective | Type |
|---|---|---|
| O1 | Build a reproducible multi-view dataset pipeline (RGB, thermal, metadata, tomography labels, sampling probabilities) | Core |
| O2 | Extract the four cue descriptors, masks and quality scores per view | Core |
| O3 | Implement four anomaly detectors fitted only on training-fold tomography-confirmed sound views | Core |
| O4 | Implement the dynamic reliability gate `g = 1 + tanh(γρ + δq)` | Core |
| O5 | Implement the multi-view model and nested-CV training with weighted BCE | Core |
| O6 | Evaluate B0–B3 and M0–M4 under street-block CV and leave-one-ward-out; report recall at inspection budget, precision, PR-AUC, Brier, calibration, paired bootstrap CIs | Core |
| O7 | Robustness: no thermal, missing views, finite shots, noise, species groups | Core |
| O8 | Inspection-priority ranking output with explicit non-certification statement | Core |
| O9 | Monsoon failure / time-to-event analysis | Exploratory |
| O10 | Uncertainty-based gate, ADBench detectors, VGGT lean, radar, other quantum designs, hardware | Optional / future |

A **null result for the quantum gate is an acceptable and expected possible outcome** (PDF: "Plan for a null result and report it"). Optional work must never delay O1–O8.

---

## 6. Literature review summary

Source: the PDF (targeted narrative review; IEEE journals and top conferences, mostly 2022–2026). The PDF states that references were only **partly verified** (abstracts, index records, some full text as noted per entry); read the full papers before submission. **No source outside the PDF's 21 references is introduced here.** Reference numbers below are the PDF's *new* reference list (see Appendix D).

| Theme | Key findings | Implication for this project |
|---|---|---|
| Radar for trunks/roots [1]–[5] | Radar can image internal trunk defects and roots; [2] reported 91.4 % accuracy on 20 fresh-cut trunks, found the defect in 3 of 4 scans of a cavity tree, and raised false alarms in 18.75 % of 16 healthy-tree scans | Candidate second reference measurement; living-tree evidence small. Optional extension |
| Thermal/multispectral [6], [7] | GreenScan: weak canopy-temperature vs health-record correlation (r = 0.28; NDVI r = 0.54), sensitive to angle/weather/sun, manual registration; target was canopy health, not trunk decay. CMX fuses RGB-thermal for segmentation | **Nothing supports τ as a decay cue; it must be established in the pilot** |
| Street imagery & geometry [8]–[12] | Auto Arborist: genus recognition, no defect labels, performance loss across cities, dataset no longer offered (design template only). Reconstructed bands did not significantly improve segmentation. Mask2Former [10], SAM [11] are practical segmenters; VGGT [12] a candidate 3D lean estimator. None validated for these tree measurements | Segmentation and lean must be validated against manual references |
| Tabular failure risk [13], [14] | Tree-based models still ahead of deep nets on medium tabular data (~10,000 samples) | B2 (boosting + RF) is a serious baseline the multi-view net must beat |
| Dynamic fusion [15], [16] | Per-sample reliability weighting is established | Contribution is application to tree screening and the gate signal; uncertainty-gate comparator is optional |
| Anomaly detection [17], [18] | Learning from normal examples is established; many detectors should be compared | Quantum score is compared against Mahalanobis, classical AE, and unentangled control |
| Quantum AE & trainability [19]–[21] | QAE comparable to neural AEs with fewer parameters on IT-telemetry-like data; Gaussian initialisation can avoid vanishing gradients; trainability vs dequantisation | No reason to expect a four-qubit advantage on tree cues |

---

## 7. Finalized methodology (protected)

The following are **locked** (Decision Register DR-01 … DR-18). Changing any requires the Change Control procedure in §32.6.

1. Primary binary tomography target at 30 % (DR-01); 20 %/40 % sensitivity (DR-02).
2. Anomaly detectors fitted on **training-fold tomography-confirmed sound-tree views only** (DR-03).
3. Fixed quantum input encoding `φ_j = π·tanh(x_j/2)`; **only circuit angles trainable** (DR-04).
4. **Four cue-order rotations**, 8 angles each, 32 total, combined by max percentile (DR-05).
5. **Unentangled control reads all four cues** (DR-06).
6. Gate `g_vj = 1 + tanh(γ_j ρ_v + δ_j q_vj)`, `z_v = g_v ⊙ x_v` (DR-07).
7. Multi-view architecture (DR-08), weighted BCE with 1/p and class weights (DR-09).
8. Five outer street-block folds + leave-one-ward-out (DR-10).
9. B0–B3, M0–M4; primary contrast **M4 vs M2**; gating overall **M4 vs M0** (DR-11).
10. Primary metric: weighted recall within top-*b* budget; *b* fixed after pilot prevalence; default 10 % (DR-12).
11. Prioritisation only; never certify safety; severe visible defect → arborist regardless of score (DR-13).
12. If thermal repeatability is unacceptable, τ is excluded from the primary model (DR-14).

## 8. Mathematical formulations

**Notation.** Tree *i*; views *v = 1…V* (V_max = 6); azimuth θ_v; mask m_v ∈ {0,1}; cue vector x_v = [a_v, s_v, λ_v, τ_v] (fixed order, 4 cues); cue-quality q_v ∈ [0,1]^4 *(range/direction is a design decision, DR-43)*; covariates u; sampling probability p_i; label y_i.

### 8.1 Descriptors (PDF Algorithm 1)

$$a_v = \frac{A_{\text{cue}}}{A_{\text{trunk}}},\qquad s_v = \frac{A_{\text{seal}}}{A_{\text{ann}}}\ \text{(ground-plane corrected)}$$

$$\tau_v = (T_{\text{trunk}}-T_{\text{ref}})_{18{:}30}-(T_{\text{trunk}}-T_{\text{ref}})_{08{:}30}$$

κ_v = signed trunk angle from vertical in the image.

**Eq. A — multi-view lean fit (one 3D lean vector per tree):**

$$\hat t=\arg\min_{t}\sum_v m_v\Big(\tan\kappa_v-\big(-t_x\sin\theta_v+t_y\cos\theta_v\big)\Big)^2,\qquad \lambda=\arctan\lVert\hat t\rVert$$

Needs ≥ 2 usable, **non-opposite** views (design matrix of rank 2); assumes roughly straight trunk, level camera, no lens distortion. λ_v = component of lean seen in view v (exact formula: DR-43). Real-world error is untested (the PDF's simulated pinhole test reported error < 0.2°, which is a PDF-reported simulation result only).

### 8.2 Anomaly detectors (PDF Algorithm 2, fitted on training-fold sound views)

1. Standardise each cue with mean and SD of the fitting sound views (DR-16).
2. **Mahalanobis:** d_v = Mahalanobis distance of x_v.
3. **Classical AE:** 4 → 2 → 4; d_v = reconstruction error.
4. **Quantum AE:** fixed angles `φ_j = π tanh(x_j/2)`; for k = 0…3, rotate cue-to-qubit order by k; state `U(θ_k) RY(φ) |0000⟩`; train θ_k only; `d_vk = 1 − F_vk`; `p_vk` = percentile of d_vk among fitting views; `d_v = max_k p_vk`.

**Eq. B — local training loss** (S = fitting sound views; qubits 3 and 4 are trash, **1-indexed**, i.e. PennyLane wires 2 and 3):

$$\mathcal L(\theta)=1-\frac{1}{2|S|}\sum_{v\in S}\sum_{k\in\{3,4\}}\Pr(q_k=0\mid v;\theta)$$

**Eq. C — anomaly distance:**

$$d_v=1-F_v,\qquad F_v=\Pr(q_3q_4=00\mid v;\theta)$$

5. **Unentangled (closed form):** `μ_j` = circular mean of `φ_j` over sound views; 

$$d_v=\frac1{4}\sum_{j=1}^{4}\sin^2\!\Big(\frac{\phi_{vj}-\mu_j}{2}\Big)$$

6. **Percentile scale (all four detectors):** `ρ_v` = fraction of **held-back sound views** with d below d_v ∈ [0,1]; **higher ρ = more anomalous** (DR-15).
7. **Audit:** add +3 and −3 SD to one cue at a time in held-back sound views; record the AUC for detecting the shift; minimum acceptable AUC (PDF example 0.8) set in advance (DR-51).

### 8.3 Gate and multi-view model (PDF Algorithm 3)

$$g_{vj}=1+\tanh(\gamma_j\rho_v+\delta_j q_{vj})\in(0,2),\qquad z_v=g_v\odot x_v$$

Append mask m_v and the **tree-level lean components (t_x, t_y)** (DR-22); then:

```text
H   = circular Conv1D over azimuth (missing views zeroed and flagged)
h_v = ReLU(W_g H_v + b_g)
α   = softmax over usable views of  w'ᵀ tanh(W_a h_v + b_a)
c   = Σ_v α_v h_v
P_i = sigmoid(MLP([c, u_i]))
```

**Eq. D — weighted BCE** (weights 1/p for non-uniform tomography sampling; w for class imbalance):

$$\mathcal L=-\frac{\sum_i p_i^{-1}\big[w_1y_i\log P_i+w_0(1-y_i)\log(1-P_i)\big]}{\sum_i p_i^{-1}}$$

Class weighting distorts probabilities → **calibration is mandatory**.

**PDF-noted gradient correction (analysis note, not an implementation change):** because ρ depends on the input, the derivative of the gated value contains an extra term:
`∂z_{v,k}/∂x̃_{v,j} = (1+γ_kρ_v)δ_{kj} + γ_k x̃_{v,k} ∂ρ_v/∂x̃_{v,j}`. The gate uses one scalar ρ_v for all cues, which affects how γ must be interpreted. Whether ρ is treated as constant during training is DR-53.

### 8.4 Evaluation quantities (PDF Algorithm 4; exact formalisation is DR-62)

- Rank tomographed test trees by predicted risk; budget *b* = inspection capacity (default 10 %).
- **Weighted recall@b** — recall of y = 1 within top-*b*, with 1/p_i weights (proposed: `Σ_{top b} w_i y_i / Σ_i w_i y_i`, w_i = 1/p_i).
- Precision@b, PR-AUC, Brier score, calibration curve.
- **Ceiling:** recall cannot exceed b / prevalence, so *b* is fixed after the pilot estimates prevalence (DR-64).
- Paired bootstrap over **street blocks**; Holm correction for secondary comparisons.

**Sample-size note (PDF, an assumption to test):** at true recall 0.70, 100 positives give ≈ ±0.09 (95 % CI). If 15 % of sampled trees are decayed, that is about 670 tomograms; clustering and sampling weights widen intervals, and detecting small differences between gates may need considerably more. A McNemar-type comparison of models catching 15 % vs 5 % of failures needs ≈ 170 failed test trees (80 % power) — one reason the primary target is tomography, not failure.

---

## 9. Data collection protocol (PDF Algorithm 1)

| Step | Description | Status |
|---|---|---|
| 0 Pilot | 30–50 trees, repeated on ≥ 2 days. Measure test-retest SD of τ, segmentation overlap, tomography repeatability. Set acceptable τ noise **in advance**; if exceeded, drop τ from the primary model | PLANNED — real-data PENDING |
| 1 Tree record | Species, DBH, height, crown size, pit size, excavation and pruning history, wind exposure | PLANNED |
| 2 Per view | If blocked: m_v = 0. Else capture RGB and thermal at ~08:30 and ~18:30; log weather, sun, wetness, capture distance | PLANNED |
| 3 Sampling | Stratify by species group, visible cue, sealing level; draw random tomography sample per stratum; store p_i | PLANNED |
| 4 Tomography | Before monsoon, **blind to model scores**; drill where tomograms are ambiguous | PLANNED |
| 5 Label | y_i = 1 if compromised fraction ≥ 0.30 else 0 | PLANNED |
| 6 Follow-up | After monsoon record fall/limb failure, date, wind; mark pruned/felled as censored | PLANNED (exploratory) |

**Nominal acquisition convention (APD, DR-21):** six views per tree at 0°, 60°, 120°, 180°, 240°, 300°; azimuth 0 = geographic north, clockwise, range [0°, 360°); view count and convention configurable in `configs/dataset.yaml`; missing views are *masked*, never fabricated.

**Unlabelled trees (APD, DR-28):** trees without tomography labels are **not** supervised training examples and are **not** used for sound-tree anomaly fitting. They may be used for inventory, preprocessing, segmentation development and clearly separated unsupervised exploration.

## 10. Dataset structure

Large data lives **outside Git** (Google Drive / shared storage) at `$TREESCREEN_DATA_ROOT`. Provisional, versioned layout (schema `0.1.0-provisional`, DR-36):

```text
$TREESCREEN_DATA_ROOT/
├── manifest.yaml                    # dataset_version, schema_version, data_provenance (real|synthetic), checksum file
├── raw/                             # READ-ONLY after ingest
│   ├── rgb/<tree_id>/<session_id>/<view_id>.<ext>
│   └── thermal/<tree_id>/<session_id>/<view_id>_am.<ext>   # ~08:30
│                                     └── <view_id>_pm.<ext>  # ~18:30
├── metadata/
│   ├── trees.csv                    # tree-level metadata
│   ├── views.csv                    # view-level metadata
│   ├── tomography.csv               # labels + p_i
│   ├── inspection_ratings.csv       # OPTIONAL — B0; only genuine ratings
│   ├── followup_events.csv          # OPTIONAL — exploratory failure analysis
│   └── checksums.sha256
├── annotations/                     # manual reference masks / lean measurements (DR-45)
├── interim/                         # Phase 2 masks, crops, QC overlays
├── processed/
│   ├── features_views.parquet       # Phase 2 view-level features
│   ├── features_trees.parquet       # Phase 2 tree-level features
│   └── feature_manifest.json
└── splits/
    └── splits_<schema>_<seed>.json  # Phase 1 split definitions
```

Raw data, metadata and processed features are **always separate**. Run outputs go to `$TREESCREEN_OUTPUT_ROOT` (default `./outputs/`, git-ignored).

## 11. Data schemas (provisional, versioned)

All schema changes are versioned (`schema_version`), recorded in the Decision Register, and communicated to downstream members before merge. Nullable means the value is genuinely unknown/unavailable — **never fabricated**. Where raw formats are unconfirmed, columns are reserved and marked *(pending)*.

### 11.1 `trees.csv` (one row per tree)

| Column | Type | Nullable | Notes |
|---|---|---|---|
| `tree_id` | str | no | unique key |
| `species` | str | yes | scientific/common name as recorded |
| `species_group` | str | yes | used for sampling strata and species robustness |
| `dbh_cm` | float | yes | diameter at breast height |
| `height_m` | float | yes | |
| `crown_size_m` | float | yes | definition (diameter/area) *(pending)* |
| `pit_length_m`, `pit_width_m` | float | yes | pit size |
| `excavation_history` | str | yes | categorical *(pending coding)* |
| `pruning_history` | str | yes | categorical *(pending coding)* |
| `wind_exposure` | str/ordinal | yes | *(pending coding)* |
| `site_type` | str | yes | |
| `street_block_id` | str | no (for supervised use) | **definition PENDING REAL-DATA CONFIRMATION** (DR-35) |
| `ward_id` | str | no (for supervised use) | **definition PENDING** (DR-35) |
| `latitude`, `longitude` | float | yes | private; never committed |
| `severe_visible_defect_flag` | bool | yes | drives arborist override (DR-13) |
| `data_provenance` | enum | no | `real` or `synthetic` |
| `schema_version` | str | no | |

### 11.2 `views.csv` (one row per tree × session × view slot)

| Column | Type | Nullable | Notes |
|---|---|---|---|
| `tree_id` | str | no | FK → trees |
| `session_id` | str | no | capture day/session (pilot repeats use several) |
| `is_primary_session` | bool | no | model training uses primary sessions only (DR-37) |
| `view_slot` | int8 | no | 0…5 (V_max configurable) |
| `view_id` | str | no | `<tree_id>_<session_id>_s<slot>` |
| `azimuth_deg` | float | no | [0,360), north=0, clockwise |
| `capture_timestamp_rgb` | datetime (tz-aware) | yes | |
| `rgb_path` | str (relative to data root) | yes | |
| `thermal_am_path`, `thermal_pm_path` | str | yes | ~08:30 / ~18:30 |
| `thermal_am_timestamp`, `thermal_pm_timestamp` | datetime | yes | |
| `thermal_is_radiometric` | bool | yes | **PENDING** (DR-32); never assume |
| `camera_model_rgb`, `camera_model_thermal` | str | yes | **PENDING** |
| `capture_distance_m` | float | yes | |
| `weather`, `sun_condition`, `wetness` | str / float | yes | logged per view |
| `thermal_ref_description`, `thermal_ref_value` | str / float | yes | T_ref definition **PENDING** (DR-33) |
| `view_available` | bool | no | false ⇒ blocked/unusable (m_v source) |
| `unusable_reason` | str | yes | occlusion, vehicle, wall, blur… |
| `image_quality_flag` | str | yes | |
| `data_provenance`, `schema_version` | | no | |

### 11.3 `tomography.csv` (one row per tomographed tree)

| Column | Type | Nullable | Notes |
|---|---|---|---|
| `tree_id` | str | no | |
| `tomography_date` | date | no | must precede monsoon follow-up |
| `compromised_pct` | float [0,100] | no | compromised cross-sectional area |
| `y_30` | int8 | no | **derived** `compromised_pct ≥ 30`; validated, not hand-entered |
| `y_20`, `y_40` | int8 | no | sensitivity labels, derived |
| `tomography_device`, `tomography_method` | str | yes | **PENDING** (DR-34) |
| `quality_flag`, `ambiguous_flag` | str / bool | yes | |
| `drilling_performed` | bool | yes | |
| `sampling_probability` | float (0,1] | no | p_i; weight = 1/p_i |
| `sampling_stratum` | str | no | species group × visible cue × sealing level |
| `notes` | str | yes | |
| `data_provenance`, `schema_version` | | no | |

### 11.4 Optional tables

- `inspection_ratings.csv` (B0, DR-39): `tree_id`, `rating_value`, `rating_scale`, `rating_source`, `rating_date`, `rater_id` (nullable), `notes`. **Only genuine existing ratings; never synthetic ratings presented as real.**
- `followup_events.csv` (exploratory, DR-67): `tree_id`, `event_type` (fall / limb_failure / none), `event_date`, `wind_speed` (nullable), `censored` (bool), `censor_reason` (pruned / felled / other).

### 11.5 Feature tables (Phase 2 output; Contract C2, §30)

See §30.2 for exact columns, dtypes, units and missing-value rules.

---

## 12. System architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1 - Data (Person 1)"]
        A1["Raw RGB / thermal"] --> A2["Loader + validation"]
        A3["trees / views / tomography CSV"] --> A2
        A2 --> A4["Splits: 5 street-block folds, LOWO, inner folds"]
    end
    subgraph P2["Phase 2 - Features (Person 2)"]
        B1["Segmentation: trunk, cue, annulus, sealed"] --> B2["Descriptors a, s, kappa, tau"]
        B2 --> B3["Common 3D lean fit t_x, t_y"]
        B3 --> B4["Feature tables + masks + quality q"]
    end
    subgraph P3["Phase 3a - Classical track (Person 3)"]
        C1["Mahalanobis"]
        C2["Classical AE 4-2-4"]
        C3["Unentangled closed form"]
        C4["Percentile scorer + audit"]
        C5["B1 logistic, B2 boosting + RF"]
    end
    subgraph P4["Phase 3b - Quantum + gate track (Person 4)"]
        D1["QAE, 4 rotations, 32 angles"]
        D2["Unentangled circuit control"]
        D3["Dynamic gate g = 1 + tanh"]
    end
    subgraph P5["Phase 4 - Model + Evaluation (Person 5)"]
        E1["Multi-view model"] --> E2["Nested CV, calibration"]
        E2 --> E3["B0-B3, M0-M4 evaluation"]
        E3 --> E4["Robustness + inspection ranking"]
    end
    A4 --> B1
    A2 --> B1
    B4 --> C1
    B4 --> C2
    B4 --> C3
    B4 --> D1
    C4 --> D1
    C3 -. "equivalence test" .- D2
    C1 --> D3
    C2 --> D3
    C3 --> D3
    D1 --> D3
    D2 --> D3
    B4 --> C5
    D3 --> E1
    C5 --> E3
    A4 --> E2
```

```mermaid
flowchart TD
    P0["Phase 0 - Project lead: repo skeleton, PDF in docs/reference, prototype reconciliation"] --> P1
    P1["Phase 1 Dataset (Person 1)"] --> P2["Phase 2 Features (Person 2)"]
    P2 --> P3["Phase 3 Anomaly detection (classical + quantum), gating, B1/B2 (Persons 3 + 4)"]
    P3 --> P4["Phase 4 Model + evaluation (Person 5)"]
    P2 -. "trunk bbox for B3" .-> P4
    P1 -. "splits, labels, p_i" .-> P4
```

## 13. End-to-end pipeline

1. **Ingest & validate** (P1): CSVs + images → validated `TreeDataset`.
2. **Splits** (P1): street-block 5-fold, LOWO, inner folds; deterministic from seed.
3. **Features** (P2): segmentation → a, s, κ, τ, lean vector t, masks, quality q, trunk bbox → `features_*.parquet`.
4. **Within every CV training set (outer and inner)**: select tomography-confirmed sound views of *that* training set → fit detectors (P3/P4) → fit percentile scaler on held-back sound views → ρ for all views.
5. **Gate & model** (P4/P5): gated features → multi-view model → weighted BCE → 10-seed average → calibration on validation blocks.
6. **Evaluate** (P5): recall@b, precision@b, PR-AUC, Brier, calibration, paired block bootstrap, Holm; robustness; exploratory failure analysis.
7. **Rank** (P5): final model → inspection ranking with disclaimer and severe-defect override flag.

> **Anomaly scores are never precomputed globally.** They are recomputed inside each CV training set to prevent leakage (see §21). Standalone scripts produce per-fold diagnostics only.

## 14. Classical anomaly detection (Phase 3, classical track)

| Detector | Definition | Key design decisions |
|---|---|---|
| Mahalanobis | d = √((x−μ)ᵀΣ⁻¹(x−μ)) on standardised cues from sound fitting views | covariance regularisation (DR-50) |
| Classical AE | 4 → 2 → 4, d = reconstruction error | activation, loss, optimiser, epochs (DR-49); parameter count recorded (the PDF reports 22, which equals 8 weights + 2 biases in the encoder plus 8 weights + 4 biases in the decoder; confirm against the implemented layers) |
| Unentangled | closed form of §8.2 item 5 | circular mean via `atan2(mean sin φ, mean cos φ)` |

All three expose `fit`, `distance` and plug into the same `PercentileScorer` (§30.3). The sensitivity audit (§8.2 item 7) is implemented once and reused by Phase 4.

## 15. Quantum anomaly detection (Phase 3, quantum track)

**Framework (APD, DR-19):** PennyLane, `default.qubit`. Training: analytic statevector (`shots=None`). Primary finite-shot evaluation: 10,000 shots. Shot sensitivity: 1,000 and 5,000 where feasible. Seeds fixed and configurable. **Hardware execution is not part of the initial scope; hardware noise models are a later optional extension, not an existing capability.** Simulator output must never be described as quantum-hardware output; analytic and finite-shot results must be labelled separately.

**Fixed elements (locked):** 4 qubits; encoding `φ_j = π tanh(x_j/2)` applied as `RY(φ)|0000⟩`, no trainable encoder; 2-layer variational circuit; 8 trainable angles per rotation; CNOT-based entanglement; 4 cue-order rotations (cyclic shift of cue-to-qubit assignment by k = 0…3); 32 trainable angles in total; trash qubits 3 and 4 (1-indexed → wires 2, 3); loss Eq. B; distance Eq. C; per-rotation percentile among fitting views, max over rotations.

**Not established (BLOCKED BY DESIGN APPROVAL — DR-31).** Person 4 must produce `docs/design/qae_circuit_spec.md` containing:

1. Complete gate-level circuit diagram.
2. Exact gate order in each layer.
3. Rotation axis for every trainable parameter.
4. CNOT connectivity.
5. Input encoding and cue-order permutation (including roll direction).
6. Trash-qubit location.
7. Exact measurement procedure (analytic probabilities and finite-shot estimator).
8. Resulting parameter count (must be 8 per rotation, 32 total, or the discrepancy documented and escalated).
9. Unit tests for circuit dimensions, parameter count and loss calculation.

The spec must be **reviewed and approved by the project lead** before the circuit is treated as final. Until then `src/treescreen/quantum/circuit.py` may contain only interface stubs raising `NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")`. Person 4 **may** meanwhile implement and test non-circuit parts (encoding, permutations, loss given probabilities, percentile aggregation, finite-shot estimator, parameter-count bookkeeping, configs).

**Do not** introduce a trainable encoder (re-creates the PDF-identified trivial zero-loss collapse: W_e = 0, b_e = 0, θ = 0 ⇒ every input to |0000⟩, loss exactly 0), and **do not** reduce the four rotations to one circuit (PDF: a single two-layer circuit barely detected unusual values of the cue on qubit 3, AUC ≈ 0.5 — a reported prototype observation on made-up data).

**Unentangled control — two implementations of the same intended control (APD, DR-24):**

| | Person 3 | Person 4 |
|---|---|---|
| Artifact | closed-form scorer + percentile | one-RY-per-qubit circuit reading all 4 qubits |
| Proposed realisation (to confirm by test) | `d = mean_j sin²((φ_j−μ_j)/2)` | apply `RY(−μ_j)` after encoding; `d = mean_j P(q_j=1)` which equals the closed form analytically |
| Test | controlled synthetic inputs | numerical equivalence with Person 3's scorer; finite-shot deviation **quantified and documented**, not called exact |

The measurement convention and score interface must be agreed in writing (`docs/anomaly_interface.md`) by Persons 3 and 4 before integration.

**Parameter budgets (PDF known issue):** QAE has 32 trainable values; the classical AE (4→2→4) has 22. The PDF also notes that the quantum repair was chosen using made-up data. Record both facts and report them with every QAE-vs-AE comparison (DR-54). Parity of optimiser, steps and restarts must be documented.

## 16. Dynamic reliability gating (Phase 3, gating track)

`g_vj = 1 + tanh(γ_j ρ_v + δ_j q_vj)`, `z_v = g_v ⊙ x_v`. M0 = identity (no gate). M1–M4 differ **only** in which detector supplies ρ_v. The gate is a hypothesis to test, not an established benefit (PDF).

Open design decisions: learnability/initialisation of γ_j, δ_j; whether the gated x is standardised; whether ρ is detached from the graph (DR-53). The PDF's 32-scalar accounting counted γ as learned (4 values), so γ learnable is the default proposal, pending approval.

## 17. Multi-view model (Phase 4)

```mermaid
flowchart LR
    X["x tilde: B,V,4"] --> G["Gate g = 1 + tanh(gamma rho + delta q)"]
    R["rho: B,V"] --> G
    Q["q: B,V,4"] --> G
    G --> Z["z: B,V,4"]
    Z --> CAT["concat z, mask, t_x, t_y: B,V,7"]
    M["mask: B,V"] --> CAT
    T["t: B,2 repeated per view"] --> CAT
    CAT --> CONV["Circular Conv1D over azimuth: B,C,V"]
    CONV --> ENC["Shared view encoder ReLU W_g H_v + b_g: B,V,d_h"]
    ENC --> ATT["Attention over usable views"]
    M --> ATT
    ATT --> POOL["c: B,d_h"]
    POOL --> FUSE["concat c, u"]
    U["u: B,D_u"] --> FUSE
    FUSE --> MLP["MLP + sigmoid"]
    MLP --> P["P_i: B"]
```

- **Per-view input channels (proposal, DR-22/DR-23):** 4 gated cues + 1 mask + 2 tree-level lean components = **7**; `(t_x, t_y)` is a tree-level quantity repeated at every view slot so it is not mistaken for per-photograph lean. It is separate from, and must be documented against, the per-view scalar λ_v in x_v (λ_v is the view-seen lean; t is the common 3D direction). Person 5 may instead concatenate t with [c, u] only if documented and approved — the choice and the exact tensor shape must be written in `docs/model_spec.md`.
- **Circular order:** slots ordered by ascending azimuth; slot 5 is adjacent to slot 0 (`padding_mode="circular"`).
- **Missing views:** zeroed and flagged through mask; masked views get −∞ attention logits so α sums to 1 over usable views. A tree with zero usable views is excluded from scoring and reported.
- **All hyperparameters** (kernel size, channels, `d_h`, attention dimension, MLP depth/width, dropout, weight decay, learning rate, epochs) are **configurable** in `configs/model.yaml`; initial values are tunable defaults, **not methodological facts** (DR-23).

Initial (tunable) configuration:

```yaml
# configs/model.yaml — INITIAL VALUES, TUNABLE; selection happens in inner folds only
model:
  n_views_max: 6
  conv:   {kernel_size: 3, channels: 16, padding_mode: circular, n_layers: 1}
  view_encoder: {hidden_dim: 32}
  attention:    {hidden_dim: 16}
  mlp:          {hidden_dims: [32], dropout: 0.1}
train:
  optimizer: adam
  lr: 1.0e-3
  weight_decay: 1.0e-4
  max_epochs: 200
  early_stopping_patience: 20     # uses inner-validation only
  n_seeds: 10                     # PDF: average predictions of 10 seeds
  base_seed: 12345                # configurable
device: auto                      # auto | cpu | cuda ; falls back to cpu
```

## 18. Training methodology

1. For each outer fold, fit anything data-dependent on the outer-training trees only.
2. Tune hyperparameters on **inner folds only**, with an **equal search budget for every model** (B1, B2, B3, M0–M4) (DR-17, DR-61). Outer test folds are never used for selection.
3. Inside each inner/outer training set: select sound views → fit the detector → fit percentile scaler on held-back sound views → compute ρ.
4. Train with Eq. D (weights 1/p_i and w₀, w₁ — DR-59).
5. Average the predictions of 10 seeds; **then** calibrate on validation blocks (method DR-60).
6. Record selected configuration, seeds, data/commit hash in the run manifest.

## 19. Evaluation methodology

| Component | Specification |
|---|---|
| Outer CV | 5 folds grouped by `street_block_id` (DR-10) |
| Spatial generalisation | Leave-one-ward-out. With only 2–3 wards (PDF) this is a small number of folds; report as such |
| Models | B0, B1, B2, B3, M0, M1, M2, M3, M4 (§20) |
| Primary metric | Weighted recall of y = 1 within top-*b* (default 10 %; *b* fixed after pilot prevalence, DR-64) |
| Also report | Precision@b, PR-AUC, Brier score, calibration curve |
| Primary comparison | **M4 − M2**, 95 % CI by paired bootstrap over street blocks |
| Gating overall | M4 − M0 |
| Secondary comparisons | Holm correction; family pre-specified before outer results are viewed (DR-63) |
| Sensitivity | y at 20 % and 40 % |
| Exploratory | Failure recall within budget; time-to-event; labelled exploratory |
| Single predefined hypothesis | Direction of H1 (the PDF notes a one-sided hypothesis vs two-sided test ambiguity) and seed aggregation are predefined (DR-63) |

All evaluation outputs from synthetic data are stamped **"SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"** automatically via `data_provenance` (see §33).

## 20. Baseline comparisons

| ID | Model | Owner | Status | Notes |
|---|---|---|---|---|
| B0 | Existing visual inspection rating | P5 | PLANNED — BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE (DR-39) | No invented/synthetic ratings. If unavailable, report as unavailable with explanation; do **not** substitute another model |
| B1 | Logistic regression on covariates + tree-level cues | P3 | PLANNED | tree-level cue aggregation DR-57 |
| B2 | Boosting + Random Forest ensemble | P3 | PLANNED | the baseline to beat [14]; ensemble composition DR-57 |
| B3 | Pretrained image network on trunk crops + covariates | P5 | PLANNED | backbone/protocol DR-40; same splits; if not completed, remains an outstanding baseline with the exact blocker documented — never silently dropped |
| M0 | Multi-view model, no gate | P5 | PLANNED | |
| M1 | Mahalanobis gate | P3 detector, P4 gate, P5 model | PLANNED | |
| M2 | Classical AE gate | same | PLANNED | primary comparator |
| M3 | Unentangled gate | same | PLANNED | |
| M4 | Quantum AE gate | P4 detector/gate, P5 model | PLANNED — BLOCKED BY DESIGN APPROVAL (DR-31) | |

All covariates are supplied to every model (PDF: baselines were weaker than the literature supports without them).

## 21. Validation and leakage prevention

| ID | Rule |
|---|---|
| L1 | Detectors fitted only on tomography-confirmed sound views of the *current training set* (DR-03). Enforced in code by a `SoundViewSet` constructor that asserts labels, provenance and fold membership |
| L2 | Percentile scale uses held-back sound views disjoint from the detector's fitting views (DR-48) |
| L3 | Standardisation statistics from training data only |
| L4 | Splits grouped by street block; no block appears in both train and test |
| L5 | Hyperparameters tuned in inner folds only; equal budget |
| L6 | Calibration fitted on validation blocks, never test blocks |
| L7 | Unlabelled trees excluded from supervised training and anomaly fitting (DR-28) |
| L8 | Tomography performed blind to model scores; escalation rule independent of models (PDF label-bias warning) |
| L9 | p_i preserved from the sampling design; weights never re-estimated from test data |
| L10 | Scores/features cached only with keys (outer fold, inner fold, detector, seed, config hash) |

## 22. Robustness analysis (Phase 4, with Phase 3 hooks)

| Check | Notes |
|---|---|
| No thermal | τ excluded; how four-cue detectors/gates behave is **undecided** (DR-52): a 4-qubit QAE cannot simply drop a cue without redesign |
| Missing views | randomly drop views; protocol DR-66 |
| Finite shots | 1,000 / 5,000 / 10,000 shots vs analytic |
| Noise | generic simulated noise is proposed core; hardware-calibrated noise models optional later (DR-56) |
| Species groups | recall and false alarms by species and site type (PDF: rare healthy species or odd pits may score high) |
| Gate audit | ±3 SD one-cue-at-a-time AUC (DR-51) |
| Sensitivity thresholds | 20 % / 40 % labels |

## 23. Limitations and assumptions

- Visible external cues and internal decay are **not equivalent**; pretrained segmentation does not identify biological decay.
- τ has no supporting literature as a decay cue; it must prove itself in the pilot. Ordinary JPEG thermal images do **not** provide calibrated temperatures; if radiometric data are unavailable, document what can and cannot be measured (DR-32).
- Lean fit assumes a straight trunk, level camera and no lens distortion; real error untested.
- Anomalous ≠ decayed (rare healthy species and odd pits may score high).
- Tomography labels cover only sampled trees; untested survivors are **not** labelled sound.
- Compromised state (measured) and failure (event) are different outcomes.
- Few failures expected (PDF rough rates: ≈ 1 to ≈ 10 failures per test split at 0.03–1 % annual rates), hence failure analysis is exploratory.
- Tomography device repeatability unknown until the pilot.
- The 30 % threshold is the team's choice, fixed before data collection.
- A null quantum result is plausible; no advantage is claimed.
- Reported prototype results (§1) are unverified, synthetic, and not findings.

## 24. Technology stack

Versions are pinned in `requirements*.txt` by Person 1 **after** an install test; no versions are asserted here.

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| Data | numpy, pandas, pyarrow (Parquet), PyYAML, scipy |
| Imaging | Pillow, OpenCV (headless), tifffile/imageio as thermal format requires |
| Classical ML | scikit-learn (logistic, RF, gradient boosting; boosting library choice DR-57) |
| Deep learning | PyTorch (CPU default; optional CUDA) |
| Segmentation | SAM and/or Mask2Former (selection DR-41; weights/licence documented) |
| Quantum | PennyLane, `default.qubit` |
| Evaluation | scikit-learn metrics, own paired block bootstrap, Holm (statsmodels or own) |
| Plotting | matplotlib |
| Quality | pytest, pytest-cov, ruff, black (formatting), optional mypy, pre-commit |
| Collaboration | Git, GitHub, Google Drive (data), Google Antigravity (agent IDE) |

CPU-first: no step may require CUDA; device selection is configuration (`device: auto|cpu|cuda`) with a documented, tested CPU fallback.

---

## 25. Proposed repository structure

> **All entries are PLANNED.** Actual existence is tracked only in `IMPLEMENTATION_STATUS.md` §5.3. Owner tags: **[P1]…[P5]**, **[PL]** = project lead. Do not create files merely to fill the tree; if a planned file proves unnecessary, remove it from this tree via a documented change.

```text
<REPO_NAME>/
├── MASTER_PROJECT.md                     [PL] this document
├── IMPLEMENTATION_STATUS.md              [all] updated every milestone
├── README.md                             [all]
├── pyproject.toml                        [P1] package metadata, tool config
├── requirements.txt                      [P1] CPU runtime dependencies (pinned after install test)
├── requirements-dev.txt                  [P1] pytest, ruff, black, pre-commit
├── requirements-gpu.txt                  [P1] OPTIONAL GPU notes/wheels
├── .gitignore                            [P1] data, outputs, .env, checkpoints, caches
├── .env.example                          [P1] TREESCREEN_DATA_ROOT, TREESCREEN_OUTPUT_ROOT (no secrets)
├── configs/
│   ├── paths.yaml                        [P1]
│   ├── dataset.yaml                      [P1] views, azimuth convention, schema version, thresholds 30/20/40
│   ├── features.yaml                     [P2]
│   ├── anomaly.yaml                      [P3]
│   ├── quantum.yaml                      [P4]
│   ├── gate.yaml                         [P4]
│   ├── model.yaml                        [P5]
│   └── evaluation.yaml                   [P5]
├── docs/
│   ├── reference/Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf  [PL]
│   ├── dataset_schema.md                 [P1]
│   ├── drive_setup.md                    [P1]
│   ├── feature_spec.md                   [P2]
│   ├── segmentation_model_card.md        [P2]
│   ├── thermal_calibration.md            [P2]
│   ├── anomaly_interface.md              [P3+P4] agreed score convention
│   ├── design/qae_circuit_spec.md        [P4] REQUIRED before circuit code (DR-31)
│   ├── gating_spec.md                    [P4]
│   ├── model_spec.md                     [P5]
│   ├── evaluation_protocol.md            [P5]
│   ├── decisions/                        [owner of change] change requests (§32.6)
│   └── handoffs/phase_N_handoff.md       [phase owner]
├── src/treescreen/
│   ├── __init__.py
│   ├── common/                           [P1] config.py, seeds.py, device.py, logging.py, manifest.py, constants.py
│   ├── data/                             [P1] schema.py, validate.py, loaders.py, preprocess.py, splits.py, synthetic.py
│   ├── features/                         [P2] config.py, segmentation/, descriptors.py, ground_plane.py, lean.py, thermal.py, quality.py, assemble.py, store.py, viz.py, repeatability.py, synthetic_scenes.py
│   ├── anomaly/                          [P3] base.py, sound_views.py, mahalanobis.py, classical_ae.py, unentangled.py, percentile.py, audit.py
│   ├── baselines/                        [P3: b1_logistic.py, b2_trees.py] [P5: b0_visual.py, b3_image.py]
│   ├── quantum/                          [P4] encoding.py, circuit.py, qae.py, unentangled_circuit.py, shots.py, noise.py(optional)
│   ├── gating/                           [P4] gate.py, gated_features.py
│   ├── models/                           [P5] tensors.py, multiview.py, losses.py, train.py, tune.py, calibrate.py
│   ├── evaluation/                       [P5] metrics.py, bootstrap.py, compare.py, robustness.py, ranking.py, failure_analysis.py
│   └── pipeline/                         [P5] cv_runner.py, run_all.py
├── scripts/                              # thin CLI wrappers, no logic
│   ├── 00_check_env.py                   [P1]
│   ├── 01_validate_dataset.py            [P1]
│   ├── 02_make_splits.py                 [P1]
│   ├── 03_extract_features.py            [P2]
│   ├── 04_run_classical_anomaly.py       [P3]
│   ├── 05_run_quantum_anomaly.py         [P4]
│   ├── 06_run_baselines.py               [P3/P5]
│   ├── 07_train_multiview.py             [P5]
│   ├── 08_evaluate.py                    [P5]
│   ├── 09_robustness.py                  [P5]
│   ├── 10_inspection_ranking.py          [P5]
│   ├── 11_pilot_repeatability.py         [P2]
│   ├── 12_run_pipeline_synthetic.py      [P5] end-to-end smoke run on synthetic data
│   └── 13_download_dataset.py            [P5] download real dataset to $TREESCREEN_DATA_ROOT + checksum verify (P4-T01, DR-72)
├── tests/
│   ├── conftest.py                       [P1] markers: synthetic, real_data, slow, gpu, quantum
│   ├── fixtures/                         [P1] tiny synthetic dataset (provenance=synthetic)
│   ├── data/  features/  anomaly/  quantum/  gating/  models/  evaluation/  integration/
├── notebooks/                            # exploratory only; never required to run the pipeline
└── outputs/                              # git-ignored run outputs
```

Not committed: raw images, private information, credentials, `.env`, model checkpoints, large outputs (unless explicitly required and approved).

## 26. Module descriptions

### 26.1 Phase 1 files [P1]

| File | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `common/config.py` | Load YAML + env-var path resolution | `configs/*.yaml`, env | typed config objects | — |
| `common/seeds.py` | Global/per-component seeding | seed int | deterministic RNG state | — |
| `common/device.py` | Device select with CPU fallback | `device` setting | torch device | torch |
| `common/manifest.py` | Run manifest (git hash, config hash, versions, seeds, provenance) | run context | `run_manifest.json` | — |
| `data/schema.py` | Column names, dtypes, enums, schema version constants | — | schema objects | — |
| `data/validate.py` | Validate CSVs, image existence/format, keys, ranges, y derivation, p_i range, azimuth set | data root | `ValidationReport` | schema, loaders |
| `data/loaders.py` | `TreeDataset` and image/thermal loaders | data root | tables, image arrays | schema |
| `data/preprocess.py` | EXIF orientation, colour mode normalisation, thermal raw read (no calibration claims) | image files | arrays | loaders |
| `data/splits.py` | Street-block 5-fold, LOWO, inner folds, deterministic | trees+labels, seed | splits JSON | validate |
| `data/synthetic.py` | Synthetic dataset generator with `data_provenance="synthetic"` | n_trees, seed | files in a tmp data root | schema |
| `docs/dataset_schema.md`, `docs/drive_setup.md` | Human documentation | — | — | — |

### 26.2 Phase 2 files [P2]

| File | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `features/config.py` | Typed loader/validator for `configs/features.yaml` | YAML | `FeatureConfig` | common.config |
| `features/segmentation/` | Trunk, decay-cue and sealed-surface masks; backends `color_threshold` (synthetic placeholder) and `manual`; SAM/Mask2Former PLANNED | RGB image | binary masks | loaders, DR-41 |
| `features/ground_plane.py` | Root-zone annulus (geometric) and ground-plane-weighted s_v | trunk mask, DBH, distance | annulus, s_v | descriptors, DR-42 |
| `features/synthetic_scenes.py` | Pinhole-rendered synthetic scenes with ground truth (tests only) | seed | data root + truth | data.schema |
| `features/descriptors.py` | a_v, s_v (ground-plane corrected), κ_v | masks | per-view scalars | segmentation |
| `features/lean.py` | Eq. A fit, conditioning check, λ_v, residual | κ_v, θ_v, m_v | t_x, t_y, λ, rmse, validity | descriptors |
| `features/thermal.py` | T_trunk, T_ref, τ with calibration status flag | AM/PM thermal + masks | τ_v, `tau_is_calibrated` | DR-32, DR-33 |
| `features/quality.py` | q_vj per cue; view mask rules | masks, metadata | q (4), mask | descriptors |
| `features/assemble.py`, `store.py` | Build, validate, write, and load feature tables | all of the above | `features_*.parquet`, `FeatureTables` loader | all |
| `features/viz.py` | QC overlays and descriptor plots | masks/features | PNG | — |
| `features/repeatability.py` | Test-retest SD of τ, segmentation overlap (IoU/Dice) | pilot repeat sessions | report | DR-65, DR-71 |

### 26.3 Phase 3 files — classical track [P3]

| File | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `anomaly/base.py` | `AnomalyDetector` protocol (§30.3) | — | — | — |
| `anomaly/sound_views.py` | `SoundViewSet`: leakage-safe selection of sound training views | features, labels, train tree IDs | validated fitting set | DR-47 |
| `anomaly/mahalanobis.py` | Mahalanobis detector | `(N,4)` | `(N,)` distance | base |
| `anomaly/classical_ae.py` | 4→2→4 AE | `(N,4)` | distance | torch |
| `anomaly/unentangled.py` | Closed-form unentangled score | `(N,4)` | distance | — |
| `anomaly/percentile.py` | Held-back percentile scaler (ρ) | distances | ρ ∈ [0,1] | — |
| `anomaly/audit.py` | ±3 SD one-cue audit, AUC | held-back sound views | audit table | detectors |
| `baselines/b1_logistic.py`, `b2_trees.py` | B1, B2 | tree-level cues + covariates | probabilities | features |

### 26.4 Phase 3 files — quantum and gating track [P4]

| File | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `quantum/encoding.py` | Fixed encoding φ = π tanh(x/2); cue-order rotations | standardised cues | angles | — |
| `quantum/circuit.py` | Approved circuit (**BLOCKED BY DESIGN APPROVAL**) | angles, θ_k | probabilities | DR-31 |
| `quantum/qae.py` | QAE: train θ_k (Eq. B), distance (Eq. C), per-rotation percentile, max | `(N,4)` sound views | distance ∈ [0,1] | circuit, encoding |
| `quantum/unentangled_circuit.py` | One-RY-per-qubit control | `(N,4)` | distance | encoding |
| `quantum/shots.py` | Finite-shot estimators, seeds | probs/circuit | estimates + variance | — |
| `gating/gate.py` | `DynamicGate` torch module | x, ρ, q, mask | z, g | torch |
| `gating/gated_features.py` | Wire M1–M4 detector → gated tensors | detector, tensors | gated tensors | P3 interface |
| `docs/design/qae_circuit_spec.md` | Circuit spec for approval | — | approved spec | — |

### 26.5 Phase 4 files [P5]

| File | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `models/tensors.py` | Feature tables → `ViewTensors` | `FeatureTables`, tree IDs | tensors (§30.5) | P2 |
| `models/multiview.py` | Conv1D(circular) → encoder → attention → fusion → head | `ViewTensors` | logits | torch |
| `models/losses.py` | Eq. D | logits, y, p, w | scalar | — |
| `models/train.py`, `tune.py`, `calibrate.py` | Training, inner-fold tuning, calibration | splits, configs | models, predictions | all |
| `baselines/b0_visual.py` | B0 interface to genuine ratings | `inspection_ratings.csv` | ranking or "unavailable" | DR-39 |
| `baselines/b3_image.py` | Pretrained backbone on trunk crops + covariates | bbox/crops | probabilities | DR-40 |
| `evaluation/*` | Metrics, bootstrap, Holm, robustness, ranking, failure analysis | prediction records | tables, plots, ranking CSV | — |
| `pipeline/cv_runner.py`, `run_all.py` | Orchestrate nested CV with in-loop detector fitting | all configs | run directory | all |

---

## 27. Four implementation phases (CR-2, 2026-12-11; previously five)

### 27.1 Sequence, effort, and Phase 0

Phases run **sequentially**: each begins from the *merged* repository state of the previous phase. Informal effort shares (planning estimates, not measurements): Phase 1 ≈ 15 %, Phase 2 ≈ 25 %, Phase 3 ≈ 35 % (classical track ≈ 15 %, quantum and gating track ≈ 20 %), Phase 4 ≈ 25 %. Person 1 has a lighter load and may be assigned review duties by the project lead; this does not change responsibilities.

**Old → new phase map (CR-2):** old Phase 1 → Phase 1; old Phase 2 → Phase 2; old Phase 3 (classical anomaly + B1/B2) **and** old Phase 4 (quantum + gating) → **Phase 3**; old Phase 5 (model + evaluation) → **Phase 4**. Task IDs were renumbered; each new task lists its former ID.

**Permitted non-sequential preparation** (documentation only, no merges of code to `develop` out of order): Person 4 may draft `qae_circuit_spec.md` while Phase 2 proceeds, so approval is not on the critical path. Person 5 may draft `docs/model_spec.md` and `evaluation_protocol.md` during Phase 3.

**Phase 0 — project-lead prerequisites (not a fifth phase):**

| Task | Output |
|---|---|
| R-01 Create GitHub repo; set `main`/`develop`; branch protection | repo URL (DR-68) |
| R-02 Commit the three documents and the PDF to `docs/reference/` | repo state |
| R-03 Supply the prototype source, tests and folder structure if they exist (DR-69). If supplied, store under a clearly labelled path, inspect, and re-run its tests; only then upgrade its status | prototype audit note |
| R-04 Supply any real-data details (§ Decision Register: DR-32…35, DR-39) | answers recorded in register |

### 27.2 Phase-wise definitions

#### PHASE 1 — Dataset Engineering and Data Pipeline (Person 1, branch `phase-1/dataset-pipeline`)

**Previous work expected:** Phase 0 only.
**Inspect first:** the three documents; the PDF; repository state; any real-data description supplied.
**Inputs available:** specifications in §9–§11; synthetic design requirements.
**Tasks:**

| ID | Task |
|---|---|
| P1-T01 | Repository skeleton, packaging, `.gitignore`, `.env.example`, requirements files, pre-commit, test config, markers |
| P1-T02 | Configuration + path resolution (`TREESCREEN_DATA_ROOT`, `TREESCREEN_OUTPUT_ROOT`), seeds, device selection, run manifest |
| P1-T03 | Schema constants and `docs/dataset_schema.md`, version `0.1.0-provisional`; nullable fields; key/ID conventions; view convention from `configs/dataset.yaml` |
| P1-T04 | Validation utilities (missing files, unreadable formats, duplicate keys, azimuth set, derived-label consistency, p_i ∈ (0,1], orphan rows) |
| P1-T05 | Loaders: `TreeDataset`, RGB loader, thermal loader that does **not** claim calibration |
| P1-T06 | Preprocessing utilities (orientation, colour mode, thermal raw read) — no segmentation |
| P1-T07 | Splits: deterministic street-block 5-fold, LOWO, inner-fold generator; preserve p_i; eligibility flag for supervised use (labelled trees only); position-balancing choices recorded (DR-70) |
| P1-T08 | Synthetic fixtures: tiny image files + CSVs (+ generator) stamped `synthetic` |
| P1-T09 | Google Drive setup documentation; Windows PowerShell instructions |
| P1-T10 | Tests, documentation, handoff file `docs/handoffs/phase_1_handoff.md` |

**Required outputs:** dataset directory spec, metadata schemas, loader, validation, preprocessing, split generation, documentation, sample data, automated tests.
**Consumed by Person 2 through:** Contract C1 (§30.1).
**Must pass before handoff:** see §31 (Phase 1 rows) and §27.4.
**Blockers/pending:** DR-32, 34, 35, 36, 37, 38, 70 (record as provisional; none may block synthetic-fixture completion; real-data sign-off needs DR-34/35).

#### PHASE 2 — Computer Vision and Feature Extraction (Person 2, branch `phase-2/feature-extraction`)

**Previous work expected:** merged Phase 1 in `develop`; loader, schemas, splits, fixtures working.
**Inspect first:** `src/treescreen/data/*`, `docs/dataset_schema.md`, `configs/dataset.yaml`, `tests/data/*`, `docs/handoffs/phase_1_handoff.md`.
**Tasks:**

| ID | Task |
|---|---|
| P2-T01 | Select and document segmentation model(s), weights, prompts/post-processing, licence, assumptions, limitations (`segmentation_model_card.md`, DR-41). Do **not** claim segmentation identifies biological decay |
| P2-T02 | Trunk, visible-decay-cue, root-zone annulus and sealed-area masks |
| P2-T03 | a_v, s_v (ground-plane correction method, DR-42), κ_v |
| P2-T04 | Eq. A lean fit: rank/non-opposite check, conditioning threshold, residuals, λ_v (DR-43). Optional alternative (VGGT) is out of core scope |
| P2-T05 | τ_v: T_trunk, T_ref (DR-33), registration of AM/PM frames, calibration status; if not radiometric, document limits and flag `tau_is_calibrated=False` (DR-32) |
| P2-T06 | q_vj (4 values), view mask rules, cue validity (DR-44) |
| P2-T07 | Trunk bounding boxes exported for B3 (DR-46) |
| P2-T08 | Feature assembler, range validators, missing-value handling, `FeatureTables` loader, `ViewTensors`-ready view ordering |
| P2-T09 | QC visualisation utilities |
| P2-T10 | Pilot repeatability: test-retest SD of τ, segmentation overlap vs manual masks (DR-45, DR-65, DR-71) |
| P2-T11 | Tests (synthetic image tests incl. a simulated pinhole lean test), documentation (`feature_spec.md`, `thermal_calibration.md`), handoff |

**Outputs:** structured validated numerical feature dataset (§30.2) + code + docs + tests. **Downstream models must not repeat segmentation.**
**Consumed by:** Persons 3, 4, 5 via Contract C2.

#### PHASE 3 — Anomaly Detection (Classical + Quantum), Dynamic Gating and Tabular Baselines (Persons 3 and 4, branch `phase-3/anomaly-gating`)

*Created by CR-2 (2026-12-11) by merging the former Phase 3 (classical anomaly + B1/B2) and former Phase 4 (quantum + gating). The work is unchanged; only its grouping changed.* The phase has two tracks that share one branch and one handoff:

* **Classical track — Person 3:** interface, `SoundViewSet`, Mahalanobis, classical AE, closed-form unentangled score, `PercentileScorer`, audit, B1/B2.
* **Quantum and gating track — Person 4:** circuit specification (DR-31), fixed encoding and rotations, QAE, unentangled circuit, finite shots, `DynamicGate`.

**Previous work expected:** merged Phases 1–2; feature tables loadable; descriptor units/NaN conventions documented.
**Inspect first:** `src/treescreen/features/store.py`, `docs/feature_spec.md`, `features_*.parquet` (or synthetic equivalents from `scripts/03_extract_features.py`), `docs/handoffs/phase_2_handoff.md`.
**Internal order:** P3-T01 (interface) is agreed by both tracks **before** any detector code. The two tracks then proceed in parallel. P3-T14 (gate) starts once `PercentileScorer` (P3-T07) is merged on the phase branch. P3-T10 (circuit) waits for lead approval of P3-T02.
**Tasks:**

| ID | Track | Task (former ID) |
|---|---|---|
| P3-T01 | both | `docs/anomaly_interface.md`: protocol, score direction, percentile convention — **agreed in writing by Persons 3 and 4 before coding** (old P3-T01) |
| P3-T02 | quantum | **Circuit design spec (`docs/design/qae_circuit_spec.md`) — submit for approval; circuit stays BLOCKED until approved** (old P4-T01) |
| P3-T03 | classical | `SoundViewSet` leakage guard (DR-47) (old P3-T02) |
| P3-T04 | classical | Mahalanobis (regularisation DR-50) (old P3-T03) |
| P3-T05 | classical | Classical AE 4→2→4 (DR-49), parameter count logged (old P3-T04) |
| P3-T06 | classical | Closed-form unentangled score + circular mean (**Person 3 sole owner**; Person 4 implements the circuit) (old P3-T05) |
| P3-T07 | classical | `PercentileScorer` on held-back sound views (DR-48) (old P3-T06) |
| P3-T08 | classical | Sensitivity audit utility (DR-51), reused by the quantum track (old P3-T07) |
| P3-T09 | quantum | Fixed encoding, cue-order rotations, trash-qubit loss, percentile aggregation, parameter bookkeeping (allowed before approval) (old P4-T02) |
| P3-T10 | quantum | Approved circuit + QAE training and distance (**after DR-31 approval only**) (old P4-T03) |
| P3-T11 | quantum | One-RY-per-qubit unentangled circuit; equivalence test with P3-T06; finite-shot deviation quantified (old P4-T04) |
| P3-T12 | quantum | Finite-shot evaluation at 10,000 (primary) and 1,000/5,000 (sensitivity) with seeds (old P4-T05) |
| P3-T13 | both | Training-budget parity documentation, QAE (32) vs classical AE (22) (DR-54) (old P4-T06) |
| P3-T14 | gating | `DynamicGate` module and gated-feature builder for M1–M4; M0 identity (DR-53) (old P4-T07) |
| P3-T15 | quantum | Simulator assumptions and shot documentation; optional noise hook (DR-56) (old P4-T08) |
| P3-T16 | classical | B1 logistic regression and B2 boosting + RF (DR-57) (old P3-T08) |
| P3-T17 | both | Reproducible train/eval utilities; tests (detectors, leakage guard, percentile bounds, circuit dimensions, parameter count 8×4 = 32, loss, equivalence, gate shapes); documentation (`anomaly_interface.md`, `gating_spec.md`); handoff (old P3-T09 + P4-T09) |

**Outputs:** detectors (Mahalanobis, AE, unentangled closed form, QAE once approved, unentangled circuit), standardised score interface (§30.3), percentile scaler, audit, `DynamicGate` + gated-feature interface (§30.4), B1/B2, configs (`anomaly.yaml`, `quantum.yaml`, `gate.yaml`), tests, docs.
**Consumed by:** Person 5 (Phase 4) through Contracts C3 and C4.
**DR-31 rule:** Phase 3 may be handed off with P3-T10 still **BLOCKED BY DESIGN APPROVAL**, provided the deferral is recorded under H1 with owner and reason. Phase 4 then runs B1–B3 and M0–M3. M4 is added when the circuit is approved and merged, and the primary contrast M4 vs M2 is reported only after that.
**Blockers/pending:** DR-31, 47–57.

#### PHASE 4 — Multi-View Model, Training, Integration and Evaluation (Person 5, branch `phase-4/multiview-evaluation`)

*Former Phase 5, renumbered by CR-2 (2026-12-11); content unchanged.*

**Previous work expected:** merged Phases 1–3.
**Why the download sits here:** Phases 1–3 are built and tested on synthetic data. Training on real trees and held-out evaluation (Phase 4) are the first steps that cannot produce meaningful results without the real dataset, so acquiring it is Phase 4's first task (P4-T01). Phase 2/3 code is then re-run on the real data as part of that task.
**Inspect first:** everything under `src/treescreen/` from Phases 1–3, all `docs/*.md`, all handoff files, `configs/*.yaml`, test results.
**Tasks:**

| ID | Task (former ID) |
|---|---|
| P4-T01 | **Real dataset download and ingestion** (added 2026-12-11, CR-2 amendment): download the real dataset from the shared store (Google Drive, DR-72) into `$TREESCREEN_DATA_ROOT` outside Git with `scripts/13_download_dataset.py`; verify `metadata/checksums.sha256`; run `01_validate_dataset.py` (must be `VALID`), `02_make_splits.py` and `03_extract_features.py` on the real data; record dataset version, fingerprint and provenance `real` in the run manifest. If the data are not yet available, report the phase as BLOCKED BY REAL-DATA AVAILABILITY and continue on synthetic data only, stamped as such (new) |
| P4-T02 | `ViewTensors` builder; cue standardisation (DR-58) (old P5-T01) |
| P4-T03 | Multi-view model per §17; `docs/model_spec.md` with exact tensor shapes and where t enters (old P5-T02) |
| P4-T04 | Eq. D loss (DR-59), training loop, 10-seed averaging (old P5-T03) |
| P4-T05 | Nested CV runner with in-loop detector fitting; tuning with equal budgets (DR-61) (old P5-T04) |
| P4-T06 | Calibration (DR-60) (old P5-T05) |
| P4-T07 | Metrics, paired block bootstrap, Holm (DR-62, DR-63) (old P5-T06) |
| P4-T08 | Baseline integration: B1/B2 from Phase 3; B3 (DR-40); B0 interface and availability reporting (DR-39) (old P5-T07) |
| P4-T09 | Robustness suite (DR-52, DR-66) (old P5-T08) |
| P4-T10 | Inspection-priority ranking with non-certification statement and severe-defect override (old P5-T09) |
| P4-T11 | Exploratory failure analysis (labelled exploratory; DR-67) (old P5-T10) |
| P4-T12 | Integration tests, synthetic end-to-end run, final technical documentation (old P5-T11) |

**Outputs:** model, training/evaluation pipelines, benchmark scripts, calibration utilities, ranking output, integration tests, final documentation.

### 27.3 Phase-wise deliverable summary

| Phase | Primary deliverables |
|---|---|
| 1 | Repo skeleton, schemas, loaders, validation, splits, fixtures, tests, Drive docs |
| 2 | Segmentation + descriptors + lean + τ + quality + feature tables + loader + QC tools |
| 3 | Interface doc; Mahalanobis, AE, unentangled (closed form + circuit), percentile scaler, audit; approved QAE circuit + QAE score (or documented DR-31 block); gate and gated features; B1, B2 |
| 4 | Multi-view model, nested CV, calibration, B0–B3/M0–M4 evaluation, robustness, ranking |

### 27.4 Formal phase handoff checklist

A phase is `COMPLETED` only when **every** item holds and is evidenced in `IMPLEMENTATION_STATUS.md`:

| # | Requirement | Evidence |
|---|---|---|
| H1 | Implementation of all phase tasks (or deferrals documented with owner and reason) | files in repository |
| H2 | Unit tests written, **run**, and passing (observed output) | test log excerpt |
| H3 | Integration tests with the adjacent phase's interface | test names + results |
| H4 | Documentation written (`docs/*`, docstrings, configs) | files |
| H5 | `IMPLEMENTATION_STATUS.md` updated; `MASTER_PROJECT.md`/`README.md` updated if interfaces/commands changed | diff |
| H6 | Verified output files exist with documented schema; validators pass | validator output |
| H7 | Pushed to the phase branch | branch state |
| H8 | PR reviewed by project lead and merged into `develop` (no auto-merge) | merge commit |
| H9 | `docs/handoffs/phase_N_handoff.md` written (template §27.5) | file |
| H10 | **Next member inspected the *merged* repository** and confirmed readiness; contradictions recorded | next-member sign-off in status doc |

Only verified, integrated milestones are merged `develop` → `main`.

### 27.5 Handoff note template (`docs/handoffs/phase_N_handoff.md`)

```markdown
# Phase N handoff — <date>
- Author: Person N     Branch/commit: <hash>     Merged into develop: <yes/no, hash>
## What was completed (with file paths)
## What was NOT completed / deferred (owner, reason)
## Interfaces exposed (exact names, signatures, shapes, dtypes, units, NaN conventions)
## Tests run (command, observed result, synthetic vs real data)
## Data used (real/synthetic; provenance)
## Decisions made / changed (DR IDs; approvals)
## Known issues
## Exact starting point for Person N+1: files to read, commands to run
```

---

## 28. Phase-wise responsibilities (RACI-style)

| Item | P1 | P2 | P3 | P4 | P5 | Lead |
|---|---|---|---|---|---|---|
| Dataset schema, loaders, splits | **R** | C | C | C | C | A |
| Segmentation, descriptors, lean (common t) | C | **R** | I | I | C | A |
| Mahalanobis, AE, closed-form unentangled, percentile, audit | – | I | **R** | C | C | A |
| QAE, unentangled circuit, gate | – | I | C | **R** | C | A (circuit spec approval) |
| Multi-view model, CV, calibration, evaluation, B0/B3, ranking | C | I | C | C | **R** | A |
| B1, B2 | – | I | **R** | – | C | A |
| Decision register upkeep | C | C | C | C | C | **R** |

R = responsible, A = approves, C = consulted, I = informed.

## 29. Phase-wise deliverables with acceptance criteria

See §27.2 outputs and §31 tests. A deliverable is accepted only at the evidence level stated in `IMPLEMENTATION_STATUS.md`; synthetic acceptance is explicitly distinguished from real-data acceptance.

---

## 30. Input/output contracts between phases

Items marked **[DD]** are *design decisions* proposed here for approval (owner and approver in §36), **not** established by the research. If a signature below proves unworkable, the owner proposes a versioned change (§32.6).

Global constants (`src/treescreen/common/constants.py`, **[DD]**):

```python
CUE_ORDER = ("a", "s", "lambda", "tau")   # fixed order; index 0..3; also qubit order before rotation
N_CUES = 4
V_MAX = 6                                  # configurable via configs/dataset.yaml
AZIMUTH_SLOTS_DEG = (0, 60, 120, 180, 240, 300)
LABEL_THRESHOLD_PRIMARY = 0.30             # locked (DR-01)
LABEL_THRESHOLDS_SENSITIVITY = (0.20, 0.40)  # locked (DR-02)
SCORE_DIRECTION = "higher_is_more_anomalous"
```

### 30.1 Contract C1 — Phase 1 → Phase 2

| Aspect | Specification |
|---|---|
| Location | `src/treescreen/data/`; data root `$TREESCREEN_DATA_ROOT`; schema docs `docs/dataset_schema.md` |
| Files | `metadata/trees.csv`, `views.csv`, `tomography.csv` (+ optional tables); `splits/*.json` |
| Entry point **[DD]** | `TreeDataset.from_config(cfg: Config) -> TreeDataset` |
| Attributes **[DD]** | `.trees: pd.DataFrame` (§11.1), `.views: pd.DataFrame` (§11.2), `.labels: pd.DataFrame` (§11.3), `.ratings: pd.DataFrame \| None` |
| Methods **[DD]** | `load_rgb(view_id) -> np.ndarray` (uint8, H×W×3, RGB order, EXIF-corrected); `load_thermal(view_id, session: Literal["am","pm"]) -> ThermalFrame` where `ThermalFrame(raw: np.ndarray, is_radiometric: bool \| None, temperature_c: np.ndarray \| None, metadata: dict)` — `temperature_c` is `None` unless radiometric calibration is confirmed |
| View ordering | rows sortable by `view_slot` 0…V_MAX−1; azimuth from `azimuth_deg` |
| Missing | `view_available=False` ⇒ no image required; nullable columns are `NaN`/`pd.NA`, never sentinel numbers |
| Splits **[DD]** | `make_outer_splits(trees, labels, kind: Literal["block5","lowo"], seed: int) -> Splits`; `inner_splits(train_tree_ids, n_inner: int, seed: int) -> list[Split]`; each split lists `train_tree_ids`, `test_tree_ids`, grouped by `street_block_id`/`ward_id` |
| Labelled-only flag | `Splits` expose `eligible_supervised` (tomographed trees only) |
| Validation | `scripts/01_validate_dataset.py` returns non-zero on any error; warnings listed |
| Tests required | schema/key validation, missing-file handling, deterministic splits (same seed ⇒ identical splits), block-disjointness, p_i preserved, loader shapes/dtypes, synthetic fixture round-trip |

### 30.2 Contract C2 — Phase 2 → Phases 3 and 4

Files: `processed/features_views.parquet` (one row per primary-session view slot, **all V_MAX slots present**, including masked ones), `processed/features_trees.parquet`, `processed/feature_manifest.json` (schema version, units, model/weights used, calibration status, provenance).

**`features_views.parquet` [DD, names to be frozen at Phase 2 handoff]:**

| Column | dtype | Unit / range | Missing rule |
|---|---|---|---|
| `tree_id`, `view_id` | str | | never null |
| `view_slot` | int8 | 0…V_MAX−1 | never null |
| `azimuth_deg` | float32 | [0,360) | never null |
| `mask` | bool | True = view usable for geometric/visual cues | False ⇒ all cue columns NaN, q = 0 |
| `cue_a` | float32 | [0,1] ratio | NaN if mask False |
| `cue_s` | float32 | [0,1] ratio | |
| `cue_lambda` | float32 | degrees, signed (DR-43) | |
| `cue_tau` | float32 | K (°C difference) if calibrated; otherwise relative units | NaN if thermal missing |
| `q_a`, `q_s`, `q_lambda`, `q_tau` | float32 | [0,1], **1 = highest quality** (DR-43) | 0 where cue invalid |
| `tau_is_calibrated` | bool | | |
| `thermal_valid` | bool | | |
| `kappa_deg` | float32 | signed image trunk angle | raw, for audit |
| `lean_fit_residual_deg` | float32 | | |
| `trunk_bbox_x0,y0,x1,y1` | float32 | pixels in the loaded RGB frame | nullable (B3, DR-46) |
| `data_provenance` | str | `real`/`synthetic` | |

**`features_trees.parquet`:** `tree_id`, `lean_tx`, `lean_ty` (tangent-space components consistent with Eq. A), `lean_lambda_deg`, `lean_fit_rmse`, `lean_n_views`, `lean_valid` (bool), `n_usable_views`, plus pass-through covariates needed downstream (`species_group`, `dbh_cm`, `height_m`, `crown_size_m`, `pit_*`, histories, `wind_exposure`, `street_block_id`, `ward_id`).

**Convention:** a detector or model uses rows with `mask==True` **and** all four cue values finite (or the thermal-excluded variant per DR-52). `tau` excluded ⇒ handled per DR-52 (undecided).

**Loader [DD]:** `load_feature_tables(path) -> FeatureTables(views, trees, manifest)`; `FeatureTables.view_matrix(tree_ids, v_max=6) -> ViewArrays` with `X: float32 (N,V,4)`, `mask: bool (N,V)`, `Q: float32 (N,V,4)`, `azimuth: float32 (N,V)`, `t: float32 (N,2)`, absent slots NaN/False. View order ascending `view_slot`.
**Validation:** ranges, no NaN where `mask=True`, `lean_valid` documented, unit tests with synthetic data, `scripts/03_extract_features.py` validators exit non-zero on failure.

### 30.3 Contract C3 — Phase 3 classical track → Phase 3 quantum/gating track and Phase 4 (anomaly scores)

**[DD — to be agreed in `docs/anomaly_interface.md` by Persons 3 and 4]**

```python
class AnomalyDetector(Protocol):
    name: str                                   # "mahalanobis" | "classical_ae" | "unentangled" | "quantum_ae"
    n_trainable_params: int                     # recorded for budget transparency
    def fit(self, fit_set: SoundViewSet, *, seed: int) -> "AnomalyDetector": ...
    def distance(self, x: np.ndarray) -> np.ndarray: ...
        # x: float64 (N,4) raw cues in CUE_ORDER; standardisation (mean/SD of fit_set) is internal.
        # returns float64 (N,), finite, >= 0, higher = more anomalous.

class PercentileScorer:
    def fit(self, d_heldback: np.ndarray) -> "PercentileScorer": ...    # d from held-back sound views
    def transform(self, d: np.ndarray) -> np.ndarray: ...               # rho in [0,1]; rho = fraction(d_heldback < d)
```

- `SoundViewSet` is constructed only from `(features_views, labels, train_tree_ids, threshold, seed)` and **asserts**: tree ∈ train_tree_ids, label confirms sound at the chosen threshold, `mask=True`, finite cues (DR-47). It exposes `.fit_views` and `.heldback_views` (disjoint, DR-48).
- For the quantum detector `distance()` already returns the max-over-rotations percentile in [0,1]; the same `PercentileScorer` is then applied for ρ (PDF: step 4 then step 6).
- `score_views(detector, scorer, features_views) -> pd.DataFrame` with columns `view_id`, `detector`, `distance`, `rho` (NaN where mask False).
- Scores are computed **inside CV loops**; cached with the key in L10.
- Convention: **ρ ∈ [0,1], higher = more anomalous, strict "d below d_v"**.
- Tests: leakage guard (rejects unsound/test trees), direction (shifted views score higher), percentile bounds, determinism by seed, audit returns table with all four cues ± 3 SD.

### 30.4 Contract C4 — Phase 3 → Phase 4 (gate and gated features)

```python
class DynamicGate(torch.nn.Module):
    def __init__(self, n_cues: int = 4, learn_gamma: bool = True, learn_delta: bool = True, ...): ...
    def forward(self, x: Tensor, rho: Tensor, q: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        # x   (B,V,4) float32 ; rho (B,V) float32 in [0,1] ; q (B,V,4) float32 in [0,1] ; mask (B,V) bool
        # returns z (B,V,4) = g * x, g (B,V,4) in (0,2); masked views: z = 0
```

- `build_gated_inputs(detector_name: Literal["none","mahalanobis","classical_ae","unentangled","quantum_ae"], ...)`: `"none"` ⇒ identity (M0).
- M1/M2/M3/M4 ↔ `mahalanobis`/`classical_ae`/`unentangled`/`quantum_ae`.
- Quantum score output follows C3 exactly; record `shots`, `seed`, `analytic: bool`, `n_trainable_params` (expected 32 once DR-31 is approved) in score metadata.
- Tests: output shapes, g ∈ (0,2), g=1 when γ=δ=0, masked zeros, gradient check of the extra ∂ρ term only if ρ is not detached (DR-53), CPU/GPU equality within tolerance.

### 30.5 Contract C5 — Phase 4 (integration and final outputs)

`ViewTensors` **[DD]**: `X (N,6,4) float32`, `mask (N,6) bool`, `Q (N,6,4) float32`, `rho (N,6) float32`, `t (N,2) float32`, `u (N,D_u) float32`, `y (N,) int8`, `p (N,) float32`, `tree_id (N,)`, `street_block_id (N,)`, `ward_id (N,)`.
Model input per view = `concat(z, mask, t_x, t_y)` → `(N,6,7)`; Conv1D on `(N,7,6)`. Exact shapes finalised in `docs/model_spec.md`.

`PredictionRecord` (one row per tree × model × outer split × seed-aggregate): `tree_id`, `model_id ∈ {B0,…,M4}`, `split_kind ∈ {block5,lowo}`, `outer_fold`, `p_raw`, `p_cal`, `y30`, `y20`, `y40`, `weight=1/p_i`, `street_block_id`, `ward_id`, `data_provenance`.

`inspection_ranking.csv`: `rank`, `tree_id`, `risk_score` (calibrated probability), `in_top_budget` (bool for budget *b*), `severe_visible_defect_override` (bool), `model_id`, `trained_on` (provenance), `statement` (constant text: *"Inspection-prioritisation only. This output does not certify that any tree is safe."*). Rankings on trees outside the labelled sample are inference-only and carry a note on extrapolation.

---

## 31. Testing requirements

Markers: `synthetic`, `real_data`, `slow`, `gpu`, `quantum`. **Real-data tests skip (and are reported as skipped) when the data root is absent; skipped is never reported as passed.** Synthetic tests are labelled as such in all reports.

| Phase | Unit | Integration | Pipeline / dataset checks | Reproducibility |
|---|---|---|---|---|
| 1 | schema, validators, loaders, splits (determinism, block-disjoint, p_i), config/seed/device, synthetic generator | fixtures → loaders → splits | `01_validate_dataset` on fixtures | same seed ⇒ identical splits and manifest |
| 2 | masks shape/binary, a/s ratios in [0,1], lean fit (simulated pinhole), rank-deficient (opposite views) rejection, τ calibration flag, q ranges, mask rules | P1 loader → feature tables on fixtures | feature validators | deterministic features for fixed weights |
| 3 (classical) | Mahalanobis/AE/unentangled correctness on controlled inputs, percentile bounds, leakage guard, audit | P2 features → detectors → scores | audit table over four cues | seeds |
| 3 (quantum + gate) | circuit dimensions, parameter count (8×4=32), loss, encoding fixed (no trainable encoder), rotations distinct, equivalence closed-form ↔ circuit, shot estimator variance, gate shapes | P3 interface ↔ QAE; gate → tensors | analytic vs 1k/5k/10k shot comparison | seeds + shots |
| 4 | model shapes, circular padding, masked attention sums to 1, loss weights, calibration, metrics vs hand-computed examples, bootstrap pairing | all-phase synthetic end-to-end (`12_run_pipeline_synthetic`) | leakage-audit tests across CV | fixed seeds ⇒ identical predictions on CPU |

"End-to-end on synthetic data" demonstrates executability only. "Executed on real images", "validated against tomography labels" and "evaluated on held-out street blocks" are separate evidence levels (§0.1).

## 32. GitHub collaboration workflow

### 32.1 Branches

| Branch | Purpose |
|---|---|
| `main` | Stable, reviewed, integrated milestones only |
| `develop` | Shared integration branch |
| `phase-1/dataset-pipeline` | Person 1 |
| `phase-2/feature-extraction` | Person 2 |
| `phase-3/anomaly-gating` | Persons 3 and 4 (Phase 3; replaces `phase-3/classical-anomaly` and `phase-4/quantum-gating`, CR-2) |
| `phase-4/multiview-evaluation` | Person 5 (Phase 4; replaces `phase-5/multiview-evaluation`, CR-2) |

### 32.2 Flow

1. Phase owner branches from the **current `develop`** (`git fetch`, `git checkout develop`, `git pull`, then `git checkout -b <phase-branch>` or check out an existing one and merge `develop` in).
2. Implement → test → update documents → push the phase branch.
3. Open PR to `develop`; **project lead reviews, resolves conflicts**; automatic merge is never assumed safe.
4. After merge, next owner pulls `develop` and **inspects the merged state** before starting (checklist H10).
5. Lead merges verified milestones `develop` → `main`.

### 32.3 Commit and PR conventions

Messages: `phaseN(<module>): <imperative summary>` e.g. `phase1(data): add deterministic street-block splitter`. PR body: link to handoff note, test log, DR IDs touched.

### 32.4 Agent restrictions

Agents must **not** commit, push, merge, force-push, or overwrite branches without explicit user approval. They provide commands and recommended commit messages instead.

### 32.5 Files never committed

Raw data, `.env`, credentials, outputs, checkpoints, private location data.

### 32.6 Change control for protected items

A consequential change (anything in §7, any schema, interface or architecture change) requires a file `docs/decisions/CR-<n>-<slug>.md` containing: reason, impact on modules/tests, alternatives considered, approver (project lead), updated tests, and a Decision Register update. Only then may code change. Non-consequential interface refinements inside a phase still require a versioned note in `IMPLEMENTATION_STATUS.md` §5.6.

## 33. Reproducibility requirements

- Central seeds (`base_seed`, configurable); every RNG (numpy, torch, PennyLane device seed, bootstrap, splits) derived from it and recorded.
- `run_manifest.json` per run: git commit and dirty flag, config hash, package versions, Python version, device, data root fingerprint (checksums), schema and feature-manifest versions, `data_provenance`, seeds, shots/simulator.
- Deterministic CPU fallback documented; GPU results may differ numerically and are labelled.
- Dependency versions in requirement files; `00_check_env.py` verifies Python 3.11, imports, optional CUDA, PennyLane device availability.
- Results derived from synthetic data are stamped automatically and refused as "findings" by report generators.
- Selected hyperparameters and seeds are saved with every trained model.

## 34. Final execution instructions (all PLANNED until implemented)

```powershell
python scripts/00_check_env.py
python scripts/01_validate_dataset.py --config configs/paths.yaml
python scripts/02_make_splits.py --seed 12345
python scripts/03_extract_features.py --config configs/features.yaml
python scripts/04_run_classical_anomaly.py --config configs/anomaly.yaml        # per-fold diagnostics + audit
python scripts/05_run_quantum_anomaly.py  --config configs/quantum.yaml         # blocked until DR-31 approved
python scripts/06_run_baselines.py        --config configs/evaluation.yaml
python scripts/07_train_multiview.py      --config configs/model.yaml
python scripts/08_evaluate.py             --config configs/evaluation.yaml
python scripts/09_robustness.py           --config configs/evaluation.yaml
python scripts/10_inspection_ranking.py   --config configs/evaluation.yaml
python scripts/12_run_pipeline_synthetic.py                                     # smoke test only
python scripts/13_download_dataset.py     --config configs/paths.yaml           # Phase 4 first step: fetch real data (DR-72), then rerun 01-03
```

The README lists the same commands with live status. Each script is marked PLANNED/IMPLEMENTED there; this document does not claim any exists.

## 35. Known limitations and future improvements

- **Optional / future (not core):** uncertainty-based gate in the style of [15]/[16]; ADBench detectors [18] (PatchCore [17] only if image patches are scored later); VGGT-based lean [12] vs Eq. A; radar [1][2][4] as second reference measurement; other quantum architectures; actual quantum-hardware deployment; hardware-calibrated noise models.
- **Exploratory:** monsoon failure and time-to-event analysis; does not replace the tomography target.
- Open data-dependent limitations: thermal calibration, tomography format, ward/block definitions, B0 source — see Decision Register.
- The four-cue/four-qubit design makes "no thermal" robustness non-trivial (DR-52).

---

## 36. Technical Decision Register

**Source:** `FM` = finalized methodology (PDF); `APD` = approved project decision (2026-12-06); `PEND` = pending decision. **Status:** `LOCKED` (FM), `APPROVED` (APD), `OPEN`, `BLOCKED`. **Resolve by** gives the point in the sequence when it must be settled. "Lead" = project lead. Approval column states who must approve before it can be treated as settled. **P1…P5 in this register denote Persons 1…5, not phases.** Since CR-2, Persons 3 and 4 work in Phase 3 and Person 5 in Phase 4, so e.g. "P4 handoff" means the Phase 3 handoff and "P5 start" means the Phase 4 start.

### 36.1 Locked methodology (FM)

| ID | Question | Current decision | Source | Resp. | Approval | Impacted | Status |
|---|---|---|---|---|---|---|---|
| DR-01 | Primary target | y = 1 if tomography ≥ 30 % compromised cross-section | FM | Lead | Change control | all | LOCKED |
| DR-02 | Sensitivity | 20 % and 40 % thresholds only | FM | P5 | Change control | evaluation | LOCKED |
| DR-03 | Detector fit data | training-fold tomography-confirmed sound-tree views only | FM | P3/P4 | Change control | anomaly, quantum | LOCKED |
| DR-04 | QAE input | fixed `φ = π tanh(x/2)`; no trainable encoder | FM | P4 | Change control | quantum | LOCKED |
| DR-05 | QAE structure | 4 cue-order rotations × 8 angles = 32; max of percentiles | FM | P4 | Change control | quantum | LOCKED |
| DR-06 | Unentangled control | reads all four cues; closed form given | FM | P3/P4 | Change control | anomaly, quantum | LOCKED |
| DR-07 | Gate | `1 + tanh(γρ + δq)`, `z = g ⊙ x` | FM | P4 | Change control | gating, model | LOCKED |
| DR-08 | Model architecture | circular Conv1D → shared encoder → attention → fusion → sigmoid MLP | FM | P5 | Change control | models | LOCKED |
| DR-09 | Loss | Eq. D (1/p and class weights) | FM | P5 | Change control | models | LOCKED |
| DR-10 | Validation | 5 outer street-block folds + leave-one-ward-out | FM | P1/P5 | Change control | data, evaluation | LOCKED |
| DR-11 | Comparisons | B0–B3, M0–M4; primary M4 vs M2; M4 vs M0 gating | FM | P5 | Change control | evaluation | LOCKED |
| DR-12 | Primary metric | weighted recall within top-*b*; *b* fixed after pilot prevalence; default 10 % | FM | P5/Lead | Change control | evaluation | LOCKED (value of *b* → DR-64) |
| DR-13 | Safety statement | prioritisation only; never certify safety; severe visible defect → arborist regardless of score | FM | all | Change control | ranking, docs | LOCKED |
| DR-14 | Thermal exclusion | drop τ from primary model if pilot repeatability unacceptable | FM | P2/Lead | Change control | features, model | LOCKED |
| DR-15 | Percentile scale | ρ = fraction of held-back sound views with d below d_v; higher = more anomalous | FM | P3 | Change control | anomaly, gating | LOCKED |
| DR-16 | Standardisation/audit | cue standardisation from sound views; ±3 SD one-cue audit | FM | P3/P4 | Change control | anomaly | LOCKED |
| DR-17 | Tuning protocol | inner folds only; equal search budget; 10-seed average then calibration on validation blocks | FM | P5 | Change control | models | LOCKED |
| DR-18 | Descriptors | a, s, κ, λ, τ definitions; Eq. A | FM | P2 | Change control | features | LOCKED (details → DR-42/43) |

### 36.2 Approved project decisions (APD)

| ID | Question | Current decision | Source | Resp. | Approval | Impacted | Status |
|---|---|---|---|---|---|---|---|
| DR-19 | Quantum framework | PennyLane, `default.qubit`, analytic training, 10,000 shots primary, 1,000/5,000 sensitivity, seeds configurable, no hardware | APD | P4 | Lead (done) | quantum | APPROVED |
| DR-20 | Language/hardware | Python 3.11; CPU-first; optional GPU; device configurable | APD | P1 | Lead (done) | all | APPROVED |
| DR-21 | View convention | 6 nominal slots at 0…300°; north = 0, clockwise, [0,360); variable usable views via mask; configurable | APD | P1 | Lead (done) | data, features, model | APPROVED |
| DR-22 | Lean in model | append tree-level `(t_x, t_y)`; one lean fit per tree; P2 estimates, P5 integrates | APD | P2/P5 | Lead (done) | features, models | APPROVED |
| DR-23 | Model hyperparameters | configurable in central config; P5 owns; equal search budgets | APD | P5 | Lead (done) | models | APPROVED |
| DR-24 | Unentangled ownership | P3 closed form; P4 circuit; numeric equivalence test; finite-shot differences quantified | APD | P3/P4 | Lead (done) | anomaly, quantum | APPROVED |
| DR-25 | B3 scope | in approved scope; PLANNED; documented backbone; same splits; never silently removed | APD | P5 | Lead (done) | baselines | APPROVED |
| DR-26 | B0 scope | in scope, conditional on genuine existing ratings; no invented ratings | APD | P5 | Lead (done) | baselines | APPROVED |
| DR-27 | Scope classes | core / optional (uncertainty gate, ADBench, VGGT, radar, other quantum, hardware) / exploratory (failure) | APD | Lead | — | all | APPROVED |
| DR-28 | Unlabelled trees | excluded from supervised training and sound-view anomaly fitting | APD | P1/P3 | Lead (done) | data, anomaly | APPROVED |
| DR-29 | Branch model | `main`, `develop`, one branch per phase (four since CR-2: `phase-1/dataset-pipeline`, `phase-2/feature-extraction`, `phase-3/anomaly-gating`, `phase-4/multiview-evaluation`); lead reviews; no auto-merge | APD (amended by CR-2) | Lead | — | workflow | APPROVED |
| DR-30 | Prototype status | prototype recorded REPORTED, UNVERIFIED — SOURCE CODE NOT AVAILABLE FOR INSPECTION; 11 tests reported not verified | APD | Lead | — | status | APPROVED |

### 36.3 Pending decisions (PEND)

| ID | Question | Current decision / proposal | Resp. | Approval | Impacted | Status | Resolve by |
|---|---|---|---|---|---|---|---|
| DR-31 | **Exact QAE circuit gate layout** (axes, CNOT connectivity, gate order, measurement) | none — must not be invented | P4 | Lead | quantum, gating, M4 | **BLOCKED BY DESIGN APPROVAL** | before any circuit code is final (Phase 3, P3-T10) |
| DR-32 | Thermal camera model; radiometric vs JPEG; calibration; τ units | PENDING REAL-DATA CONFIRMATION; schema reserves fields; never claim calibrated temperature for JPEG | P1 record, P2 decide | Lead | data, features | OPEN | P1 record; P2 before τ code |
| DR-33 | T_ref definition; AM/PM frame registration | **Proposal implemented (Phase 2):** T_ref = median of frame outside dilated trunk mask; RGB→thermal mask by nearest resize assuming co-aligned FOV; optional phase-correlation AM/PM shift (max 4 px). Field protocol still needed (`docs/thermal_calibration.md`) | P2 + Lead | Lead | features | OPEN — proposal awaiting approval | before field capture |
| DR-34 | Tomography device, output format, label schema | PENDING; §11.3 provisional | Lead supplies; P1 records | Lead | data | OPEN | before real-data P1 sign-off |
| DR-35 | Street-block and ward definitions | PENDING; columns required non-null for supervised use | Lead; P1 | Lead | splits | OPEN | before real-data splits |
| DR-36 | Dataset schema v0.1 → v1.0 | provisional versioned schema | P1 | Lead | all | OPEN | v1.0 at real-data confirmation |
| DR-37 | Repeated sessions handling | `is_primary_session` flag; pilot repeats for repeatability only | P1 | Lead | data, features | OPEN | P1 |
| DR-38 | Artefact formats | CSV metadata; Parquet features; JSON splits/manifests | P1/P2 | Lead | data, features | OPEN | P1/P2 handoffs |
| DR-39 | **B0 rating source** | PLANNED — BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE | Lead (source), P5 (interface) | Lead | baselines | **BLOCKED** | before Phase 4 B0 evaluation |
| DR-40 | B3 backbone, fine-tune vs frozen, per-tree aggregation of view crops | none yet; document weights/preprocessing/crop interface | P5 | Lead | baselines | OPEN | P5 start |
| DR-41 | Segmentation model(s)/weights | SAM / Mask2Former candidates — **not implemented**; Phase 2 ships `color_threshold` (synthetic-only placeholder) and `manual` backends (`docs/segmentation_model_card.md`) | P2 | Lead | features | OPEN | before real-image extraction |
| DR-42 | Ground-plane correction for s_v | **Proposal implemented (Phase 2):** level pinhole; scale f = trunk width px × D / DBH; front-half ground annulus R ≤ ρ ≤ 1 m; pixel weights ∝ Z³; image-ellipse fallback flagged when DBH/distance missing (`docs/feature_spec.md` §6) | P2 | Lead | features | OPEN — proposal awaiting approval | before real-data analysis |
| DR-43 | λ_v formula, units, q definition/direction, lean conditioning thresholds | **Proposal implemented (Phase 2):** λ_v = arctan(−t̂_x sinθ_v + t̂_y cosθ_v), degrees signed; q ∈ [0,1], 1 = best, formulas in `docs/feature_spec.md` §7; lean valid iff ≥ 2 usable views and cond(AᵀA) ≤ 50 | P2 | Phase 3/4 consumers + Lead | features, gating | OPEN — proposal awaiting approval | Phase 3 start |
| DR-44 | Mask / cue-validity / NaN conventions | **Proposal implemented (Phase 2):** mask = primary row ∧ available ∧ RGB readable ∧ trunk ≥ min area; mask False ⇒ cues/bbox NaN, q = 0; NaN cue ⇒ q = 0 (`docs/feature_spec.md` §4) | P2 | Phase 3/4 consumers | all downstream | OPEN — proposal awaiting approval | Phase 3 start |
| DR-45 | Manual reference annotations for segmentation/lean validation | **Layout proposal implemented:** `annotations/masks/<tree_id>/<view_id>_{trunk,cue,sealed}.png`; number of annotated views still undefined; manual lean references not yet specified | P2 + Lead | Lead | features | OPEN | before pilot analysis |
| DR-46 | Trunk bbox/crop export for B3 | **Implemented (Phase 2):** `trunk_bbox_x0,y0,x1,y1` half-open pixels of the loaded RGB frame; crops not exported (B3 can crop from RGB) | P2/P5 | Lead | features, baselines | OPEN — awaiting Phase 4 confirmation | Phase 4 start |
| DR-47 | Definition of "sound" for fitting | proposal: `y_t = 0` at the active threshold, quality not ambiguous; behaviour under 20 %/40 % sensitivity runs to be stated | P3 | **Lead** | anomaly | OPEN | before P3 coding |
| DR-48 | Held-back sound-view scheme (fraction, grouping) | undefined; must be disjoint from fitting views | P3 | Lead | anomaly | OPEN | P3 |
| DR-49 | Classical AE details | activation, loss, optimiser, epochs; param count (reported 22) | P3 | Lead | anomaly | OPEN | P3 |
| DR-50 | Mahalanobis covariance regularisation | undefined | P3 | — | anomaly | OPEN | P3 |
| DR-51 | Audit pass threshold and protocol | PDF example 0.8, to be fixed in advance | Lead; P3/P4 implement | Lead | anomaly, quantum | OPEN | before outer evaluation |
| DR-52 | Four-cue detectors/gates when τ is excluded | undecided (e.g. neutral value + zero reliability vs redesign) | P3/P4 | Lead | anomaly, quantum, robustness | OPEN | before P4 handoff |
| DR-53 | Gate parameterisation | γ_j (and δ_j) learnable?, init, constraints; which x is gated; ρ detached? | P4 | Lead + P5 | gating, model | OPEN | P4 |
| DR-54 | Training-budget parity QAE (32) vs AE (22) | document optimiser, steps, restarts; report both counts | P3/P4 | Lead | anomaly, quantum | OPEN | P4 |
| DR-55 | Quantum optimiser and initialisation | undefined | P4 | — | quantum | OPEN | P4 |
| DR-56 | Simulated-noise model for robustness | generic noise proposed core; hardware-calibrated optional | P4 | Lead | quantum, robustness | OPEN | P4 |
| DR-57 | Tree-level cue aggregation for B1/B2; B2 library and ensemble rule | undefined | P3 | Lead | baselines | OPEN | P3 |
| DR-58 | Cue standardisation for the multi-view model | train-fold statistics; which views | P5 | Lead | models | OPEN | P5 |
| DR-59 | Class weights w₀, w₁ | undefined | P5 | Lead | models | OPEN | P5 |
| DR-60 | Calibration method and validation-block scheme | undefined | P5 | Lead | models | OPEN | P5 |
| DR-61 | Hyperparameter search method and budget | equal for all models | P5 | Lead | models | OPEN | P5 start |
| DR-62 | Metric formalisation (weighted recall/precision, pooled vs per-fold) | proposal in §8.4 | P5 | Lead | evaluation | OPEN | P5 |
| DR-63 | Bootstrap settings; Holm family; H1 direction; seed aggregation | PDF requires predefinition | Lead | Lead | evaluation | OPEN | **before any outer-fold results are viewed** |
| DR-64 | Inspection budget *b* | default 10 %; fix after pilot prevalence | Lead | Lead | evaluation | OPEN | after pilot |
| DR-65 | τ noise tolerance | set in advance; `scripts/11_pilot_repeatability.py --tau-tolerance` reports `undecided_tolerance_not_set` until a value is given | Lead + P2 | Lead | features | OPEN | before pilot analysis |
| DR-66 | Missing-view robustness protocol | undefined | P5 | Lead | robustness | OPEN | P5 |
| DR-67 | Failure follow-up schema and censoring | §11.4 provisional | P5 + Lead | Lead | exploratory | OPEN | P5 |
| DR-68 | GitHub repo name/URL, reviewers | placeholders `<REPO_NAME>`, `<GITHUB_URL_PENDING>` | Lead | — | docs | OPEN | Phase 0 |
| DR-69 | Prototype reconciliation | if code supplied: inspect, re-run tests, then reclassify | Lead; phase owners | Lead | all | OPEN | Phase 0 |
| DR-70 | Split construction details | positive balancing across blocks, inner-fold count | P1 | Lead | data | OPEN | P1 |
| DR-71 | Pilot execution (30–50 trees, ≥ 2 days) | repeatability of τ, segmentation, tomography | Lead | Lead | features, data | OPEN | before real-data analysis |
| DR-72 | Real dataset source, access and download method (Drive folder link, sharing permissions, rclone / Drive API / manual download, dataset versioning) | none yet; `docs/drive_setup.md` covers manual Drive-for-Desktop access; `scripts/13_download_dataset.py` PLANNED for P4-T01 | Lead (source), P5 (script) | Lead | data, all real-data runs | OPEN | Phase 4 start (P4-T01) |
| DR-73 | Bearing sensitivity analysis for the 24 manually checked views (`azimuth_from_manual_ring0`) | **Saee's decision (2026-12-23, not team approval):** remove **only** `azimuth_deg` for those 24 views (keep views, photos, trees, labels, and other fields); refit inside folds with same splits/seeds and report side-by-side paired difference. Requires nullable-`azimuth_deg` sensitivity update in `store.py`/`formats.py` before execution. | Saee | All four (pending 2-day review) | features, interfaces, evaluation | OPEN — Saee decision logged; team review pending | Before Gate 1 / OSF registration |

---

## Appendix A — Reusable Antigravity agent preamble

Paste this, then the phase block from Appendix B, into the Antigravity agent. **Do not paraphrase the rules.**

```text
You are a coding agent working in the shared repository for the Urban Tree Internal-Decay Screening project.

BEFORE MAKING ANY CHANGE:
1. Inspect the working directory and repository.
2. Read MASTER_PROJECT.md, IMPLEMENTATION_STATUS.md and README.md in full, and docs/reference/*.pdf if present.
3. Check Git: current branch, working-tree state, last commits, whether develop contains the previous phase's merge.
4. Inspect the actual files and tests from previous phases. DO NOT blindly trust IMPLEMENTATION_STATUS.md.
   If the repository contradicts it, the actual code and observed test results take precedence; report the contradiction.
5. Identify the last COMPLETED phase (per the handoff checklist H1-H10) and verify its outputs by running its tests.
6. Identify your assigned phase and its Decision Register entries.
7. List missing inputs or dependencies. Ask questions if a critical input is missing or contradictory.
8. Present a brief implementation plan and wait for approval before major changes.

RULES:
- Implement ONLY your assigned phase (plus explicitly approved integration fixes). Do not modify unrelated modules.
- Do not duplicate existing work. Do not overwrite working code because you prefer another design.
- Do not change finalized equations, schemas, interfaces or architecture (MASTER_PROJECT.md section 7, DR-01..DR-18) without a change request and approval.
- Do not invent facts, data, ratings, results or interfaces. Unknown items use the pending-confirmation procedure and a Decision Register entry.
- Never fabricate or silently impute data. Keep raw data, metadata and processed features separate.
- Never claim a test passed unless you ran it and observed it. Distinguish synthetic-data results from real-data results.
- Never present simulator results as quantum-hardware results.
- Never commit, push, merge or overwrite branches without explicit user approval.
- The system prioritises inspections. It must never certify a tree as safe.

AFTER IMPLEMENTING:
- Run the relevant tests and report what was created, changed, tested, passed, failed and left pending.
- Update IMPLEMENTATION_STATUS.md (and MASTER_PROJECT.md / README.md if interfaces, decisions or commands changed), including a dated change-log entry.
- Write docs/handoffs/phase_N_handoff.md.
- Provide the Git commands and a recommended commit message (do not run them without approval).
```

## Appendix B — Phase blocks

**Phase 1 (Person 1).** *Assigned phase: PHASE 1, branch `phase-1/dataset-pipeline`. Previous phase: Phase 0 (project lead). Verify the repository state and whether real data descriptions exist. Implement tasks P1-T01…P1-T10 of MASTER_PROJECT.md §27.2, honouring Contract C1 and DR-32…38, 70. Real-data details are PENDING REAL-DATA CONFIRMATION: build a provisional versioned schema with nullable fields and synthetic fixtures; do not fabricate data. Do not implement segmentation.*

**Phase 2 (Person 2).** *(Implemented 2026-12-11 — see `docs/handoffs/phase_2_handoff.md`.) Assigned phase: PHASE 2, branch `phase-2/feature-extraction`. Previous phase: Phase 1. Verify by running Phase 1 tests and loading fixtures through `TreeDataset`. Implement P2-T01…P2-T11, Contract C2, DR-32/33/41–46. Do not claim segmentation identifies decay; do not claim JPEG thermal is calibrated; use the common lean vector (one fit per tree, Eq. A).*

**Phase 3 — classical track (Person 3).** *Assigned phase: PHASE 3 (classical track), branch `phase-3/anomaly-gating`. Previous phase: Phase 2. Verify the feature schema/loader by running Phase 2 tests and loading `features_*.parquet` (or `scripts/03_extract_features.py` output on synthetic scenes). Implement P3-T01, P3-T03…P3-T08, P3-T13, P3-T16, P3-T17 (classical parts), Contract C3, DR-47…51, 54, 57. Agree the anomaly interface (P3-T01) in writing with Person 4 before coding. You own the closed-form unentangled score; Person 4 owns the circuit. Enforce leakage prevention in code.*

**Phase 3 — quantum and gating track (Person 4).** *Assigned phase: PHASE 3 (quantum and gating track), branch `phase-3/anomaly-gating`. Previous phase: Phase 2; work alongside Person 3 on the same branch. Implement P3-T01 (jointly), P3-T02, P3-T09…P3-T15, P3-T17 (quantum/gate parts), Contract C4, DR-19, 31, 52–56. FIRST produce `docs/design/qae_circuit_spec.md` and obtain approval; until then the circuit is BLOCKED BY DESIGN APPROVAL — do not implement an arbitrary topology. Preserve fixed encoding and the four rotations. Build the gate on Person 3's merged `PercentileScorer`.*

**Phase 4 (Person 5).** *Assigned phase: PHASE 4, branch `phase-4/multiview-evaluation`. Previous phase: Phase 3. Verify all three earlier phases by running their tests and inspecting handoff notes. Start with P4-T01 (download, validate and featurise the real dataset; DR-72), then implement P4-T02…P4-T12, Contract C5, DR-23, 39, 40, 58–64, 66, 67, 72. B0 is blocked pending a genuine rating source (DR-39); B3 stays PLANNED until implemented; M4 waits for DR-31 if the circuit is still blocked. Keep every outer-fold evaluation protocol-compliant and stamp synthetic results.*

## Appendix C — Prototype reconciliation (DR-69)

The PDF reports a first Python version of Algorithms 1–4 (11 unit tests passing, five-fold pipeline end to end, made-up data only). Reported design changes it produced: (i) four cue-order rotations after a single two-layer circuit barely detected unusual values of the lean cue (AUC ≈ 0.5); (ii) replacement of the invalid product-circuit control by the all-cue unentangled score; (iii) budget ceiling awareness (22.6 % weighted prevalence on made-up data ⇒ recall in top 10 % ≤ ≈ 0.44). Reported gate-audit AUCs (3 SD shift, made-up sound views): Mahalanobis 0.93/0.91/0.92/0.92; classical AE 0.93/0.81/0.88/0.67; unentangled 0.77/0.78/0.79/0.78; quantum with four rotations 0.83/0.91/0.92/0.91 (decay area/sealing/lean/thermal). End-to-end: all models recall 0.41–0.42 at 10 % budget; quantum minus classical AE −0.003 (95 % interval −0.011 to +0.003). **All of this is REPORTED, UNVERIFIED, synthetic, and not a finding about any method.** Reported *not yet built*: image segmentation, B3, B0, hardware noise models, failure follow-up. The PDF notes the quantum repair was chosen using made-up data and uses 32 trainable values vs 22 for the classical AE; the audit must be repeated on pilot data.

## Appendix D — References (the PDF's 21; only partly verified per PDF — confirm on IEEE Xplore/proceedings before submission)

1. J. Qian et al., migration-assisted deep learning for imaging defects in cylindrical structures via GPR (tree trunks), IEEE TGRS 64, 2026.
2. J. Qian et al., deep learning-augmented stand-off radar scheme for rapidly detecting tree defects, IEEE TGRS 62, 5106915, 2024.
3. H.-H. Sun et al., tree-root parameter estimation in heterogeneous soil via mask-guided multi-polarimetric integration network, IEEE TGRS 60, 2022.
4. W. Luo et al., tree-root positioning and sizing over undulated ground by common-offset GPR, IEEE TIM 71, 2022.
5. W. Luo et al., tree-roots reconstruction framework for positioning in heterogeneous soil, IEEE JSTARS 15, 1912–1925, 2022.
6. A. Gupta et al., GreenScan: mobile sensing of urban tree health, IEEE Sensors J., 2024.
7. J. Zhang et al., CMX: cross-modal fusion for RGB-X semantic segmentation, IEEE TITS 24(12), 14679–14694, 2023.
8. S. Beery et al., The Auto Arborist dataset, CVPR 2022, 21262–21275.
9. T. Arevalo-Ramirez et al., reconstructed multispectral images for urban tree segmentation in street view, IEEE JSTARS 17, 12112–12122, 2024.
10. B. Cheng et al., Masked-attention mask transformer for universal image segmentation, CVPR 2022, 1290–1299.
11. A. Kirillov et al., Segment anything, ICCV 2023, 4015–4026.
12. J. Wang et al., VGGT: visual geometry grounded transformer, CVPR 2025, 5294–5306.
13. R. Baembitov, M. Kezunovic, risk prediction for vegetation/weather-caused outages, IEEE Access, 2023.
14. L. Grinsztajn et al., Why do tree-based models still outperform deep learning on typical tabular data?, NeurIPS D&B 2022.
15. Q. Zhang et al., Provable dynamic fusion for low-quality multimodal data, ICML 2023, 41753–41769.
16. B. Cao et al., Predictive dynamic fusion, ICML 2024, 5608–5628.
17. K. Roth et al., Towards total recall in industrial anomaly detection, CVPR 2022, 14318–14328.
18. S. Han et al., ADBench: anomaly detection benchmark, NeurIPS 2022.
19. K. Tscharke et al., Quantum autoencoder for multivariate time series anomaly detection, IEEE QCE 2025, 2470–2481.
20. K. Zhang et al., Escaping from the barren plateau via Gaussian initializations in deep variational quantum circuits, NeurIPS 2022.
21. E. Gil-Fuster et al., On the relation between trainability and dequantization of variational quantum learning models, ICLR 2025.

The PDF notes IEEE Access [13] and IEEE QCE [19] are less selective venues; drop them if only the highest tier counts.

*End of MASTER_PROJECT.md v0.1.0*
