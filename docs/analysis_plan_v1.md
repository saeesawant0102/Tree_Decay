# Analysis Plan v1 (`docs/analysis_plan_v1.md`)

> **Document status:** **DRAFT (Stage A)** — prepared by Saee (S6) prior to Gate 1, team two-day review, T9 data counts, and OSF registration. **Not yet approved or registered.**
>
> **Scope & safety rule:** This study develops and evaluates an **inspection-prioritisation ranking model** on Czech park trees. It **never certifies any tree as safe** (DR-13). Any tree with a severe visible defect must be referred to an arborist regardless of model score. All current software checks use synthetic data only.

---

## 1. Research Question, Hypotheses, and Rationale

### 1.1 Primary Research Question (per `IMPLEMENTATION_PLAN.md` §6)
Does the multi-view RGB photo cue model (**M0**) rank internally decayed trees better than tree-level covariates alone (**B1-cov**: botanical genus, leaf type, tree height, and diameter at breast height derived from ArborSonic circumference)?

- **Scope restriction (see §14, Known Conflict 1):** Because `B1-cov` excludes `site_id` and `survey_period` (and both are banned as model inputs in `docs/interfaces.md` §4), a ranking improvement of `M0` over `B1-cov` may partly arise from RGB photographs revealing site characteristics or survey season rather than decay cues alone. Consequently, **this primary comparison cannot claim added ranking value "beyond site and survey period."** Any inference separating biological decay cues from site/season shortcuts relies on the pre-specified shortcut checks (§7).

### 1.2 Hypotheses and Rationale
- **Primary hypothesis ($H_1$):** `M0` achieves higher `recall@30%` (primary endpoint) and higher `PR-AUC` / `ROC-AUC` than `B1-cov` on repeated grouped cross-validation (`M0 > B1-cov`). *(Exact one-sided vs. two-sided test directionality and Holm family membership remain open under DR-63; see §14.)*
- **Secondary quantum hypothesis (`M4 vs M2` non-inferiority):** A four-qubit Quantum Autoencoder dynamic gate (**M4**) is **non-inferior** to a classical autoencoder dynamic gate (**M2**) on `ROC-AUC` if the lower 95% confidence bound of $\text{AUC}(\text{M4}) - \text{AUC}(\text{M2})$ is strictly greater than **$-0.05$**. This $-0.05$ non-inferiority margin applies **only** to `M4 vs M2` and **never** to `M0 vs B1-cov`.
- **Rationale:** Visual cues visible around the lower trunk—visible defect area (`a`), basal flare (`beta`), 3D trunk lean (`lambda`), and stem irregularity (`omega`)—may correlate with internal decay beyond species and tree size. However, the real dataset (`AiDecayData`) contains Czech park trees rather than Mumbai street trees, lacks thermal imagery (`tau`) and ground-sealing variation (`s`), and is small enough that only moderate-to-large ranking gains ($\approx 0.05\text{–}0.07$ AUC) are statistically detectable.

---

## 2. Target Label, Inspection Budget, and Endpoints

### 2.1 Reference Label Definition
- **Binary label (`decayed` $\in \{0, 1\}$):** `1` if the largest ArborSonic 3D defect area percentage (`Plocha defektu`) across all measured scan heights is **$\ge 30\%$**, else `0`.
- **Device-estimate caveat:** The target is an **ArborSonic device estimate** extracted from three device/output routes (Word reports, stored 2D tomogram images, and exported 3D tomogram pictures), not a destructive cross-sectional measurement.
- Trees with `label_status == "uncertain"` in `labels.csv` are excluded from `folds.csv`, model fitting, and primary evaluation.

### 2.2 Primary Endpoint and 30% Inspection Budget
- **Primary endpoint:** **Recall at a 30% inspection budget (`recall@30%`)**, with **PR-AUC** (`average_precision_score`) reported alongside, and **ROC-AUC** reported for discrimination and the secondary quantum contrast.
- **Inspection budget rule (proposed default — §14):** Inspect the top $k = \min(N, \max(1, \lceil 0.30 \times N \rceil))$ ranked trees. Ties straddling rank $k$ are scored by exact **expected recall** under uniform random tie-breaking:
  $$\text{TP}_{\text{expected}} = \text{TP}_{> c} + \text{TP}_{= c} \cdot \frac{k - N_{> c}}{N_{= c}}, \qquad \text{recall@30\%} = \frac{\text{TP}_{\text{expected}}}{P},$$
  where $c$ is the score at rank $k$ and $P$ is total decayed trees in the evaluated set. Precision at 30% is reported alongside.
- **Why 30% instead of 10% (DR-12 / DR-64 update):** At the provisional dataset decay prevalence of $\approx 31\%$, a 10% inspection budget imposes a mathematical recall ceiling of $0.10 / 0.31 \approx 0.32$ (approx. $0.33$), rendering differences between models unobservable. Raising the budget to 30% removes that ceiling.

---

## 3. Cue Set, Models, and Their Roles

### 3.1 Active Cue Set (`park_rgb_v1`)
- Active cues in `features_views.parquet`: **`a`** (visible defect area), **`beta`** (basal flare), **`lambda`** (per-view 3D trunk lean component), **`omega`** (stem irregularity).
- **`tau`** (thermal residual) and **`s`** (ground sealing) are **inactive** for this study (`AiDecayData` has no thermal imagery and trees sit on park litter/wood chips without paving variation). Existing `mumbai_v1` code is retained untouched for future street-tree work.

### 3.2 Model Inventory and Study Roles

| Model ID | Description | Role in Study | Status / Dependencies |
|---|---|---|---|
| **B0** | Existing visual inspection rating | Blocked comparator | **Blocked (DR-39)**: no genuine visual rating source exists; never invent ratings |
| **B1-cov** | Covariates only (`genus`, `leaf_type`, `height_m`, `dbh_cm`) | **Primary comparator** for `M0` | K1 (`models/heads-gate-qae`) |
| **B1** | Logistic regression on covariates + tree-level aggregated cues | Tabular linear benchmark | K1 |
| **B2** | Boosting + Random Forest ensemble on covariates + tree-level cues | Non-linear tabular benchmark | K1 |
| **B3** | Frozen pretrained image backbone on trunk crops + covariates | Image-representation baseline (secondary comparator; see Conflict 2 in §14) | V5 + DR-40 backbone choice |
| **M0** | Multi-view photo cue model (`park_rgb_v1` + covariates), **no gate** | **Primary photo model** tested against `B1-cov` | K2 |
| **M1** | `M0` + dynamic gate fed by **Mahalanobis** detector | Classical anomaly-gated ablation | K3 + K4 |
| **M2** | `M0` + dynamic gate fed by **Classical Autoencoder** ($4 \to 2 \to 4$) | **Secondary non-inferiority reference** (`M4 vs M2`) | K3 + K4 |
| **M3** | `M0` + dynamic gate fed by **Unentangled control** detector | Entanglement ablation control | K3 + K4 |
| **M4** | `M0` + dynamic gate fed by **4-qubit Quantum Autoencoder** (QAE) | **Secondary quantum comparator** (`M4 vs M2` NI, margin $-0.05$ AUC) | K6 + K7 (**blocked until DR-31 approval**) |

- **Anomaly detector training invariant (DR-03):** All detectors (`M1`–`M4`) and their percentile scalers are fitted strictly on **sound (`decayed == 0`) training-fold trees** only, inside each outer/inner training partition.

---

## 4. Validation Design and Tuning Protocol

- **Validation structure:** **5 repeats $\times$ 5 outer folds** (`R = 5`, `K = 5`) with **4 nested inner folds** (`J = 4`) per outer training set, generated from `groups.csv` (`33` validation groups: 7 rope-park circuits, 24 Mašťov survey dates, Karlovy Vary, Hory).
- **Group-only splitting:** Whole groups are never split between training and test at either the outer or inner level. Splits are constructed from group membership only (ignoring `decayed` values) using deterministic SHA-256 derived seeds from `base_seed = 12345`, independent of input row order.
- **Strict leakage boundary:** Models receive `TrainData` / `TestData` conforming to `docs/interfaces.md` §3. Outer test labels and group identifiers never enter `fit` or candidate selection.
- **Inner-fold hyperparameter tuning (DR-17):** Candidate hyperparameter sets are evaluated strictly on inner folds using pooled inner-fold out-of-fold predictions. Every tuned model receives an **equal tuning budget** (maximum candidate evaluations enforced in `treescreen.pipeline.cv_runner`).
  - **Proposed default inner-fold selection metric (§14):** `PR-AUC` (configurable to `recall@30%` or `ROC-AUC`).

---

## 5. Evaluation Metrics and Statistical Procedures

All defaults not already fixed in `MASTER_PROJECT.md` or CR-3 are **proposed defaults requiring team agreement (§14)**:

1. **Per-repeat pooled OOF aggregation (proposed default):** Within each repeat $r \in \{0, \dots, 4\}$, pool out-of-fold scores across the 5 outer folds to obtain one score vector over all $N$ labelled trees, compute `recall@30%`, `precision@30%`, `PR-AUC`, and `ROC-AUC`, then average across the 5 repeats. Repeats are **never** concatenated into $5N$ pseudo-independent observations. *(Note: pooling OOF scores across outer folds assumes fold predictions lie on a comparable scale.)*
2. **Calibration (probability outputs only, proposed default):** Only models configured as outputting calibrated/valid probabilities in $[0, 1]$ are evaluated for **Brier score**, **calibration-in-the-large**, **logistic calibration intercept and slope** ($\text{logit } P(y=1) = a + b\,\text{logit}(p)$), **ECE**, and a **10-bin uniform reliability table** (averaged per bin across repeats). Uncalibrated ranking scores are excluded from calibration checks.
3. **Group block-bootstrap intervals (proposed default):** Resample $G = 33$ whole groups with replacement $B = 2{,}000$ times using a fixed seed (`12345`). For each replicate, evaluate the metric per repeat on the resampled trees and average across the 5 repeats; take **95% percentile intervals** ($2.5\text{th}$ and $97.5\text{th}$ percentiles). Any bootstrap replicate producing a single-class sample (all $0$ or all $1$) is skipped, and the exact count `n_skipped_single_class` is reported.
4. **Paired differences (`M0 vs B1-cov` and `M4 vs M2`):** Computed on **identical labelled tree sets and repeats** (the evaluator fails closed if tree sets differ), resampling the **exact same group draws** for both models on every bootstrap replicate. Paired differences are reported for `recall@30%`, `PR-AUC`, and `ROC-AUC`.
5. **M4 vs M2 non-inferiority test:** Passes iff the lower 95% block-bootstrap confidence bound of $\text{AUC}(\text{M4}) - \text{AUC}(\text{M2}) > -0.05$.

---

## 6. Gate 2 Criteria (Pre-Final Run Checks)

Before any model is fit on real labels in I3, Gate 2 requires:

1. **Segmentation quality criterion (V2 / V7 / Gate 2 — UNDECIDED):**
   Evaluated on Tanish's T11 hand-drawn outlines (40 trees $\times$ 3 views = 120 views) using mask IoU reported by site and view, benchmarked against Tanish's 10 repeated manual outlines (human intra-rater IoU).
   - **Proposed Option A (Recommended):** Overall median trunk IoU $\ge 0.80$ **and** every site median IoU $\ge 0.70$ (or within $0.05$ of human repeat IoU).
   - **Proposed Option B:** Overall median trunk IoU $\ge 0.75$ with site-wise IoU reported.
   - If the agreed bar is not met, Avani iterates in V7 before I2/I3, or the team logs a formal decision on relying on `B3` trunk crops / manual checks.
2. **Season probe criterion (K5 / Gate 2 — UNDECIDED):** See §7.
3. **Clean I2 dry run (S8 / I2):** All models run end-to-end on real inputs with globally shuffled labels (`--shuffle global`), leakage tests pass, and all models achieve ROC-AUC near $0.50$.
   - **Proposed acceptable dry-run band (UNDECIDED):** Overall repeat-averaged ROC-AUC in $[0.40, 0.60]$ for every model under global shuffle (wider $[0.35, 0.65]$ only if justified by small-group variance; any model outside triggers a leakage audit).

---

## 7. Shortcut Checks

Because decay prevalence differs strongly across sites and months (e.g., Mašťov vs. rope park; May vs. July–October in §10 provisional data), photos could act as a site or season detector rather than a decay detector. Five shortcut checks are pre-specified:

1. **Results by site (`site_id`) and survey period (`survey_period`):** Report `recall@30%`, `PR-AUC`, and `ROC-AUC` stratified by site and survey period (for reporting only; taken from group metadata).
2. **Within-site and within-season evaluations:** Assess whether `M0` still ranks decayed trees above sound trees when comparing trees only within the same site or within the same survey period.
3. **Season / site probe (Aashka's K5):** Train a probe on the image features (`park_rgb_v1` cues and/or frozen `B3` trunk-crop embeddings) to predict survey month/period or site.
   - **What to do if the season probe succeeds — UNDECIDED (choose before Gate 1):**
     - *Option 1 (Co-primary stratification):* If the probe achieves strong discrimination (e.g. ROC-AUC / macro-F1 $\ge 0.70$), report within-site and within-season paired differences (`M0 vs B1-cov`) as co-primary alongside overall `M0 vs B1-cov`, and state explicitly in the abstract/conclusions that unadjusted overall gains cannot be separated from seasonal/site cues.
     - *Option 2 (Baseline revision before Gate 1):* Amend `B1-cov` via logged decision to include `site_id` and `survey_period` before unblinding I3 (requires updating `docs/interfaces.md` and banned-column rules; see Conflict 1).
     - *Option 3 (Exploratory residualization):* Keep `B1-cov` as specified in `IMPLEMENTATION_PLAN.md`, treat within-season/within-site metrics as the primary diagnostic test of decay signal, and flag any unadjusted overall gain as confounded.
4. **Trunk-only crops:** Compare `B3` / visual features restricted to tight segmented trunk crops against uncropped images to verify background foliage, ropes, or park structures are not driving predictions.
5. **Label shuffle harness (two modes, shuffled once per run before training/selection):**
   - **Global shuffle (`--shuffle global`):** Permutes `decayed` uniformly across all labelled trees. Expected `ROC-AUC` $\approx 0.50$; verifies zero label/split leakage in code (I2 check).
   - **Within-group shuffle (`--shuffle within_group`):** Permutes `decayed` within each `group_id`, preserving each group's exact decay rate. Here `ROC-AUC > 0.50` is diagnostic of models exploiting group/site/season structure rather than a code leak.

---

## 8. Sensitivity Analyses

All sensitivity runs reuse the same CV splits/scoring rules and describe affected trees **by rule only (never by tree ID)**:

1. **Defect-area thresholds:** Re-evaluate at **20%** and **40%** ArborSonic defect-area cut-offs (`threshold_pct = 20`, `threshold_pct = 40`).
2. **Report-derived labels only:** Restrict evaluation (and/or re-fit sensitivity check) to trees whose label comes from ArborSonic Word reports (`label_source == "report"`).
3. **Flagged picture slices removed:** Exclude trees whose 30% label relies on an exported 3D tomogram picture slice flagged as edge-on or geometrically distorted.
4. **Non-standard scan heights removed:** Exclude the subset of trees scanned before Dr Hrdina standardized common ArborSonic scan heights.
5. **By main genus and by label source:** Stratified reporting of `recall@30%`, `PR-AUC`, and `ROC-AUC` across major genera (where sample size and both classes allow) and across label sources (Word reports, stored 2D images, exported 3D pictures).
6. **Leave-one-site-out (LOSO, exploratory):** Train on all sites except one and evaluate on the held-out site to characterize cross-locality generalization (reported strictly as exploratory due to only 4 sites, two of which are tiny).

---

## 9. Exclusions, Data Handling, and Security Rules

- **Photo filtering:** Only `Pred` (pre-chalk-marking) photos enter feature extraction and embeddings. `Po` (post-marking), `Okoli`, and `Koruna` photo sets are excluded upstream and rejected if present in `masks.csv`.
- **Uncertain labels:** Trees with `label_status == "uncertain"` are excluded from `folds.csv`, training, and primary evaluation.
- **Banned model inputs (`docs/interfaces.md` §4 / CR-3 §6.3):** `severity`, `decay*`, `felled`/`felling*`, `tomograph_levels`, `label_source`, `compromised_pct`, `tof_*`, `layers_height_m_pct`, `stem_shape`, `group_id`, `site_id`, `site`, `locality`, `circuit`, `street_block_id`, `ward_id`, `survey_date`, `capture_date`, `date`, and any scan-derived quantity other than `dbh_cm` from circumference. Enforced fail-closed by `check_no_banned_inputs` and the CV runner.
- **Missing covariates & views:** Missing `height_m` or `dbh_cm` values in `context.csv` are imputed strictly inside `fit(train)` using training-fold trees only. Unusable views (`mask == False`) carry `NaN` cues and `q = 0`.
- **Reproducibility:** `base_seed = 12345`; per-repeat seeds derived via SHA-256 (`derive_seed`). Every run writes `run_metadata.json` containing `git_commit`, `git_dirty`, `config`, `config_hash`, `labels_sha256`, `folds_sha256`, provenance notice, and package versions. Per-tree predictions stay in Tanish's Drive / git-ignored directories.

---

## 10. Counts and Class Distributions

### 10.1 Provisional Aggregates (`IMPLEMENTATION_PLAN.md` §7)
*(All figures below are **provisional, to be confirmed by T9**; per-tree data remain in Drive.)*

- Sheet records: **280** trees; **279** labelled, **1** uncertain *(provisional, to be confirmed by T9)*.
- Decayed ($\ge 30\%$): **87 of 279 (31%)**; **86 of 274** labelled trees with photos *(provisional, to be confirmed by T9)*.
- Label sources: **123** Word reports, **12** stored 2D tomogram images, **144** exported 3D tomogram pictures *(provisional, to be confirmed by T9)*.
- Validation groups: **33** groups (7 rope-park circuits, 24 Mašťov survey dates, Karlovy Vary, Hory) *(provisional, to be confirmed by T9)*.

### 10.2 T9 Confirmation Placeholders
*(Every count below must be supplied by Tanish under T9 before Stage B sign-off and OSF registration. No values are estimated here.)*

| ID | Exact Value Needed | Source | Status |
|---|---|---|---|
| `T9-C01` | Final analysed trees ($N$) and decayed count ($P$, %) matching `labels.csv` / `context.csv` | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C02` | Trees excluded from primary analysis, broken down by exclusion reason (no photos, uncertain label, playground scans, etc.) | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C03` | Counts ($n$) and decayed counts ($p$, %) by `site_id` (Mašťov, Svatý Linhart rope park, Karlovy Vary, Hory) | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C04` | Counts ($n$) and decayed counts ($p$, %) by `survey_period` (month / site-month strata) | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C05` | Counts ($n$) and decayed counts ($p$, %) by botanical `genus` | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C06` | Counts ($n$) and decayed counts ($p$, %) by `leaf_type` (`broadleaf`, `conifer`) | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C07` | Counts ($n$) and decayed counts ($p$, %) by `label_source` (Word report, stored 2D image, exported 3D picture) | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C08` | Sensitivity subset counts ($n$ and $p$): 20% threshold, 40% threshold, report-only, flagged-slice-excluded, non-standard-scan-height-excluded | Tanish (T9) | PLACEHOLDER — PENDING T9 |
| `T9-C09` | Group size distribution across the 33 groups (min, median, IQR, max trees per group, and min/max decayed per group) | Tanish (T9) | PLACEHOLDER — PENDING T9 |

---

## 11. Limitations

- **Small sample size:** With ~274–279 labelled trees, 95% confidence intervals on AUC span roughly $\pm 0.07$ and only ranking gains of roughly **$\ge 0.05\text{–}0.07$ AUC** are detectable. Subtle differences between gated models (`M1`–`M4`) or quantum vs. classical gates are unlikely to be resolved statistically.
- **Site and season confounding:** Decay rates differ markedly across sites and survey months, while outdoor RGB photographs capture foliage, lighting, bark moisture, and site cues.
- **Unknown tree-selection process:** The source dataset does not document how trees were chosen for ArborSonic scanning (ingestion assumes $p = 1$); external validity to general park populations is unknown.
- **Unvalidated device-estimate label from three sources:** Labels combine ArborSonic Word reports, stored 2D tomogram images, and 3D exported pictures without destructive tree felling to verify true cross-sectional wood decay.
- **Czech park trees only:** All trees come from Czech parks/circuits; **no generalization claim can be made for Mumbai street trees** or urban paved tree pits.
- **No thermal imagery or sealing variation:** `tau` and `s` are inactive, so the original RGB+thermal+sealing hypothesis is not tested in this study.
- **Photo spiral vs. fixed 6 bearings:** Real photos come from continuous spiral acquisition rather than fixed 60° bearings, introducing view-selection and camera-distance variability.
- **Within-repeat OOF pooling:** Computing metrics on pooled out-of-fold predictions assumes outer-fold scores are comparably scaled within a repeat.

---

## 12. Decisions Requiring Team Agreement

All four members (Tanish, Avani, Saee, Aashka) must resolve and record agreement on the items below during the two-day review (`docs/analysis_plan_review.md`) before Gate 1 / OSF registration:

### 12.1 Known Conflicts Across Study Documents
1. **Conflict 1 — Context baseline (`B1-cov`) vs. "beyond site and survey period" claim:**
   - *Background doc:* Frames the main question as whether photos add value "beyond species, size, site and survey period" and places site and survey period inside the context model.
   - *`IMPLEMENTATION_PLAN.md` §6 & `docs/interfaces.md` §4:* `B1-cov` includes only (`genus`, `leaf_type`, `height_m`, `dbh_cm`), and `site_id` / `survey_date` are enforced banned inputs.
   - *Current build & draft plan:* Built to `IMPLEMENTATION_PLAN.md`; §1.1 uses the narrower claim (cannot claim value beyond site and survey period from `M0 vs B1-cov` alone). Team must confirm whether to keep this narrower framing or formally amend `B1-cov` and `docs/interfaces.md`.
2. **Conflict 2 — Fixed `M0` vs. competing photo model (`M0` vs. frozen image network) inside inner folds:**
   - *Background doc:* Proposes choosing between `M0` and a frozen pretrained image network (`B3`) inside training folds as the photo model.
   - *`IMPLEMENTATION_PLAN.md` §6:* Names `M0` as the photo model and `B3` as a baseline.
   - *Current build & draft plan:* `M0` is evaluated as the primary photo model and `B3` as a baseline; team must confirm.
3. **Conflict 3 — Training on continuous defect % vs. binary 30% label:**
   - *Background doc:* Proposes training models on continuous defect % and judging on the 30% cut-off.
   - *`docs/interfaces.md` §2.3 (`labels.csv`):* Provides only binary `decayed` (`0`/`1`) and `threshold_pct`; continuous defect % is listed in `BANNED_INPUT_COLUMNS` (`compromised_pct`, `compromised_fraction`). (`docs/decisions/CR-3-real-data-rescope.md` is not yet merged onto `main` / `eval/grouped-cv`, currently on `data/hrdina-ingest`.)
   - *Current build & draft plan:* Uses binary `decayed` from `labels.csv` (`TrainData.y`). Do not add continuous targets unless agreed and updated via Step 0 interface PR.

### 12.2 Proposed Evaluation Defaults (S4) Awaiting Agreement
- **Budget cut & tie rule:** Top $\lceil 0.30 \times N \rceil$ trees with uniform expected recall for ties at the cut.
- **Repeat aggregation:** Metrics computed per repeat on pooled OOF predictions, then averaged over the 5 repeats.
- **Block bootstrap:** $2{,}000$ resamples of whole groups, 95% percentile intervals, fixed seed `12345`, skipping and counting single-class resamples.
- **Calibration scope:** Brier score, calibration intercept/slope, calibration-in-the-large, ECE, and 10-bin reliability table computed only for models configured as probability outputs.
- **Inner-fold selection metric:** `PR-AUC` default (over `recall@30%` or `ROC-AUC`).

### 12.3 Undecided Methodology & Gate Items
- **Gate 2 segmentation IoU bar** (Option A vs. Option B in §6.1).
- **Season probe decision rule** (Option 1 vs. 2 vs. 3 in §7.3).
- **I2 global-shuffle pass band** (proposed $[0.40, 0.60]$ vs. $[0.35, 0.65]$ in §6.3).
- **DR-63 details:** Exact $H_1$ test directionality (one-sided vs. two-sided) and Holm multiple-comparison family if secondary contrasts beyond `M0 vs B1-cov` and `M4 vs M2` are formally tested.
- **Open DRs:** DR-31 (QAE circuit, Aashka/Saee), DR-40 (`B3` frozen backbone), DR-47/48/51/52–62 (detector soundness, held-back scheme, gate parameterisation, class weighting/calibration).
