# Change Request CR-3: Re-scope the problem statement to the real dataset

| Field | Value |
|---|---|
| Status | **PROPOSED — needs project-lead approval** (MASTER §32.6). No locked item changes until approved |
| Raised | 2026-12-14 |
| Trigger | First real dataset (Hrdina AiDecayData) inspected; it differs from the locked design in data type, site type and size |
| Touches locked items | DR-01 (clarified), DR-10, DR-11, DR-12, DR-14 (applied), DR-18; resolves DR-35, DR-64; proposes DR-31 |
| Does **not** touch | DR-02–DR-09, DR-13, DR-15–DR-17 (detectors fitted on sound training views, fixed quantum encoding, 4 rotations × 8 angles, gate form, multi-view architecture, loss, nested CV, safety statement) |
| Evidence files | `docs/datasets/hrdina_aidecay.md`, `hrdina_tree_labels.csv` (team Drive), analysis in this document |

## 0. Summary in five lines

1. Yes, the problem statement must change. The data we can actually get have **no thermal images**, are **park trees** (no paved pits), and are **small** (280 trees).
2. The core idea stays: rank trees for inspection from multi-view photos, check against tomography, test anomaly gating, compare classical and quantum anomaly scores.
3. Two of the four cues change: thermal `τ` → **stem-shape irregularity `ω`**, sealing `s` → **basal flare `β`**. The 4-cue interface, encoding, rotations and gate stay the same.
4. The **primary question changes**. It becomes "do photos add value over basic tree data (species, size)?", tested under grouped spatial validation. The quantum comparison becomes a pre-declared **non-inferiority** test. The sample cannot support an "advantage" claim.
5. Update 14 Dec 2026: the **145 unlabelled Mašťov trees** were labelled from their raw time-of-flight data plus the author's severity (§5): 132 labelled, 13 uncertain. The study now has **267 labelled sheet trees, 84 decayed (31 %)**; **262 of them (83 decayed) have photos**, i.e. scenario B in §8.

## 1. Why the locked design cannot run as written

### 1.1 What the real data contain (checked 14 Dec 2026)

| Locked design assumes | Real data (Hrdina AiDecayData) | Consequence |
|---|---|---|
| RGB + thermal at 08:30 and 18:30 | RGB only; the author confirmed there are no thermal images | `τ` impossible → DR-14 applies |
| Street trees in sealed pits | Park trees on leaf litter / wood chips (castle park, rope-climbing park) | `s` has no variation → no information |
| 6 photos at fixed bearings | Continuous photo spiral, ≈3 rings, typically 50–150 photos per tree; backpack marks north | 6 views recoverable (backpack method, `treescreen.data.hrdina`) |
| Tomography % at 30 % threshold | ArborSonic 3D defect area % per height (`hrdina_tree_labels_v3.csv`): 123 sheet trees from reports, 12 from stored 2D tomogram images (MAE 0.6 pp), 144 Mašťov trees measured from the author's 3D tomogram pictures (MAE 1.5 pp, 25/26 agree at 30 %); 1 uncertain | Label is available, height aggregation must be defined |
| Sampling probabilities `p_i` | Not documented | `p_i = 1` assumption, stated |
| Street blocks / wards in Mumbai | 4 localities; 7 rope-park circuits (plus a playground group whose trees are not in the sheet); Mašťov by survey date | New grouping (§6) |
| ≈670 tomograms for tight intervals (MASTER §8.4) | ≈280 trees at best | Pilot-scale claims only (§8) |

### 1.2 Label and confounding structure (descriptive, no model fitted)

* Labelled now: 135 trees in the sheet, **28 at ≥30 %** (20.7 %). By place: rope park 18/94, Karlovy Vary 4/10, Mašťov 6/28, Hory 0/3.
* **11 of the 28 positives sit in one rope-park circuit** (`vysoky-okruh`, 11 of its 22 trees). A model trained on today's labels could learn "which circuit" instead of "what decay looks like".
* All 145 unlabelled trees are in Mašťov (broadleaved, older park trees). Their subjective severity (from the tomograms) is ≥2 for 62 of them.
* Among labelled trees, severity predicts the measured label well: P(≥30 % | severity ≥ 2) = 25/29 = 0.86; P(≥30 % | severity ≤ 1) = 3/106 = 0.03. Expected positives after labelling Mašťov: about **84 of ≈280 (≈30 %)**.
* Hrdina's stem-shape note is linked to severity ≥ 2: irregular 53/116 (46 %) vs regular 36/149 (24 %), odds ratio ≈ 2.6. This was observed during data inspection, so it is **hypothesis-generating only** (§4.3).

### 1.3 What the literature says (targeted search, 14 Dec 2026; not systematic)

* The closest study predicts internal decay of these same kinds of trees from **3D point clouds** of the stem base (PointNet). Mean validation accuracy was 65.5 % (conifers), 58.4 % (broadleaves) and 57.7 % (mixed), with no separate test set [R1]. We found **no study that predicts tomography-measured internal decay of standing trees from multi-view ground-level RGB photos**.
* A CNN on RGB images of Scots pine *log ends* reached 63 ± 6 % accuracy for root rot on independent test data [R2]. Images of the cut face carry only a weak signal; standing-tree photos will be harder.
* In landscape oaks (186 trees), diameter, visible symptoms and species were the best predictors of decay incidence [R3]. **A covariate-only baseline is therefore the bar any image model must clear.**
* In managed Norway spruce, visual assessment showed no relationship with decay seen on stumps [R4]. Most of our rope-park trees are spruce, so **a weak signal in conifers is a plausible, reportable outcome**.
* Trees with hollows, cavities or fruiting bodies are common, and only a small share of them are high-risk by sonic tomography [R5]. Visible signs alone have low precision.
* Random cross-validation over-states performance when samples are spatially dependent; blocked validation is needed [R6, R7].
* Thermal imaging of trunks has some supporting studies [R8, R9], but results depend on conditions and none validates our `τ` definition. That is consistent with the original PDF's own warning.

**Revised gap statement (to replace MASTER §4):** "In the literature we examined, no study predicts tomography-measured internal decay of standing trees from multi-view ground-level photographs. None tests whether such photographs add information beyond basic tree covariates under spatially grouped validation, or whether anomaly scores learned from sound trees improve the weighting of image-derived cues. The closest work used 3D point clouds and reported 58–66 % validation accuracy without an independent test set [R1]." A systematic search (IEEE Xplore, Scopus, Web of Science) is still required before submission.

## 2. What stays (protected core)

Prioritisation, never certification, with the severe-defect override (DR-13). Detectors fitted only on tomography-confirmed sound views of each training fold (DR-03). Fixed encoding `φ = π tanh(x/2)` (DR-04). Four cue-order rotations × 8 angles (DR-05). Unentangled control reading all four cues (DR-06). Gate `g = 1 + tanh(γρ + δq)` (DR-07). Circular multi-view model (DR-08) and loss (DR-09, with `p_i = 1`). Percentile scale and audit (DR-15, DR-16). Tuning only in inner folds with equal budgets (DR-17). All Phase 1–3 code keeps working; only the cue definitions and evaluation settings change.

## 3. Changes requested

| # | Item | Locked / current | Proposed | DR |
|---|---|---|---|---|
| C1 | Primary question | Does the quantum gate beat the classical gate (M4 vs M2)? | Does the multi-view photo model rank decayed trees better than a covariate-only model (M0 vs B1-cov)? | DR-11 |
| C2 | Quantum comparison | Primary contrast | Pre-declared **non-inferiority** of M4 vs M2 (margin §7.4); secondary | DR-11 |
| C3 | Cue vector | `[a, s, λ, τ]` | Cue set `park_rgb_v1 = [a, β, λ, ω]` (§4); the Mumbai cue set `[a, s, λ, τ]` stays defined for future street/thermal data | DR-18, DR-52 |
| C4 | Thermal | Core input | Not available; DR-14 applied; thermal kept as a future module | DR-14 |
| C5 | Label | ≥30 % compromised cross-section | ArborSonic defect area %, **maximum over scanned heights**; sensitivity analyses: scan nearest 1.3 m, 20 %/40 % thresholds, protocol-only labels | DR-01 (clarified) |
| C6 | Validation groups | Street block / ward | Block = rope-park circuit, Karlovy Vary, Hory, Mašťov survey date; second axis = locality (site transfer) | DR-10, DR-35 |
| C7 | Inspection budget | b = 10 % default | b = 30 % primary (≈ expected prevalence; fixed now, before any results); recall–budget curve reported | DR-12, DR-64 |
| C8 | New baseline | B1 = covariates + tree-level cues | Add **B1-cov** = covariates only (genus, leaf type, height, DBH) | DR-11 |
| C9 | Leakage list | — | Banned inputs (§6.3) written into code checks | DR-47 |
| C10 | QAE circuit | Blocked | Concrete proposal (§9) for lead approval | DR-31 |

## 4. Revised problem statement and research questions

### 4.1 Problem statement (replaces MASTER §3)

For each tree *i* with up to six ground-level RGB views (bearings from the north marker, mask `m_v`), four image-derived cues per view `x_v = [a_v, β_v, λ_v, ω_v]` with quality `q_v`, and covariates `u_i` (genus, leaf type, height, DBH), estimate the probability that acoustic tomography shows **≥30 % defect area** at any scanned height. Rank trees so that an inspection budget of *b* = 30 % of trees captures as many of them as possible. Data: 280 park trees in Czechia (pilot). Mumbai street trees are the target setting, but conclusions do not transfer to them without local validation.

### 4.2 Research questions and hypotheses (pre-specified)

| RQ | Question | Test | Role |
|---|---|---|---|
| RQ1 | Do multi-view photos add ranking value over covariates? | H1: recall@30 % (M0) − recall@30 % (B1-cov) > 0; paired block bootstrap, one-sided α = 0.05; PR-AUC as co-primary descriptor | **Primary** |
| RQ2 | Does anomaly gating help the photo model? | M2 − M0 (and M1, M3 − M0): estimates with 95 % CI, Holm-adjusted | Secondary |
| RQ3 | Is the quantum gate as good as the classical gate? | Non-inferiority: lower 95 % bound of AUC(M4) − AUC(M2) > −0.05 | Secondary (after DR-31) |
| RQ4 | Does a model trained in one park work in the other? | Leave-one-locality-out (Mašťov ↔ rope park), with the drop reported | Exploratory |
| RQ5 | Which cues carry the signal, and is it the same in conifers and broadleaves? | Cue ablations; results by leaf type | Exploratory |
| — | Strong image baseline | B3 (pretrained image network on masked trunk crops + covariates) | Comparator |

A null result in RQ1 for conifers, or in RQ2/RQ3, is a valid outcome and will be reported (consistent with [R4] and the original PDF).

### 4.3 Revised cue set `park_rgb_v1`

All four cues come from the six chosen RGB views, and all are scale-free or scaled by DBH. Each has a physical reason and a validity check that does not use the decay label.

| Cue | Definition (per view) | Why it can relate to internal decay | Validity check (label-free) |
|---|---|---|---|
| `a` visible defect area | Area of cavities/openings, fungal fruiting bodies, wounds and dead bark ÷ trunk area, in 0–2 m above ground | External signs of decay used in visual tree assessment [R3, R5] | Agreement with manual masks on an annotated subset (IoU/Dice) |
| `β` basal flare | `w(0.3 m) / w(1.3 m) − 1`, the trunk width ratio at two heights (metres from DBH-based scale, Phase 2 DR-42 method) | Swelling and buttressing are classic adaptive-growth responses around decay (VTA, [R10]) | Repeatability across the 3 photo rings |
| `λ` lean | Unchanged (Eq. A) | Unchanged | Unchanged (simulated pinhole test); real-error check on trees with photogrammetry |
| `ω` stem irregularity | `|w_v − ŵ_v| / ŵ_v` at 1.0 m, where `ŵ_v` is the width predicted by an ellipse fitted to all usable views' widths `w(θ) = 2·sqrt(A²cos²(θ−φ) + B²sin²(θ−φ))` | Fluting, ribs and cavity openings break the smooth cross-section; Hrdina's stem-shape note links to severity (§1.2, hypothesis-generating) | Agreement with Hrdina's regular/irregular note (not the label) |

Code impact: replace the hard-coded `CUES = (cue_a, cue_s, cue_lambda, cue_tau)` in `treescreen.anomaly.sound` with the cue names from the feature manifest. Add `cue_beta` and `cue_omega` to Contract C2 under a `cue_set` field, and keep the Mumbai cue set. Phase 3 algorithms are unchanged; they already work on any 4-column cue matrix.

## 5. Reference standard (labels)

* `compromised_pct` = ArborSonic 3D defect area (%), from the official protocol where it exists, otherwise our calibrated colour measurement of the stored tomogram (method and check in `docs/datasets/hrdina_aidecay.md`).
* Aggregation: **maximum over scanned heights** (the weakest cross-section matters for stability). Sensitivity: the scan nearest 1.3 m.
* Tomography is the reference, not the truth. Acoustic tomography misses early decay [R4] and can over-state damage in some trees (Korean beetle study). Label error is noted as a limitation.
* `label_source` is kept per tree. A sensitivity analysis uses protocol labels only.
* **Trees without a defect-area value (145, Mašťov) — done 14 Dec 2026:** estimated from raw time-of-flight data and accepted only when the estimate and the author's severity agree (`scripts/16_tof_labels.py`; validation by spatial group: agreement in 93 % of checked trees, 96 % correct when they agree). 132 labelled, 13 `uncertain`. **Correction (16 Dec 2026):** the training set included the 8 playground scans the author said to ignore (rain-affected); the script now uses sheet trees only, and the labels must be re-made (v3) before use. The author's severity is read from the same tomograms, so agreement is not independent confirmation. He does not know ArborSonic's defect-area formula and no cut sections were checked, so the label is named "ArborSonic defect area ≥ 30 %". Sensitivity analyses: (a) measured labels only (protocol + image), (b) all labels with uncertain trees set to decayed, (c) set to sound. **Protocol re-read (16 Dec 2026):** all 148 Word reports in `01-Improved` were read again with `treescreen.data.protocols` (height from the report's height column, not the layer name). 123 sheet trees have a report (was 104: 19 reports named by circuit code were missed). 23 labels change, none across 30 %; the largest is one tree whose missed 0.5 m layer raises its maximum from 30 % to above 50 %. All reports use the circle sensor layout from 2022, while most `01-Improved` files now hold measured positions, so the label is the 2022 device value; this is stated in the paper. **3D pictures (16 Dec 2026, label decision taken by Tanish):** the author's exported 3D tomogram pictures of the 173 Mašťov trees (`SharedWithCustomer/Pictures-Tomograms`) are measured with `treescreen.data.tomogram_pictures` and replace the time-of-flight + severity labels for 144 trees (10 previously uncertain). Against the 26 Mašťov reports: per-height MAE 1.5 pp, 25/26 on the same side of 30 %; against the time-of-flight labels 128/134 agree. The labels therefore no longer depend on the subjective severity, which removes the circularity noted above; the time-of-flight estimate is kept as a cross-check. Result: 279 of 280 trees labelled, 87 decayed; 274 labelled trees with photos (86 decayed).

## 6. Validation design

### 6.1 Groups and folds

* `street_block_id` = rope-park circuit (7), Karlovy Vary riverside (1), Hory (1), Mašťov survey date (24): 33 groups of 1–23 trees. Trees measured on the same day lie along the same route, so date is a spatial proxy.
* Outer CV: 5 folds grouped by block, balancing positives across folds (DR-70), **repeated with 5 seeds** because of the small sample. Inner CV: 4 grouped folds for tuning and calibration.
* Site transfer (RQ4): train Mašťov → test rope park and the reverse. Karlovy Vary and Hory are too small to be test sites on their own; they stay in training.

### 6.2 Shortcut controls (the main threat in a small two-site dataset)

1. **B1-cov baseline**: species and size alone (§3, C8).
2. **Masked inputs**: image models see trunk-masked crops, not backgrounds. Rope-park platforms, ropes and fences would otherwise identify circuits.
3. **Stratified reporting** by leaf type and by site.
4. **Within-block label-permutation test** of the final model: performance must collapse when labels are shuffled within blocks.

### 6.3 Banned inputs (enforced in code, fail closed)

Subjective severity, decay presence, the `felled` column (a felling recommendation, not a record of felling), tomograph levels, `label_source`, locality/circuit/date (group variables), Hrdina's stem-shape note (used only for the `ω` validity check), and any `Po` (after chalk marking) photo. The only tomography-derived input allowed is **circumference → DBH**, because a tape measure gives the same value in practice. Extraction from the `.f3d` files is still to be verified.

## 7. Metrics and analysis plan (to be frozen before any outer-fold result)

1. **Primary metric:** recall within the top 30 % of trees ranked by predicted risk (unweighted, `p_i = 1`), from pooled out-of-fold predictions. 95 % CI by block bootstrap (2,000 resamples, paired across models).
2. **Also reported:** PR-AUC, ROC-AUC, recall–budget curve (b = 10–50 %), Brier score, and calibration intercept/slope (within this dataset only).
3. **Multiplicity:** H1 is the single primary test. RQ2 contrasts are Holm-adjusted. RQ4–RQ5 are exploratory.
4. **Non-inferiority margin for RQ3:** ΔAUC = −0.05, chosen from what the sample can resolve (§8), not from any result.
5. **Fixed before results:** hyperparameter search spaces and equal budgets for B1-cov, B1, B2, B3, M0–M4; seeds; the label aggregation rule; the azimuth ring used. Freeze them in `docs/analysis_plan_v1.md` with a git tag before the first outer-fold run (DR-63).

## 8. What this sample can and cannot show

Normal-approximation figures (Hanley–McNeil for AUC). Clustering widens all intervals (design effect ≈ 1.3–2.0 for ICC 0.05–0.15 with ≈8 trees per block).

| Scenario | Positives / negatives | ±95 % CI on AUC 0.75 | Smallest detectable AUC difference between two models (80 % power, prediction correlation 0.7) | ±95 % CI on recall 0.7 |
|---|---|---|---|---|
| A: labels today | 28 / 107 | ±0.11 | 0.12 | ±0.17 |
| B: Mašťov labelled via ArborSonic (trees with photos) | 83 / 179 | ±0.07 | 0.07 | ±0.10 |
| C: broadleaves only (from B) | ≈62 / ≈103 | ±0.08 | 0.09 | ±0.11 |

Reading: RQ1 is answerable in scenario B if photos add roughly ≥0.07 AUC over covariates. Gate effects (RQ2) and the quantum comparison (RQ3) are probably smaller than the detectable difference, so they are reported as **estimates with intervals and a non-inferiority test**, never as "advantage". Scenario A is too small for any primary claim. A 10 % budget would cap recall at 0.33 when prevalence is 30 %; this is why C7 moves the budget to 30 %.

## 9. Unblocking the quantum track (proposal for DR-31)

Fixed by the plan: 4 qubits, 2 layers, 8 trainable angles per rotation, CNOT entanglement, trash qubits = wires 2 and 3. **Proposed circuit, per rotation k:** encode `RY(φ_j)` on wire j; then, for each layer ℓ = 1, 2: `RY(θ_{k,ℓ,j})` on wires 0–3, followed by `CNOT(0→1)`, `CNOT(1→2)`, `CNOT(2→3)`. That gives 4 + 4 = 8 angles per rotation and 32 in total. Distance `d = 1 − P(wires 2,3 = |00⟩)` (Eq. C); loss Eq. B. Initialisation: Gaussian with σ = 0.1 (our choice; the PDF cites Gaussian initialisation as a way to avoid vanishing gradients). Optimiser and budget mirror the classical AE (Adam, same steps and restarts; DR-54/55). The spec still needs the lead's approval and unit tests (parameter count 32, loss given known states) before M4 is run.

## 10. Risks and contingencies

| Risk | Likelihood | Effect | Plan |
|---|---|---|---|
| Time-of-flight labels carry error | Medium | Some label noise in Mašťov | Agreement rule with severity; sensitivity analyses (§5); report label source |
| Backpack detection fails on some trees | Medium | Views missing | Manual anchor marking (1 click per tree), or SfM camera poses |
| Defect segmentation (`a`) is poor on real bark | Medium | Weak cue | Annotate ≈300 views (DR-45); rely on geometric cues and B3 |
| No signal in conifers [R4] | Medium | Mixed result | Stratified reporting; a real finding |
| Shortcut via site/species | High without controls | Inflated results | §6.2 controls; B1-cov baseline |
| Over-fitting by repeated looks | Medium | Invalid inference | Frozen analysis plan (§7.5) |
| Transfer to Mumbai | Certain gap | Limited claims | State plainly; Mumbai pilot with thermal and street sites as the next study (DR-71) |
| Data permissions | Low | Publication issue | Confirm with Dr Hrdina: research use, citation, no raw redistribution, derived features in the paper |

## 11. Work items if approved (by phase owner)

* **Phase 1 (Saee):** run `15_ingest_hrdina.py` on the Drive copy; validate; make grouped, repeated splits (§6.1); add the banned-input check.
* **Phase 2 (Avani):** real trunk segmentation (SAM/Mask2Former, DR-41); implement `β` and `ω` with validity checks; defect-mask annotation protocol for `a` (DR-45); DBH from circumference; cue-set field in Contract C2.
* **Phase 3 (Tanish):** read cue names from the manifest; write the DR-31 circuit spec (§9) and its tests; B1-cov baseline; the non-inferiority test helper.
* **Phase 4 (Aashka):** freeze `analysis_plan_v1.md`; B3 on masked crops; repeated nested CV; metrics and block bootstrap (§7); shortcut controls (§6.2).
* **Data:** done — Mašťov labels from time-of-flight + severity (§5). Optional check: open a few Mašťov projects in ArborSonic 3D and compare its defect area with our estimates.

## 12. Decisions needed from the project lead

- [ ] Approve RQ1 as the primary question and M4 vs M2 as non-inferiority (C1, C2)
- [ ] Approve cue set `park_rgb_v1` (C3)
- [ ] Approve label = maximum defect area over heights, with the sensitivity analyses (C5)
- [ ] Approve groups and repeated grouped CV (C6)
- [ ] Approve b = 30 % as the primary budget (C7)
- [ ] Approve `p_i = 1` as a stated assumption
- [ ] Approve or amend the DR-31 circuit (§9)
- [ ] Set the date to freeze `analysis_plan_v1.md`

Alternatives considered: (1) **Keep the locked design and wait for Mumbai data with thermal.** Rejected: there is no data source or timeline. (2) **Switch to the São Paulo tabular data.** Rejected as the main study, because it has no images and decay is measured at the root collar; kept as a possible external tabular benchmark. (3) **Use severity 0–3 as the label for all trees.** Rejected as primary because it is subjective; kept as a fallback sensitivity analysis.

## References (verify full details before submission)

* [R1] Hrdina M., Surový P. (2023). Internal tree trunk decay detection using close-range remote sensing data and the PointNet deep learning method. *Remote Sensing* 15(24): 5712. doi:10.3390/rs15245712
* [R2] Scots pine root rot from log-end RGB images with CNNs; *International Journal of Forest Engineering* (2024), doi:10.1080/14942119.2024.2327247
* [R3] Brazee N.J., Burcham D.C. (2023). Internal decay in landscape oaks (*Quercus* spp.): incidence, severity, explanatory variables, and estimates of strength loss. *Forests* 14(5): 978. doi:10.3390/f14050978
* [R4] The application of sonic tomography (PiCUS 3) to detect and quantify hidden wood decay in managed Norway spruce stands. *Forests* (2022) 13(8): 1260. doi:10.3390/f13081260
* [R5] Potential hazard characteristics of trees with hollows, cavities and fruiting bodies growing along pedestrian routes. *Scientific Reports* (2022) 12. doi:10.1038/s41598-022-25946-0
* [R6] Stock A., Gregr E.J., Chan K.M.A. (2023). Data leakage jeopardizes ecological applications of machine learning. *Nature Ecology & Evolution* 7: 1743–1745. doi:10.1038/s41559-023-02162-1
* [R7] Spatial autocorrelation and CNN validation with blocked hold-outs (tree species segmentation from drone images), KIT repository 1000156879
* [R8] Catena A. (2003). Thermography reveals hidden tree decay. *Arboricultural Journal* 27: 27–42
* [R9] IR camera stem temperature versus internal condition (Singapore). *Arboriculture & Urban Forestry* 39(1): 31 (authors to be confirmed)
* [R10] Mattheck C., Breloer H. (1994). *The Body Language of Trees: A Handbook for Failure Analysis.* HMSO, London
* Korean beetle study: Lee B., Son S., Jung J., Park Y. (2024). *Forests* 15(7): 1231. doi:10.3390/f15071231
