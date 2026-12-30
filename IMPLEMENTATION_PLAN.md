# IMPLEMENTATION_PLAN.md: who does what, and how far we are

> **What this file is for.** The shared plan for the remaining implementation work: every task, its owner, what it needs, its status and where the result is. Open it to see what the others have done, what they are on now and what is left.
>
> **Scope.** Implementation only. Paper writing is planned later.
>
> **Related files.** [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) records the evidence (test runs, file lists). [`MASTER_PROJECT.md`](MASTER_PROJECT.md) holds the method. [`docs/decisions/CR-3-real-data-rescope.md`](docs/decisions/CR-3-real-data-rescope.md) holds the real-data re-scope. For the remaining work, this file replaces the work items in CR-3 §11 and the person-by-phase split in MASTER §27–28.

| Field | Value |
|---|---|
| Last updated | 2026-12-17 |
| Updated by | Avani (Step 0) |
| Team | Tanish (real data), Avani (segmentation and cues), Saee (splits, runner, evaluation), Aashka (models and quantum) |
| Stages | 1 Data and setup · 2 Build and check · 3 Final run (not the old Phase 1–4 of MASTER) |

**Status key:** ⬜ todo · 🟡 doing · ✅ done · ⛔ blocked (say why in Evidence)

---

## 1. Now

Update your own row whenever you start or finish something.

| Person | Working on | Next | Waiting for |
|---|---|---|---|
| Tanish | Stage 1 data done: `stage1_dataset_v3` VALID (143 trees × 6 views), 116 agent reference outlines (CR-5), counts in `docs/datasets/stage1_counts.md`, code on Saee's main | Later integration runs with the other streams | — (photo gaps settled by CR-4, no human annotator: CR-5) |
| Avani | Step 0 done (0.1–0.5), pull request in review | V1 segmentation v2 | Step 0 reviews: Saee (formats, fake files), Aashka (model interface), Tanish (outline rules, data columns) |
| Saee | S6/S7 finalised for 2-day team review on `eval/analysis-plan-final`; PR 1 (S2–S5) merged (`5b08518`) | 2-day team review, OSF registration after `P-G01`/`P-C01`/`P-S01`, PR 2 review/merge | Tanish (`P-G01`/`P-C01`/`P-S01`), team review + all-four sign-off, Avani/Tanish nullable-`azimuth_deg` update, K8/V6 for I2 |
| Aashka | K6 DR-31 quantum circuit | K1, K2 models | Step 0 (Avani) |

---

## 2. How the work fits together

After Step 0 (set up by Avani, 1–2 days), each person works in their own stream. A task depends on that person's earlier tasks or on Step 0; the few hand-offs between people are named in the "Needs" column. The streams meet only at three integration points (I1–I3), where Tanish runs everyone's merged code on the real data, and at two gates, which are checklists the four of us go through together.

```mermaid
flowchart LR
  S0["Step 0<br/>setup by Avani<br/>1–2 days"]
  subgraph Tanish
    T["T1–T11<br/>real data"]
  end
  subgraph Avani
    V["V1–V7<br/>segmentation and cues"]
  end
  subgraph Saee
    S["S1–S8<br/>splits, runner, evaluation"]
  end
  subgraph Aashka
    K["K1–K8<br/>models and quantum"]
  end
  S0 --> T & V & S & K
  T --> I1{{"I1 photos run"}}
  V -- "V6 merged" --> I1
  T -- "CR-3, VALID data, groups" --> G1{"Gate 1"}
  S -- "folds, OSF plan" --> G1
  I1 --> I2{{"I2 dry run"}}
  G1 --> I2
  S -- "S8 merged" --> I2
  K -- "K8 merged" --> I2
  I2 --> G2{"Gate 2"}
  G2 --> I3{{"I3 final run"}}
```

---

## 3. Step 0: setup (Avani, 1–2 days)

Avani does all of Step 0 in one pull request. Each of the others reviews the part they will use: Saee the formats and fake files, Aashka the model interface, Tanish the outline rules and the data columns. Once the formats and fake files exist, nobody waits for a teammate's real output. Until then, the others start the tasks that need nothing (T1–T6, S1, S6, K6).

| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| 0.1 | Define the file formats: `context.csv`, `groups.csv`, `folds.csv`, trunk masks, feature table, embeddings, predictions | Avani | ✅ | `src/treescreen/interfaces/formats.py` (8 formats + validators, banned-input check), `bundle.py`; spec in `docs/interfaces.md` §2; branch `setup/step0-interfaces` |
| 0.2 | Define the model interface: a model is fitted on the training trees of a fold and returns one score per test tree | Avani | ✅ | `src/treescreen/interfaces/model.py` (`TrainData`/`TestData`/`TreeModel`, `build_fold`, `check_scores`, `run_local_cv`, `RandomScoreModel`); `docs/interfaces.md` §3; branch `setup/step0-interfaces` |
| 0.3 | Set the outline rules (what counts as trunk, tool, file names) and write `docs/annotation_guide.md` | Avani | ✅ | `docs/annotation_guide.md` (LabelMe, offline); converter `src/treescreen/interfaces/masks.py` + `scripts/17_outlines_to_masks.py`; branch `setup/step0-interfaces` |
| 0.4 | Write the formats and the interface in `docs/interfaces.md` (extends `docs/dataset_schema.md` and `docs/anomaly_interface.md`) | Avani | ✅ | `docs/interfaces.md` (links `dataset_schema.md`, `anomaly_interface.md`, CR-3); branch `setup/step0-interfaces` |
| 0.5 | Make small fake files for every format in `tests/fixtures/`, so every stream runs without the real data | Avani | ✅ | `tests/fixtures/step0/` (24 FAKE trees, all formats) from `scripts/18_make_fake_files.py`; 41 tests in `tests/interfaces/`; full suite 216 passed; branch `setup/step0-interfaces` |

---

## 4. Streams

### 4.1 Tanish: the real data

Every task that touches the real photos, scans or labels. Tanish shares scores, counts and failure summaries, never the data.

| ID | Task | Stage | Needs | Status | Evidence |
|---|---|---|---|---|---|
| T1 | Push the data pull request (`data/hrdina-ingest`) and answer review comments | 1 | — | ✅ | Clean ingestion branch merged into the team's new private repository on 18 Dec (merge `753aa0e`); review was waived by the project lead. |
| T2 | Mark CR-3 as accepted (see §6) | 1 | — | ✅ | status line in `docs/decisions/CR-3-real-data-rescope.md`, on `data/hrdina-ingest` |
| T3 | Run the backpack view picker (`scripts/14_detect_backpack.py`) on 3 trees, then on all trees with photos | 1 | — | ✅ | Run on all 278 trees with photos (2026-12-22, Colab T4, YOLO11x): 22,662 photos, bag found in 5,707. Rings now use both passes: bag centred in front of the camera = north, behind the trunk = south, including hidden passes interpolated from the bag crossing the photo. 143 trees (51 %) get a full first turn automatically; checked by eye on one tree. Detections: `Tree_Decay_private_work/stage1/backpack_detections_yolo11x.csv` (Drive). |
| T4 | Check 30 random trees by eye, fix failures by hand, save `detections.csv` (Drive) | 1 | T3 | ✅ | 30-tree check done (Drive `view_check_30/view_check_log.csv`): 27 consistent, 2 unclear, 1 wrong (ID sheet as north view); all 6 ID-sheet north views excluded (`view_exclusions.csv`). Of the 78 trees that show the bag but got no ring, 4 were fixed by hand (`manual_anchors.csv`); the other 74 cannot be oriented without a person and get no views, like the 57 without the bag and the 10 with shared photo folders (CR-4). |
| T5 | Build the Stage 1 dataset in Drive (`scripts/15_ingest_hrdina.py`) and run `scripts/01_validate_dataset.py` until it reports VALID | 1 | T4 | ✅ | Current build `Tree_Decay_private_work/stage1/stage1_dataset_v3` (2026-12-23): 280 trees, 279 tomograms, 143 trees with all 6 views (858 views; 24 from hand-checked north frames). Validator: **VALID**. Rebuild into a new folder after more manual anchors. |
| T6 | Record the labels checksum (§7) and finish the data card: counts, label sources, flags, exclusions | 1 | — | ✅ | v3 SHA-256 verified; 123/12/144/1 + 274 Pred/86 decayed + 25/26 vs 24/25 reconciled in `docs/datasets/hrdina_aidecay.md` |
| T7 | Build `context.csv`: genus, leaf type, height, DBH from the scan circumference (site and survey date go only in `groups.csv`) | 1 | 0.1 | ✅ | `scripts/19_build_step0_tables.py`; private validated CSVs in `Tree_Decay_data/work/`; scan-derived DBH caveat documented |
| T8 | Build `groups.csv`: the 33 groups (7 rope-park circuits, 24 Mašťov survey dates, Karlovy Vary, Hory) | 1 | 0.1 | ✅ | 33 groups verified (0 mismatches, 280 & 275 sets) in `Tree_Decay_data/work/`; survey-date spatial proxy limitation documented |
| T9 | Send Saee the data counts for the analysis plan | 1 | T5, T6 | ✅ | `docs/datasets/stage1_counts.md` (aggregates of build v3): 143 usable trees, 39 decayed (y_30); 136 labelled trees left out, 48 decayed. Full JSON in Drive (`dataset_counts.json`). |
| T10 | Email Dr Hrdina the open questions about the data | 1 | — | ✅ | Sent; Dr Hrdina replied once and cannot be contacted further. Remaining photo questions are settled by `docs/decisions/CR-4-stage1-photo-gaps.md`. |
| T11 | Pick 40 trees × 3 views spread over sites and months, and draw the 120 trunk outlines | 2 | 0.3 | ✅ | No human annotator (CR-5): 116 of 120 outlines made by an agent (CLIPSeg + GrabCut proposals, each checked and fixed by eye; 4 left out), converted with `scripts/17_outlines_to_masks.py --annotator agent_claude` into `stage1_dataset_v3/masks.csv` (VALID). Repeat IoU on 10 views: median 0.953. Use for gross failures only; replace with human outlines if a person becomes available. |

### 4.2 Avani: trunk segmentation, cues and image embeddings

Built on 20–30 of her own phone photos of trees (a circle around the trunk, trunk in the middle) and on the fake files from Step 0. No need for the dataset.

| ID | Task | Stage | Needs | Status | Evidence |
|---|---|---|---|---|---|
| V1 | Segmentation v2: the current method plus a promptable model (for example SAM); one function returns a trunk mask per photo | 2 | 0.1 | ⬜ | |
| V2 | Scoring script: overlap (IoU) between masks and the check outlines, reported by site and view | 2 | 0.1, 0.3 | ⬜ | |
| V3 | Cue set `park_rgb_v1`: add β (basal flare) and ω (stem irregularity) from the trunk mask, update a and λ, take τ and s out of the config | 2 | V1 | ⬜ | |
| V4 | Repeatability code: how stable each cue is across different 6-view draws | 2 | V3 | ⬜ | |
| V5 | Embedding extractor: a frozen pretrained network (for example DINOv2) on trunk crops, batched and cached, ready for Colab; plus baseline B3 (embeddings + covariates) built to the interface | 2 | V1, 0.2 | ⬜ | |
| V6 | Merge V1–V5 by pull request, ready for Tanish to run at I1 | 2 | V1–V5 | ⬜ | |
| V7 | Fix segmentation from Tanish's I1 quality report until the quality set in the analysis plan is met | 2 | I1 report | ⬜ | |

### 4.3 Saee: splits, the runner, evaluation and the analysis plan

The code that decides which trees train and which test, the code that scores the results, and the plan that fixes the analysis before any real label is used. All of it runs on the fake files.

| ID | Task | Stage | Needs | Status | Evidence |
|---|---|---|---|---|---|
| S1 | Review and merge pull requests as they arrive, first the data pull request: tests pass, no real data in the changes | 1 | — | 🟡 | PR 1 (`eval/grouped-cv` → `main`) merged (`5b08518`), T1 (`data/hrdina-ingest`) integrated via `3befc74` / `8847764`; S2–S5 intact and verified; waiting on K6 (DR-31) and V6 (`feat/segmentation-v2`) PRs |
| S2 | Splits v2: folds from any `groups.csv`; 5 × 5 repeated grouped cross-validation, nested inner folds, fixed seeds | 1 | 0.1, 0.5 | ✅ | `src/treescreen/data/splits.py` (`make_repeated_grouped_folds`), `scripts/19_make_folds.py`, `tests/data/test_folds_v2.py` — merged in `5b08518`, verified on `eval/analysis-plan-final` |
| S3 | Cross-validation runner: fits any model that follows the interface over `folds.csv`, makes choices on inner folds only, writes per-tree predictions | 2 | S2, 0.2 | ✅ | `src/treescreen/pipeline/cv_runner.py`, `scripts/20_run_cv.py`, `tests/pipeline/test_cv_runner.py` — merged in `5b08518`, verified on `eval/analysis-plan-final` |
| S4 | Evaluation module: AUC, PR-AUC, recall at a 30 % inspection budget, calibration, block-bootstrap intervals by group, paired AUC difference, non-inferiority test | 2 | 0.1 | ✅ | `src/treescreen/evaluation/{metrics,bootstrap}.py`, `scripts/21_evaluate.py`, `tests/evaluation/test_evaluation.py` — merged in `5b08518`, verified (`n_boot=2000` draws `n_groups` groups with replacement) |
| S5 | Leakage tests and the shuffled-label harness: no test-fold tree in training; detectors see only sound trees | 2 | S3 | ✅ | `tests/evaluation/test_leakage_and_shuffle.py` + `shuffle_labels` — merged in `5b08518`, verified on `eval/analysis-plan-final` |
| S6 | Draft the analysis plan: question, primary endpoint, models, metrics, 0.05 AUC margin, 30 % budget, shortcut checks, sensitivity runs; counts left as placeholders | 1 | — | 🟡 | `docs/analysis_plan_v1.md` updated with authoritative `stage1_counts.md` figures, photo-selection bias, bearing sensitivity (`DR-73`), and prior knowledge statement; pending `P-G01`/`P-C01`/`P-S01` + team review |
| S7 | Share the plan with all four for a two-day review, fill in the counts from T9, register it on OSF, log it in the decision register | 1 | S6, T9 | 🟡 | `docs/analysis_plan_review.md` aligned (not started, blank sign-offs), `docs/osf_registration_draft.md` created (`DRAFT: NOT REGISTERED`), `DR-73` logged in `MASTER_PROJECT.md` §36.3 (Saee decision, not team approval) |
| S8 | Merge S2–S5 by pull request, ready for Tanish to run at I2 | 2 | S2–S5 | 🟡 | S2–S5 merged (`5b08518`) and synthetic E2E verified; real I2 blocked on `K8`, `V6`, nullable-`azimuth_deg` sensitivity update, and Gate 1/OSF ordering (`P-I01`) |

### 4.4 Aashka: models, detectors, gate and quantum

Every model follows the interface from 0.2 and is tested on the fake files. A small local loop over the fake `folds.csv` is enough until Saee's runner is merged.

| ID | Task | Stage | Needs | Status | Evidence |
|---|---|---|---|---|---|
| K1 | Baselines B1-cov (covariates only: genus, leaf type, height, DBH), B1 and B2 (reuse `src/treescreen/anomaly/baselines.py`) | 2 | 0.1, 0.2 | ⬜ | |
| K2 | Multi-view model M0 (no gate): the photo model for the main question | 2 | 0.1, 0.2 | 🟡 | M0 in `src/treescreen/models/`, spec in `docs/model_spec.md`; synthetic tests only; branch `models/heads-gate-qae`, needs review |
| K3 | Classical anomaly detectors for M1–M3, fitted on sound training trees only (reuse `src/treescreen/anomaly/`) | 2 | 0.1, 0.2 | ⬜ | |
| K4 | Gated models M1–M3: the gate (`src/treescreen/gating/`) on M0 with each detector | 2 | K2, K3 | 🟡 | M1–M3: same network as M0 plus the gate, one detector each; branch `models/heads-gate-qae`, needs review |
| K5 | Season probe: do the image features predict survey month or site? (a shortcut test) | 2 | 0.1 | ⬜ | |
| K6 | DR-31: decide the quantum circuit (start from CR-3 §9 and `docs/design/qae_circuit_spec.md`), in a pull request Saee reviews | 2 | — | 🟡 | "Star" layout proposed in `docs/decisions/DR-31-qae-circuit.md`: ring and chain rate views with several abnormal cues as normal. Refuses real data until approved; branch `models/heads-gate-qae`, needs review |
| K7 | Quantum model M4: the QAE detector and the gate, as DR-31 sets out | 2 | K4, K6 | 🟡 | M4: QAE detector plus the same gate, runs in the shared runner on synthetic data; blocked on real data by K6; branch `models/heads-gate-qae`, needs review |
| K8 | Merge K1–K7 by pull request, ready for Tanish to run at I2 | 2 | K1–K7 | ⬜ | |

---

## 5. Where the streams meet

At each integration point Tanish runs the merged code from `main` on the real data in Drive and posts only summary tables. Each gate is a checklist: when every box is ticked, the four of us meet briefly and Tanish marks it done.

| ID | What happens | Stage | Needs | Run by | Status | Evidence |
|---|---|---|---|---|---|---|
| I1 | **Photos run.** Segmentation on the 120 outlined views, quality report by site and view to Avani. When the quality is met: masks, cues and embeddings for all views, and the season probe | 2 | V6, T5, T11, K5 | Tanish | ⬜ | |
| Gate 1 | Checklist below. No model is fitted on real labels before this | 1–2 | T2, T5, T6, T8, S2, S7 | All four | ⬜ | |
| I2 | **Dry run.** The whole pipeline with shuffled labels; every model should land near AUC 0.5 and the leakage tests must pass. Each owner fixes failures in their own stream | 2 | I1, Gate 1, S8, K8 | Tanish | ⬜ | |
| Gate 2 | Checklist below: go for the final run | 2 | I2 | All four | ⬜ | |
| I3 | **Final run.** Every model once on the real labels, exactly as registered. Result tables (metrics, intervals, M0 vs B1-cov, M4 vs M2 non-inferiority) go to all four | 3 | Gate 2 | Tanish | ⬜ | |

**Gate 1 checklist**

- [ ] CR-3 marked accepted (T2)
- [ ] Dataset validator reports VALID (T5)
- [ ] Labels file matches the checksum in §7 (T6)
- [ ] `groups.csv` built (T8) and `folds.csv` made from it by Saee's code (S2)
- [ ] Analysis plan registered on OSF (S7)

**Gate 2 checklist**

- [ ] Segmentation meets the quality set in the analysis plan (I1, V7)
- [ ] Season probe result handled as the plan says (I1, K5)
- [ ] Dry run clean: all models near AUC 0.5 on shuffled labels, leakage tests pass (I2)

---

## 6. Decisions made for this plan

The project has no lead, so these choices are fixed here. Anyone who disagrees raises it with Tanish before Gate 1; after Gate 1 a change is a logged decision.

- **CR-3 is accepted as written, except §9 (the DR-31 circuit), which is K6.** The main question: does the multi-view photo model M0 rank decayed trees better than covariates alone (B1-cov: genus, leaf type, height, DBH)? Primary endpoint: recall at a 30 % inspection budget, with PR-AUC alongside. Validation uses the 33 groups with 5 × 5 repeated grouped cross-validation and nested inner folds. Quantum (M4 vs M2) is a secondary non-inferiority test with a margin of −0.05 AUC.
- **Gates are checklists, not approvals.** When every box is ticked, the four meet briefly and Tanish marks the gate done.
- **New design choices are settled in a pull request** that one other member reviews, and are logged in MASTER §36 and the change log of `IMPLEMENTATION_STATUS.md` (Saee keeps the register).
- **DR-31 (the quantum circuit) is Aashka's call**, reviewed by Saee.
- **Only Tanish handles the real data and writes to Dr Hrdina.**

---

## 7. Data facts everyone can use

Aggregates only; details in [`docs/datasets/hrdina_aidecay.md`](docs/datasets/hrdina_aidecay.md). The data stay in Tanish's Drive.

| Item | Value |
|---|---|
| Source | Dr Marek Hrdina's AiDecayData: Czech park trees, RGB photos and ArborSonic 3D tomography; no thermal images |
| Trees | 280 in the sheet; 279 labelled, 1 uncertain |
| Label | decayed = ArborSonic defect area ≥ 30 % at any measured height |
| Label sources | 123 Word reports, 12 stored tomogram images, 144 exported 3D tomogram pictures (time-of-flight kept as a cross-check) |
| Decayed | 87 of 279 (31 %); 86 of the 274 labelled trees with photos |
| Groups for validation | 33 (7 rope-park circuits, 24 Mašťov survey dates, Karlovy Vary, Hory) |
| Labels file | `hrdina_tree_labels_v3.csv` (Drive, built 2026-12-16), sha256 `c192a5f2332659e5de7addfa487f6022ea6557375358c9a39234b9aecf090e2f` |
| Banned as model inputs (CR-3 §6.3) | severity, decay notes, the felling column, tomography levels, label source, site, circuit and date (group variables), and photos taken after chalk marking; the only scan-derived input allowed is DBH from the circumference |

---

## 8. What exists already

| Area | By | Where | State |
|---|---|---|---|
| Dataset schema, loaders, validator, splits (synthetic) | Saee | PR #1, `src/treescreen/data/` | merged |
| Feature extraction: segmentation interface, cues, feature store | Avani | PR #2, `src/treescreen/features/` | merged |
| Classical anomaly detectors, baselines B1/B2, fold-local pipelines | Tanish | `9de0c96`, `src/treescreen/anomaly/` | merged |
| Quantum controls, encoding, dynamic gating (QAE circuit stubbed until DR-31) | Aashka | `b39b161`, `3923442`, `src/treescreen/{quantum,gating}/` | merged |
| Real-data ingestion and labels v3: report reader, tomogram-picture reader, time-of-flight cross-check, scripts 14–16, 33 synthetic tests | Tanish | branch `data/hrdina-ingest` | ready to push (T1) |
| Real-data re-scope | Tanish | `docs/decisions/CR-3-real-data-rescope.md` | accepted 2026-12-17 |

---

## 9. Working rules

- **Branches:** one per person (`data/...`, `feat/segmentation-v2`, `eval/grouped-cv`, `models/heads-gate-qae`), merged into `main` by pull request after one other member reviews it.
- **Commits:** everyone commits under their own GitHub account.
- **No real data in Git.** No photos, scans, per-tree labels, tree IDs or per-tree values in code, tests, docs or notebooks. The repository is public. Tests use synthetic data only.
- **Real-data runs:** only Tanish runs code on the real data, always on merged code. Each run records the commit, the config and the label and fold checksums; the run log stays in Drive and one summary line goes in §10.
- **After Gate 1** any change to the plan is a logged decision (DR or CR).

**Updating this file.** In the same pull request as the work: set your task's status and fill in Evidence (pull request, commit or file), update your row in §1, and add one line at the top of §10. Edit only your own rows.

---

## 10. Progress log (newest first)

| Date | Who | What | Task |
|---|---|---|---|
| 2026-12-30 | Saee's stream (agent) | M0, gated models M1–M3, QAE circuit proposal and M4 on `models/heads-gate-qae` (synthetic tests only); counts `P-G01`, `P-C01`, `P-S01` from Tanish entered in the analysis plan and OSF draft, with proposed answers to the open items (§12.5) | K2, K4, K6, K7, S6, S7 |
| 2026-12-23 | Saee | Finalised S6 (`docs/analysis_plan_v1.md`) with authoritative `stage1_counts.md` figures, photo-selection bias, bearing sensitivity (`DR-73`), and prior knowledge statement; created `docs/osf_registration_draft.md`; aligned `docs/analysis_plan_review.md`; verified S2–S5 merged in `5b08518` (synthetic only; ready for PR 2 / 2-day review) | S1–S8 (Stage B prep) |
| 2026-12-23 | Tanish (agent) | 74 trees without a findable north left out (CR-4); 116 agent reference outlines with masks in build v3 (CR-5); Stage 1 counts doc for Saee | T4, T9, T11 |
| 2026-12-23 | Tanish (agent) | CR-4 (photo gaps, Dr Hrdina unreachable); 4 trees fixed by hand after a photo check; `stage1_dataset_v3` VALID (143 trees); counts refreshed | T4, T5, T9, T10 |
| 2026-12-22 | Tanish (agent) | 30-tree eye check; ID-sheet north views excluded; 5 tree pairs with copied photo folders get no views; rebuilt `stage1_dataset_v2` (VALID, 139 trees); outline pack of 40 trees; review sheets for 78 trees | T4, T5, T9, T11 |
| 2026-12-22 | Tanish (agent) | Backpack detection on all 278 trees; ring anchors from north and south passes (bag in front of / behind the trunk, hidden passes interpolated); Stage 1 dataset built and VALID (143 trees × 6 views); counts JSON incl. labelled trees left out; 10 new synthetic tests (290 passed) | T3, T4, T5, T9 |
| 2026-12-18 | Tanish (agent) | Backpack-anchor fix: large detector by default, resumable detection, anchor thinning, reviewer-marked anchors, review sheets, outline pack, counts script, Colab build notebook; 15 new synthetic tests (276 passed) | T3, T4, T5, T9, T11 |
| 2026-12-17 | Saee | Implemented S2–S5 (nested grouped folds, CV runner, evaluation/bootstrap, leakage & shuffle tests) and drafted S6/S7/S1/S8 docs on `eval/grouped-cv` (synthetic only; ready for PR 1 review) | S1–S8 (Stage A) |
| 2026-12-17 | Tanish (agent) | Reconciled `data/hrdina-ingest` onto `main` (`5490f22`), sanitized real IDs, fixed `arborsonic.py` XML `<Plane_Center>` order, reconciled 25/26 vs 24/25 report-picture counts, reviewed Step 0 (`step0_tanish_review.md`), added `scripts/19_build_step0_tables.py`, built/validated private `context.csv`/`groups.csv`/`labels.csv` (`Tree_Decay_data/work/`); T3–T5 were blocked on Drive RGB photos on 2026-12-17 (subsequently unblocked and reported complete 2026-12-22–2026-12-23) | T1, T6, T7, T8 |
| 2026-12-17 | Avani | Step 0 done: file formats and validators, model interface with a local CV loop, outline rules and converter, `docs/interfaces.md`, fake files for every format; pull request open for review | 0.1–0.5 |
| 2026-12-17 | Tanish | Wrote this plan: four independent streams, no lead, CR-3 accepted, paper writing left for later | — |
| 2026-12-16 | Tanish | Labels v3 built from the Drive copy; checksum recorded; branch `data/hrdina-ingest` ready to push | T1, T6 |
| 2026-12-15 | Aashka | Quantum controls and dynamic gating merged; Windows test fix | — |
| 2026-12-14 | Tanish | Inspected the Drive copy of AiDecayData; wrote CR-3 | — |
| 2026-12-11 | Tanish | Fold-local anomaly and baseline pipelines | — |
| 2026-12-11 | Avani | Feature extraction merged (PR #2) | — |
| 2026-12-07 | Saee | Dataset pipeline merged (PR #1) | — |
