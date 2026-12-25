# IMPLEMENTATION_STATUS.md — Implementation Tracker

## Saee checkpoint (Stage B prep, `eval/analysis-plan-final`) — 2026-12-23

- **Preflight verified:** `origin/main` at `5b08518` (PR #4 merge of `eval/grouped-cv`); ancestors `bc69775`, `8847764`, and `3befc74` all verified inside `origin/main`. Clean working tree on `eval/analysis-plan-final`. Zero real-data model runs or Drive links found in Git.
- **Done:** S1 verified (`5b08518`, Stage 1 docs intact, S2–S5 files unmodified since `8847764`); S2–S5 verified (`bootstrap.py` draws `n_groups` whole groups per replicate across `n_boot=2000` replicates); S6 finalised with `stage1_counts.md`, photo-selection bias (`lanovy-park` largest gap among large sites; `Karlovy-Vary` opposite on small `n`), bearing sensitivity (`DR-73`, nullable-`azimuth_deg` blocker in `store.py`/`formats.py` documented), and prior knowledge statement; S7 updated (`docs/analysis_plan_review.md`, new `docs/osf_registration_draft.md`, `DR-73` in `MASTER_PROJECT.md` §36.3 marked as Saee's decision, not team approval); S8 git-ignore & synthetic E2E verification run.
- **Files updated/added:** `docs/analysis_plan_v1.md`, `docs/analysis_plan_review.md`, `docs/osf_registration_draft.md`, `MASTER_PROJECT.md`, `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md`.
- **Fresh verification (2026-12-23, synthetic only, Anaconda Python 3.13.9):**
  - `ruff check` & `black --check` on Saee's 14 Python files → **All checks passed / 14 files unchanged**.
  - Targeted S2–S8 + Step 0 (`PYTHONPATH=src`) → **63 passed** (`67.23s`).
  - Broader non-quantum suite (`PYTHONPATH=src`, excluding quantum modules & `tests/data/test_hrdina_validation_and_step0.py` due to `ModuleNotFoundError: No module named 'tests.data.test_arborsonic'`) → **274 passed, 1 skipped (`CUDA`), 1 deselected (`real_data`), 2 pre-existing failures** (`test_committed_fixture_matches_generator`, `test_all_slots_present_and_masks_follow_view_availability`).
  - Pre-integration check on `3befc74` in detached temp worktree (`imported from temp worktree`, worktree removed afterward) → **both failures reproduced identically on `3befc74`**.
- **Next exact action:** Saee reviews diff, pushes `eval/analysis-plan-final`, opens PR 2, collects Tanish's `P-G01`/`P-C01`/`P-S01` usable-subset counts and Avani/Tanish agreement on nullable `azimuth_deg`, runs the 2-day all-four review, then submits OSF registration before any real-label model fit.

## Saee checkpoint (Stage A, `eval/grouped-cv`) — 2026-12-17

- **Done:** S2 (`make_repeated_grouped_folds`, `scripts/19_make_folds.py`), S3 (`treescreen.pipeline.cv_runner`, `scripts/20_run_cv.py`), S4 (`treescreen.evaluation.{metrics,bootstrap}`, `scripts/21_evaluate.py`), S5 (`tests/evaluation/test_leakage_and_shuffle.py` + `shuffle_labels`), S6 (`docs/analysis_plan_v1.md` draft), S7 (`docs/analysis_plan_review.md` draft), S1 (`docs/pr_review_checklist.md`), S8 (`tests/integration/test_s8_runner_interfaces.py`, `docs/i2_dry_run_guide.md`, `IMPLEMENTATION_PLAN.md` §1/§4.3/§10).
- **Files changed/added:** `src/treescreen/data/splits.py`, `src/treescreen/pipeline/{__init__,cv_runner}.py`, `src/treescreen/evaluation/{__init__,metrics,bootstrap}.py`, `scripts/{19_make_folds,20_run_cv,21_evaluate}.py`, `tests/data/test_folds_v2.py`, `tests/pipeline/test_cv_runner.py`, `tests/evaluation/{test_evaluation,test_leakage_and_shuffle}.py`, `tests/integration/test_s8_runner_interfaces.py`, `docs/{analysis_plan_v1,analysis_plan_review,pr_review_checklist,i2_dry_run_guide}.md`, `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md`.
- **Tests run (synthetic only, Anaconda Python 3.13.9, `PYTHONPATH=src`):**
  - `pytest tests/data/test_folds_v2.py tests/pipeline/test_cv_runner.py tests/evaluation/test_evaluation.py tests/evaluation/test_leakage_and_shuffle.py tests/integration/test_s8_runner_interfaces.py tests/interfaces/test_step0_formats.py tests/interfaces/test_step0_model_and_masks.py -v` → **63 passed**.
  - `ruff check` & `black --check` on all 14 new/modified Python files → **All checks passed / 14 files unchanged**.
- **Next exact action:** Saee reviews diff, commits, pushes `eval/grouped-cv`, and opens PR 1 to `main` (S8). When Tanish pushes `data/hrdina-ingest` (T1), run S1 checklist. Stage B starts only after PR 1 + T1 merge and T9 aggregates arrive.

## Real data (Hrdina AiDecayData): ingestion, Step 0 review, and private tables — 2026-12-14 to 2026-12-17 (branch `data/hrdina-ingest-reconciled`)

The first real dataset (Hrdina AiDecayData: 280 park trees, RGB photos + ArborSonic 3D tomography, no thermal images) was inspected and reconciled onto `main` (`5490f22`); raw data stays out of Git. `docs/decisions/CR-3-real-data-rescope.md` is accepted per `IMPLEMENTATION_PLAN.md` §6 (except §9 DR-31).

- **Ingestion & Step 0 exporter:** `treescreen.data.hrdina` (path-safety checks, scan-derived DBH extraction, `build_step0_tables`), `scripts/14_detect_backpack.py` (blocked locally on 2026-12-17: Drive RGB photos and `ultralytics` unavailable), `scripts/15_ingest_hrdina.py` (synthetic-tested), `scripts/19_build_step0_tables.py` (built and validated private `context.csv`, `groups.csv`, `labels.csv` under `Tree_Decay_data/work/`).
- **Labels & reconciliation:** `treescreen.data.protocols`, `treescreen.data.tomogram_pictures`, `treescreen.data.arborsonic` (fixed `<Plane_Center>` `<Y>`-before-`<X>` XML parsing), `treescreen.data.tof_labels`, `scripts/16_tof_labels.py`. Labels v3 SHA-256 `c192a5f2332659e5de7addfa487f6022ea6557375358c9a39234b9aecf090e2f`: 279/280 sheet trees labelled (123 protocol, 12 stored image, 144 picture), 1 uncertain, 87 decayed (274 labelled with `Pred` photos, 86 decayed). Reconciled 25/26 tree-max (1.6 pp) vs 24/25 height-matched (49 heights across 25 trees, 1.5 pp MAE). Details: `docs/datasets/hrdina_aidecay.md`, `docs/reviews/step0_tanish_review.md`, `docs/handoffs/data_stream_handoff.md`.
- **Stage 1 status update (2026-12-22 to 2026-12-23):** As of 2026-12-17, T3–T5 and T11 were blocked until Google Drive RGB photos (`01-Photo-iPhone12Pro`) and `ultralytics` were accessible. Tanish subsequently reported Stage 1 completion on 2026-12-22–2026-12-23 (`stage1_dataset_v3` VALID with 143 trees × 6 views, 116 agent reference outlines per `CR-5`, photo gaps settled by `CR-4`, and aggregates in `docs/datasets/stage1_counts.md`).

## Phase 4 (CR-2: Phase 3 Quantum & Gating Track) status update — 2026-12-14

Person 4's Quantum Anomaly Detection & Dynamic Gating work (`P4-T01`–`P4-T09` in the original 5-phase breakdown; `P3-T02`, `P3-T09`–`P3-T15`, `P3-T17` under CR-2) has been implemented for all non-circuit components on top of commit `9de0c96` (`main`), using a fresh Python 3.11.17 `.venv`:

- **DR-31 remains `BLOCKED BY DESIGN APPROVAL`:** `docs/design/qae_circuit_spec.md` is drafted and submitted for project-lead review; `src/treescreen/quantum/circuit.py` and `QuantumAutoencoder` (`src/treescreen/quantum/qae.py`) raise `NotImplementedError("BLOCKED BY DESIGN APPROVAL: DR-31")`. QAE/M4 is **not** implemented or trained.
- **Implemented & unit/integration-tested (synthetic only):** `src/treescreen/quantum/{encoding,unentangled_circuit,shots,noise}.py`, `src/treescreen/gating/{gate,gated_features}.py` (reusing `treescreen.anomaly.{quantum_math,quantum_control,gate}` without duplication), `configs/{quantum,gate}.yaml`, `scripts/05_run_quantum_anomaly.py`, `docs/{quantum_training_budget,gating_spec}.md`, `docs/handoffs/phase_4_handoff.md`, and `tests/{quantum,gating,integration/test_phase3_phase4.py}`.
- **Observed test & lint run (2026-12-14):** `pytest tests/quantum tests/gating tests/integration/test_phase3_phase4.py tests/anomaly/test_quantum_math.py tests/anomaly/test_quantum_control.py tests/anomaly/test_gate.py -v` → **40 passed, 1 skipped** (`CUDA unavailable`); `ruff check src tests scripts` → **All checks passed**; `black --check src tests scripts` → **94 files unchanged**. Evidence level: **INTEGRATION-TESTED (synthetic only)** for non-circuit quantum control + gating (`M0–M3`); QAE/`M4` remains **PLANNED / BLOCKED BY DESIGN APPROVAL**.

## Local Phase 3 work in progress — 2026-12-11

On Tanish's instruction work proceeded without waiting for team approval. This work was based on `main` at `f90abe9` (Phase 2 merged via PR #2). The older Phase 2 pre-merge statements below are historical and have not been reconciled. `origin/develop` was at `2ef8908` at clone time; it was not updated by this work.

Python 3.11.17 and the pinned dependencies were installed locally. The baseline passed **119 tests, 1 deselected**; a combined synthetic regression run passed **143 tests, 1 deselected**. Phase 3 is **PARTIAL / SYNTHETIC-TESTED**, not scientifically validated or fully complete. Available components include classical and B1/B2 single-fold runners, tomography quality filtering, spatial split checks, scores and audits, a dynamic gate and specified quantum utilities. See `docs/handoffs/phase_3_handoff.md`, `docs/anomaly_interface.md`, `docs/baselines.md` and `docs/quantum_gate_handoff.md` for interfaces and limitations. QAE/M4 is unavailable because the circuit topology is unspecified. Nested CV, model artifact persistence, real-data validation, calibration and the remaining Phase 4 work are outstanding. Synthetic checks are not scientific results.

> **Document role:** *What has actually been built, tested and remains pending.* This is **not** a copy of the methodology (see [`MASTER_PROJECT.md`](MASTER_PROJECT.md)) and not a usage guide (see [`README.md`](README.md)).
>
> **Precedence rule:** If this document and the repository disagree, **the repository (actual code and observed test results) wins.** Correct this file; do not "fix" the repository to match it.
>
> **Maintenance rule:** Update after every meaningful milestone. Only record evidence that was actually observed. Never list a planned file as implemented.

| Field | Value |
|---|---|
| Last updated | 2026-12-11 |
| Updated by | Person 2 (AI coding agent, on behalf of the Phase 2 owner) |
| Repository inspected? | **YES — fresh clone of `https://github.com/saeesawant0102/Tree_Decay.git` inspected 2026-12-11.** `main` = `beb63c6` (contains Phase 1 via PR #1 merge `e420a64`); `origin/develop` = `2ef8908` (Phase 0 only — does **not** contain Phase 1, see KI-15). |
| Git branch / commit | Local `phase-2/feature-extraction`, branched from `main` at `beb63c6`. Phase 2 work is **uncommitted** (awaiting user approval to commit, H7). |
| Documents version | MASTER_PROJECT.md **0.2.0** (four-phase plan, CR-2) |
| Phase plan | **Four phases** since CR-2 (2026-12-11): 1 Dataset · 2 Features · 3 Anomaly detection (classical + quantum), gating, B1/B2 · 4 Multi-view model + evaluation |

## Evidence ladder (copied from MASTER §0.1 for convenience)

`PLANNED` → `IMPLEMENTED` → `UNIT-TESTED` → `INTEGRATION-TESTED` → `SYNTHETIC-VERIFIED` → `REAL-IMAGE-VERIFIED` → `LABEL-VALIDATED` → `HELD-OUT EVALUATED`

Phase statuses: `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `IMPLEMENTED`, `TESTED`, `COMPLETED` (COMPLETED requires handoff checklist H1–H10, MASTER §27.4).

---

## 5.1 Project status overview

| Phase | Owner | Status | Evidence level reached | Handoff ready? | Blocked by |
|---|---|---|---|---|---|
| Phase 0 — lead prerequisites (repo, PDF in `docs/reference/`, prototype reconciliation) | Project lead | IN PROGRESS | — | n/a | R-03 prototype not supplied; R-04 real-data details outstanding |
| Phase 1 — Dataset engineering | Person 1 | TESTED | SYNTHETIC-VERIFIED (consumer side now exercised by Phase 2) | Merged into `main` (PR #1); `develop` not updated | Real data PENDING; `develop` sync (KI-15) |
| Phase 2 — Features | Person 2 | **TESTED** | **SYNTHETIC-VERIFIED** | Producer side ready; awaiting commit/push (H7), lead review (H8), Phase 3 inspection (H10) | Real images PENDING; DR-41 learned segmentation |
| Phase 3 — Anomaly detection (classical + quantum), dynamic gating, B1/B2 | Persons 3 + 4 | PARTIAL (DR-31 blocked) | INTEGRATION-TESTED (synthetic; classical M1–M3, unentangled control, gate) | Partial (`phase_3_handoff.md` + `phase_4_handoff.md`; uncommitted on `main` `9de0c96`) | **DR-31 blocks QAE/M4 (`P3-T10` / `P4-T03`)**; DR-47..DR-57 open |
| Phase 4 — Multi-view model + evaluation | Person 5 | NOT STARTED | PLANNED | No | Phase 3; **DR-39 (B0 data source)** |

**Statement of fact (2026-12-11):** In a fresh Linux clone with a new Python 3.11.18 `.venv` built from the pinned requirements, the Phase 1 suite initially gave **35 passed / 1 failed**. The failure was a fixture checksum mismatch caused by CRLF line endings (KI-14). It was fixed (CSV content unchanged), and the full suite now gives **119 passed, 1 skipped** (`real_data`), coverage 93 %, with `ruff` and `black` clean. Phase 2 feature extraction runs end to end on synthetic data only. **No real images, thermal files or tomography data exist yet.**

---

## 5.2 Phase-wise implementation tracker

### Phase 1 — Dataset Engineering and Data Pipeline

| Field | Value |
|---|---|
| Assigned member | Person 1 |
| Current status | TESTED (`SYNTHETIC-VERIFIED`) — merged to `main` via PR #1 |
| Work completed | P1-T01…P1-T10 (see 2026-12-07 entries). 2026-12-11 integration fix: LF line endings for generated CSVs, fixture checksums recomputed, `.gitattributes` added (KI-14) |
| Files created / modified | as listed in §5.3; 2026-12-11: `src/treescreen/data/{synthetic,schema}.py` (LF only), `tests/fixtures/synthetic_dataset/metadata/checksums.sha256` (3 lines), `.gitattributes` (new) |
| Tests written / passed / failed | 37 total: 36 passed / 0 failed / 1 skipped (`real_data`) — observed 2026-12-11 on Linux |
| Pending tasks | Real dataset acquisition and validation (DR-32, 34, 35); sync `develop` with `main` (KI-15) |
| Known bugs | None open (KI-14 fixed) |
| Handoff readiness | Phase 2 owner inspected the merged repository and ran its tests (H10 ☑, contradiction KI-14 recorded and fixed) |
| Pending-confirmation items | DR-32, DR-34, DR-35, DR-36, DR-37, DR-38, DR-68, DR-70 |

### Phase 2 — Computer Vision and Feature Extraction

| Field | Value |
|---|---|
| Assigned member | Person 2 |
| Current status | **TESTED (`SYNTHETIC-VERIFIED` only — NOT `COMPLETED`)** |
| Work completed | P2-T01…P2-T11 implemented on synthetic data: segmentation interface + `color_threshold` (synthetic placeholder) and `manual` backends; a_v, κ_v, trunk geometry/bbox; ground-plane annulus + s_v (DR-42 proposal); Eq. A lean fit with conditioning check; τ_v with calibration flag; q_vj and mask rules; assembler, Parquet store/loader/validators; QC overlays; pilot repeatability; synthetic pinhole scene generator; CLIs `03`, `11`; docs |
| Files created / modified | §5.3 "Phase 2 files" |
| Tests written / passed / failed | 83 (78 unit in `tests/features/`, 5 integration in `tests/integration/test_phase2_pipeline.py`): **83 passed / 0 failed** (synthetic) |
| Pending tasks | Learned segmentation backend (DR-41); real-image verification; manual pilot annotations (DR-45); τ tolerance (DR-65) and pilot (DR-71); commit/push (H7), lead review/merge (H8) |
| Known bugs | None observed. Limitations: KI-16 (colour backend synthetic-only), KI-17 (s_v pixel-resolution error) |
| Dependencies | Merged Phase 1 (used: `TreeDataset`, schema, validator, splits) |
| Handoff readiness | Producer-side `SYNTHETIC-VERIFIED`; handoff note `docs/handoffs/phase_2_handoff.md` written |
| Pending-confirmation items | DR-32, DR-33, DR-41, DR-42, DR-43, DR-44, DR-45, DR-46, DR-65, DR-71 |

### Phase 3 — Anomaly Detection (Classical + Quantum), Dynamic Gating and Tabular Baselines

*(CR-2: merges former Phase 3 "classical anomaly + B1/B2" and former Phase 4 "quantum + gating".)*

| Field | Value |
|---|---|
| Assigned members | Person 3 (classical track), Person 4 (quantum and gating track); branch `phase-3/anomaly-gating` |
| Current status | NOT STARTED (circuit task P3-T10 additionally **BLOCKED BY DESIGN APPROVAL** until DR-31 is approved) |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | P3-T01 … P3-T17 (MASTER §27.2) |
| Known bugs | None |
| Dependencies | Merged Phase 2 feature tables and loader (Contract C2) |
| Handoff readiness | Not ready |
| Pending-confirmation items | **DR-31**, DR-47, DR-48, DR-49, DR-50, DR-51, DR-52, DR-53, DR-54, DR-55, DR-56, DR-57 |

### Phase 4 — Multi-View Model, Training, Integration and Evaluation

*(CR-2: former Phase 5, renumbered.)*

| Field | Value |
|---|---|
| Assigned member | Person 5; branch `phase-4/multiview-evaluation` |
| Current status | NOT STARTED |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | **P4-T01 real dataset download and ingestion (first)**, then P4-T02 … P4-T12 |
| Known bugs | None |
| Dependencies | Merged Phases 1–3; real dataset source and access (DR-72); B0 source (DR-39); B3 backbone (DR-40) |
| Handoff readiness | Not ready |
| Pending-confirmation items | DR-39, DR-40, DR-58, DR-59, DR-60, DR-61, DR-62, DR-63, DR-64, DR-66, DR-67, DR-72 |

---

## 5.3 File-level implementation inventory

**Rule:** a row says `EXISTS` only if the file was inspected in the repository. Everything else is `PLANNED — file does not exist`.

### Documents

| Path | Purpose | Owner | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|---|
| `MASTER_PROJECT.md` | Source of truth for the project | Lead | EXISTS (v0.2.0: four-phase plan, Phase 2 DR proposals recorded) | n/a | PDF | 2026-12-11 |
| `IMPLEMENTATION_STATUS.md` | This tracker | all | EXISTS | n/a | — | 2026-12-11 |
| `README.md` | Setup/run/contribute | all | EXISTS (Phase 2 commands, four-phase guide) | n/a | — | 2026-12-11 |
| `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` | Authoritative methodology (filename differs from MASTER, KI-12) | Lead | EXISTS | n/a | — | 2026-12-07 |
| `docs/decisions/CR-2-four-phase-restructure.md` | Change request: five → four phases | Lead | EXISTS (approved by requester; lead countersignature pending) | n/a | — | 2026-12-11 |

### Phase 1 files (Person 1)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements-gpu.txt`, `.pre-commit-config.yaml` | packaging, markers, pinned deps | EXISTS (pinned; reinstalled cleanly on Linux 2026-12-11) | n/a | — | 2026-12-07 |
| `.gitignore`, `.env.example`, `.gitattributes` | ignore rules; env template; byte-exact fixtures (KI-14) | EXISTS (`.gitattributes` new 2026-12-11) | n/a | — | 2026-12-11 |
| `configs/paths.yaml`, `configs/dataset.yaml` | paths; views/azimuth/thresholds/schema version | EXISTS | synthetic tests pass | — | 2026-12-07 |
| `src/treescreen/common/{config,seeds,device,logging,manifest,constants}.py` | config, seeds, device fallback, run manifest, constants | EXISTS | 8 passed (synthetic) | — | 2026-12-07 |
| `src/treescreen/data/schema.py` | schema `0.1.0-provisional` + `create_empty_data_root` | EXISTS (LF CSV writing 2026-12-11) | 2 passed | — | 2026-12-11 |
| `src/treescreen/data/validate.py` | dataset validation | EXISTS | 14 passed | schema | 2026-12-07 |
| `src/treescreen/data/loaders.py` | `TreeDataset`, `ThermalFrame` | EXISTS | 3 passed + Phase 2 integration | schema | 2026-12-07 |
| `src/treescreen/data/preprocess.py` | EXIF orientation/colour/thermal raw read | EXISTS | 3 passed | loaders | 2026-12-07 |
| `src/treescreen/data/splits.py` | block5, LOWO, inner folds | EXISTS | 4 passed + Phase 2 integration | validate | 2026-12-07 |
| `src/treescreen/data/synthetic.py` | Phase 1 synthetic generator | EXISTS (LF CSV writing 2026-12-11) | 2 passed | schema | 2026-12-11 |
| `tests/conftest.py`, `tests/data/*.py`, `tests/integration/test_phase1_pipeline.py` | markers, unit & integration tests | EXISTS (`conftest.py` gained Phase 2 fixtures) | 36 passed, 1 skipped | above | 2026-12-11 |
| `tests/fixtures/synthetic_dataset/` | committed tiny synthetic fixture | EXISTS (3 checksum lines corrected 2026-12-11) | CLI validate VALID | synthetic.py | 2026-12-11 |
| `scripts/00_check_env.py`, `01_validate_dataset.py`, `02_make_splits.py` | CLIs | EXISTS | CLI + integration pass | above | 2026-12-07 |
| `docs/dataset_schema.md`, `docs/drive_setup.md`, `docs/decisions/CR-1-tomography-raw-path.md`, `docs/handoffs/phase_1_handoff.md` | documentation | EXISTS | n/a | — | 2026-12-07 |

### Phase 2 files (Person 2)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `configs/features.yaml` | feature config (all values tunable proposals) | EXISTS | `test_feature_config.py` 7 passed | P1 | 2026-12-11 |
| `src/treescreen/features/config.py` | typed config loader/validator | EXISTS | 7 passed | common.config | 2026-12-11 |
| `src/treescreen/features/segmentation/{__init__,base,color,manual}.py` | mask interface; `color_threshold` (synthetic placeholder) and `manual` backends; SAM/Mask2Former PLANNED | EXISTS | `test_segmentation.py` 7 passed | loaders, DR-41 | 2026-12-11 |
| `src/treescreen/features/descriptors.py` | a, κ, trunk geometry, bbox | EXISTS | part of `test_descriptors_and_ground_plane.py` (12 passed) | segmentation | 2026-12-11 |
| `src/treescreen/features/ground_plane.py` | annulus + ground-plane s (DR-42 proposal) | EXISTS | part of the 12 above | descriptors | 2026-12-11 |
| `src/treescreen/features/lean.py` | Eq. A common lean fit | EXISTS | `test_lean.py` 10 passed (incl. simulated pinhole) | descriptors | 2026-12-11 |
| `src/treescreen/features/thermal.py` | τ with calibration flag | EXISTS | `test_thermal.py` 7 passed | DR-32, DR-33 | 2026-12-11 |
| `src/treescreen/features/quality.py` | q_vj | EXISTS | `test_quality.py` 5 passed | above | 2026-12-11 |
| `src/treescreen/features/assemble.py` | dataset → feature tables | EXISTS | `test_assemble.py` 9 passed | all above | 2026-12-11 |
| `src/treescreen/features/store.py` | C2 writer/loader/validators, `view_matrix` | EXISTS | `test_store.py` 16 passed | — | 2026-12-11 |
| `src/treescreen/features/viz.py` | QC overlays, mask PNGs, histograms | EXISTS | in `test_repeatability_and_viz.py` | — | 2026-12-11 |
| `src/treescreen/features/repeatability.py` | τ test-retest, IoU/Dice, DR-14 helper | EXISTS | `test_repeatability_and_viz.py` 5 passed | — | 2026-12-11 |
| `src/treescreen/features/synthetic_scenes.py` | pinhole-rendered scenes with ground truth (tests only) | EXISTS | used by most Phase 2 tests | data.schema | 2026-12-11 |
| `scripts/03_extract_features.py`, `scripts/11_pilot_repeatability.py` | CLIs | EXISTS | 4 + 1 integration tests passed | above | 2026-12-11 |
| `docs/feature_spec.md`, `docs/segmentation_model_card.md`, `docs/thermal_calibration.md` | documentation | EXISTS | n/a | — | 2026-12-11 |
| `tests/features/*.py`, `tests/integration/test_phase2_pipeline.py`, `docs/handoffs/phase_2_handoff.md` | tests, handoff | EXISTS | 83 passed | — | 2026-12-11 |

### Phase 3 files (Persons 3 and 4)

| Path | Purpose | Track | Implementation | Tests | Depends on |
|---|---|---|---|---|---|
| `docs/anomaly_interface.md` | agreed score convention | both | PLANNED (first task, P3-T01) | n/a | — |
| `docs/design/qae_circuit_spec.md` | circuit specification for approval | quantum | PLANNED — **required before circuit code (DR-31)** | n/a | — |
| `configs/anomaly.yaml`, `configs/quantum.yaml`, `configs/gate.yaml` | detector, PennyLane/shots/seeds, gate settings | both | PLANNED | — | P2 |
| `src/treescreen/anomaly/{base,sound_views,percentile,audit}.py` | protocol, leakage guard, percentile scaler, audit | classical | PLANNED | — | features store |
| `src/treescreen/anomaly/{mahalanobis,classical_ae,unentangled}.py` | three classical detectors | classical | PLANNED | — | base |
| `src/treescreen/baselines/{b1_logistic,b2_trees}.py` | B1, B2 | classical | PLANNED | — | features |
| `src/treescreen/quantum/encoding.py` | fixed encoding, rotations | quantum | PLANNED | — | — |
| `src/treescreen/quantum/circuit.py` | approved circuit | quantum | **BLOCKED BY DESIGN APPROVAL** | — | DR-31 |
| `src/treescreen/quantum/qae.py` | QAE training/distance/percentile | quantum | BLOCKED BY DESIGN APPROVAL (needs circuit) | — | circuit |
| `src/treescreen/quantum/unentangled_circuit.py` | one-RY-per-qubit control | quantum | PLANNED | — | encoding, closed form |
| `src/treescreen/quantum/{shots,noise}.py` | finite shots; optional noise hook | quantum | PLANNED | — | — |
| `src/treescreen/gating/{gate,gated_features}.py` | `DynamicGate`, M0–M4 wiring | gating | PLANNED | — | percentile scaler |
| `scripts/04_run_classical_anomaly.py`, `05_run_quantum_anomaly.py`, `06_run_baselines.py` | CLIs (`05` blocked until circuit approved) | both | PLANNED | — | above |
| `docs/gating_spec.md`, `tests/anomaly/`, `tests/quantum/`, `tests/gating/`, `docs/handoffs/phase_3_handoff.md` | docs, tests, handoff | both | PLANNED | — | — |

### Phase 4 files (Person 5)

| Path | Purpose | Implementation | Tests | Depends on |
|---|---|---|---|---|
| `configs/model.yaml`, `configs/evaluation.yaml` | hyperparameters, protocol | PLANNED | — | — |
| `src/treescreen/models/{tensors,multiview,losses,train,tune,calibrate}.py` | model and training | PLANNED | — | Phases 2–3 |
| `src/treescreen/baselines/b0_visual.py` | B0 interface | PLANNED — **BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE (DR-39)** | — | DR-39 |
| `src/treescreen/baselines/b3_image.py` | B3 pretrained image baseline | PLANNED | — | trunk bbox (implemented), DR-40 |
| `src/treescreen/evaluation/{metrics,bootstrap,compare,robustness,ranking,failure_analysis}.py` | evaluation | PLANNED | — | models |
| `src/treescreen/pipeline/{cv_runner,run_all}.py` | nested-CV orchestration | PLANNED | — | all |
| `scripts/13_download_dataset.py` | real dataset download to `$TREESCREEN_DATA_ROOT` + checksum verification (P4-T01) | PLANNED | — | DR-72 |
| `scripts/07…10_*.py`, `12_run_pipeline_synthetic.py` | CLIs | PLANNED | — | above |
| `docs/{model_spec,evaluation_protocol}.md`, `tests/models/`, `tests/evaluation/`, `docs/handoffs/phase_4_handoff.md` | docs, tests, handoff | PLANNED | — | — |

---

## 5.4 Integration status

| Interface | Contract | Status | Evidence |
|---|---|---|---|
| Phase 1 loader → Phase 2 feature extraction | C1 | **INTEGRATION-TESTED (synthetic)** — both sides | `tests/integration/test_phase2_pipeline.py::test_c1_to_c2_contract_with_splits`, `test_cli_extract_features_on_phase1_fixture`; `tests/features/test_assemble.py::test_phase1_fixture_runs_without_errors` |
| Phase 2 feature tables → Phase 3 (detectors, gate) | C2 | INTEGRATION-TESTED (synthetic) | `tests/features/test_store.py`, `tests/anomaly/test_c1_c2_integration.py`, `tests/integration/test_phase3_phase4.py` |
| Phase 3 classical scores → Phase 3 quantum/gating track and Phase 4 | C3 | INTEGRATION-TESTED (synthetic; M1–M3 & unentangled circuit; M4 blocked by DR-31) | `tests/integration/test_phase3_phase4.py` |
| Phase 3 gated features → Phase 4 multi-view model | C4 | PARTIAL — producer side tested (`DynamicGate`, `M0–M4` mapping, `gate_view_arrays`); Phase 5 consumer NOT TESTED | `tests/gating/*.py`, `tests/integration/test_phase3_phase4.py` |
| Phase 2 trunk bbox → Phase 4 B3 | C2/C5 | producer side tested (bbox columns validated); consumer NOT TESTED | `test_store.py` (bbox rules) |
| Phase 4 pipeline → evaluation and final ranking | C5 | NOT TESTED | none |

## 5.5 Testing status

All counts observed on 2026-12-11 (Linux, Python 3.11.18, pinned requirements).

| Category | Written | Run | Passed | Failed | Data type | Notes |
|---|---|---|---|---|---|---|
| Unit tests — Phase 1 | 33 | 33 | 33 | 0 | synthetic | `tests/data/*.py` excluding `real_data` |
| Unit tests — Phase 2 | 78 | 78 | 78 | 0 | synthetic | `tests/features/*.py` |
| Integration tests | 8 (3 Phase 1 + 5 Phase 2) | 8 | 8 | 0 | synthetic | fixture → loader → validate → splits; C1 → C2; CLIs `01`, `02`, `03`, `11` |
| Pipeline tests | 0 | 0 | 0 | 0 | — | Phase 4 |
| Dataset / feature validation | in unit + CLI | — | — | — | synthetic | `01_validate_dataset.py` VALID on fixture & scenes; `03_extract_features.py` validators exit non-zero on failure |
| Reproducibility checks | in tests | — | — | — | synthetic | identical splits for the same seed; identical feature tables across two runs (`test_extraction_is_deterministic`, CLI run twice) |
| Accuracy vs synthetic ground truth | in tests | — | — | — | synthetic | a exact; κ ≤ 0.12°; t ≤ 0.005; τ ≤ 5 %; s mean error < 0.03 (`docs/feature_spec.md` §8) — **software check, not a scientific result** |
| End-to-end execution | 0 | 0 | — | — | — | Phase 4 |
| Tests on real images / tomography | 1 (`tests/data/test_real_data_skip.py`) | 1 (skipped) | 0 | 0 | real | skipped: `TREESCREEN_DATA_ROOT` unset (skipped ≠ passed) |
| Lint / format | — | — | — | — | — | `ruff check src tests scripts` all passed; `black --check` 55 files unchanged |
| Coverage | — | — | — | — | — | `pytest --cov=treescreen`: 93 % total (scripts run in subprocesses are not counted) |

### Reported prototype results (NOT verified by this project)

| Item | Reported value (PDF, 5 Dec 2026) | Status |
|---|---|---|
| Prototype of Algorithms 1–4 | exists | **REPORTED, UNVERIFIED — SOURCE CODE NOT AVAILABLE FOR INSPECTION** |
| Unit tests | 11, all pass | **REPORTED, not independently verified** |
| Five-fold pipeline end to end | runs, on made-up data only | REPORTED, UNVERIFIED |
| Not built per PDF | segmentation, B3, B0, hardware noise models, failure follow-up | Phase 2 now provides a synthetic-only segmentation path; B3/B0 (Phase 4) NOT STARTED |
| Design changes found in testing | four cue-order rotations; all-cue unentangled control; budget ceiling noted (22.6 % weighted prevalence → recall ≤ ≈ 0.44 at 10 % budget) | adopted in the methodology; not verified here |
| Gate audit AUC (3 SD, made-up data) | see MASTER Appendix C | REPORTED, synthetic, to be repeated on pilot data |
| End-to-end result | all models recall 0.41–0.42; QAE − classical AE = −0.003 (−0.011 to +0.003) | **Synthetic; not a finding about any method** |
| Parameter budgets | quantum 32 vs classical AE 22; repair chosen using made-up data | known issue KI-03 |

Reconciliation task: **DR-69** — the project lead supplies the prototype; owners inspect and re-run before any upgrade of status.

---

## 5.6 Known issues and decisions

### 5.6.1 Open critical decisions (full register: MASTER §36)

| ID | Item | Status | Owner | Needed by |
|---|---|---|---|---|
| DR-31 | Exact QAE circuit (axes, CNOT connectivity, gate order, measurement) | **BLOCKED BY DESIGN APPROVAL** | Person 4 → Lead approval | before P3-T10 circuit code |
| DR-32 | Thermal camera model, radiometric vs JPEG, calibration | PENDING REAL-DATA CONFIRMATION (code never claims calibration without `temperature_c`) | Lead / P1 / P2 | before real τ analysis |
| DR-33 | T_ref definition, AM/PM registration | OPEN — proposal implemented (background median; co-aligned resize; optional phase correlation) | P2 + Lead | before field capture |
| DR-34 | Tomography device, format, label schema | PENDING REAL-DATA CONFIRMATION | Lead / P1 | before real-data P1 sign-off |
| DR-35 | Street-block and ward definitions | PENDING REAL-DATA CONFIRMATION | Lead / P1 | before real-data splits |
| DR-36 | Dataset schema v1.0 finalisation | PROVISIONAL (`0.1.0-provisional`) | P1 | at real-data confirmation |
| DR-37 | Repeated sessions handling (`is_primary_session`) | PROVISIONAL; Phase 2 uses primary sessions for model tables and all sessions for repeatability | P1 | P1 |
| DR-38 | Artefact formats (CSV/Parquet/JSON) | PROVISIONAL; Phase 2 writes Parquet + JSON manifest | P1/P2 | Phase 2 handoff |
| DR-41 | Segmentation model(s)/weights | OPEN — only synthetic-placeholder and manual backends exist | P2 / Lead | before real-image extraction |
| DR-42 | Ground-plane correction for s_v | OPEN — proposal implemented (front-half ground annulus, Z³ weights, DBH/distance scale) | P2 / Lead | before real-data analysis |
| DR-43 | λ_v formula, q definition, lean thresholds | OPEN — proposal implemented (`docs/feature_spec.md` §5, §7) | P2 / Phase 3 consumers | Phase 3 start |
| DR-44 | Mask / cue-validity / NaN conventions | OPEN — proposal implemented and validated in code | P2 / Phase 3 consumers | Phase 3 start |
| DR-45 | Manual reference annotations | OPEN — layout implemented; count and lean references undefined | P2 + Lead | before pilot analysis |
| DR-46 | Trunk bbox export for B3 | OPEN — implemented as half-open pixel boxes | P2 / P5 | Phase 4 start |
| DR-70 | Split construction details | PROVISIONAL (Person 1 approved; lead pending) | P1 | P1 |
| DR-39 | B0 rating source | **PLANNED — BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE** | Lead / P5 | before Phase 4 B0 |
| DR-47 | Definition of "sound" for detector fitting | OPEN | P3 / Lead | before Phase 3 coding |
| DR-52 | Four-cue detectors/gates when τ is excluded | OPEN | P3/P4 / Lead | before Phase 3 handoff |
| DR-63 | Pre-specified bootstrap/Holm family, H1 direction, seed aggregation | OPEN | Lead | before any outer-fold results viewed |
| DR-64 | Inspection budget *b* | OPEN (default 10 %) | Lead | after pilot prevalence |
| DR-65 / DR-71 | τ noise tolerance; pilot execution | OPEN (`11_pilot_repeatability.py` reports "undecided" until a tolerance is given) | Lead / P2 | before pilot analysis |
| DR-72 | Real dataset source, access and download method | OPEN — download is Phase 4's first task (P4-T01) | Lead / P5 | Phase 4 start |
| DR-69 | Prototype reconciliation | OPEN | Lead | Phase 0 |
| DR-68 | Repo name/URL | OPEN (`https://github.com/saeesawant0102/Tree_Decay.git` in use) | Lead | Phase 0 |

Any change to the primary target (DR-01) or any other locked item requires the change-control procedure (MASTER §32.6). **No such change has been made.**

### 5.6.2 Known issues

| ID | Type | Description | Owner | Status |
|---|---|---|---|---|
| KI-01 | Data | No real data confirmed (images, thermal, tomography, ratings) | Lead | Open |
| KI-02 | Method | τ has no literature support as decay cue; pilot must establish it | P2/Lead | Open |
| KI-03 | Method | QAE has 32 trainable values vs 22 for classical AE; quantum repair chosen on made-up data; report both and repeat audit on pilot data | P3/P4 | Open |
| KI-04 | Method | Lean fit assumes straight trunk/level camera/no distortion; real-world error untested (synthetic pinhole error ≤ 0.12° in κ) | P2 | Open |
| KI-05 | Method | Failures too rare for a failure-primary study; failure analysis exploratory only | P5 | Accepted |
| KI-06 | Method | Anomalous ≠ decayed; species/site false alarms must be reported | P5 | Open |
| KI-07 | Method | Possible null result for the quantum gate | P4/P5 | Accepted |
| KI-08 | Literature | References only partly verified (per PDF); systematic IEEE Xplore search required before novelty claims | Lead | Open |
| KI-09 | Repo | Team repository not inspected when documents were generated | Lead | Closed (repository inspected 2026-12-07 and 2026-12-11) |
| KI-10 | Methodology | "Sound" undefined for sensitivity thresholds (DR-47); H1 direction ambiguity (DR-63) | Lead | Open |
| KI-11 | Data | Real dataset acquisition PENDING; empty skeleton directories are scaffolding, not data | Lead / P1 | Open |
| KI-12 | Docs | Reference PDF filename differs from MASTER §25 | Lead / P1 | Open |
| KI-13 | Interface | Provisional C1 refinement F4 (`inner_splits(..., trees=...)`) | P1 | Open (lead approval pending) |
| KI-14 | Repo / tests | Fixture checksums were computed from Windows CRLF CSVs while Git stores LF ⇒ `01_validate_dataset.py` reported 3 checksum mismatches and one Phase 1 integration test failed on Linux/macOS clones | P2 (integration fix) | **Fixed 2026-12-11**: LF-only CSV writing, 3 checksum lines recomputed (content identical), `.gitattributes` |
| KI-15 | Workflow | `origin/develop` is still at Phase 0 (`2ef8908`); Phase 1 was merged into `main`. The MASTER §32.2 flow expects phases to branch from `develop` | Lead | Open — sync `develop` with `main` before merging Phase 2 |
| KI-16 | Method | `color_threshold` segmentation is tuned to the synthetic palette and will not work on real photographs; a learned backend is needed (DR-41) | P2 / Lead | Open |
| KI-17 | Method | s_v accuracy is limited by annulus pixel count (≈ 11 rows in 240×400 test scenes: mean error ≈ 0.017); at 2× resolution the error is unbiased (mean −0.001). Root flare, camera pitch and uneven ground are untested error sources | P2 | Open |

### 5.6.3 Deviations from the master methodology

None. Phase 2 implementation choices (front-half annulus, Z³ weighting, centre-line κ, q formulas, T_ref proposal) fill gaps the methodology leaves open. They are recorded as **proposals** under DR-33 and DR-41…DR-46 in MASTER §36.3 and await lead approval; they do not alter locked items.

### 5.6.4 Approved changes

| ID | Change | Approval | Date |
|---|---|---|---|
| CR-2 | Plan restructured from five phases to four (old 3 + 4 → Phase 3; old 5 → Phase 4); DR-29 amended. Methodology, contracts and deliverables unchanged | Requested and approved by the team member directing Phase 2; project-lead countersignature pending | 2026-12-11 |

(Approved *project decisions* of 2026-12-06 are APD entries DR-19…DR-30 in MASTER §36.2.)

---

## 5.7 Latest project state

| Item | Value |
|---|---|
| Current overall phase | **Phase 2 — TESTED (`SYNTHETIC-VERIFIED`)**; uncommitted on local branch `phase-2/feature-extraction` |
| Latest completed milestone | P2-T01…P2-T11 implemented and synthetically verified (119 passed / 1 skipped, 93 % coverage, ruff + black clean); Phase 1 checksum bug fixed; plan restructured to four phases (CR-2) |
| What the next person must do | **User / Person 2:** approve commit and push of `phase-2/feature-extraction` (H7). **Project lead:** sync `develop` with `main` (KI-15), review the Phase 2 PR and DR proposals (DR-33, 41–46) and countersign CR-2 (H8). **Persons 3 + 4:** after merge, inspect the merged repository (H10) and start Phase 3 with P3-T01 (`docs/anomaly_interface.md`) and P3-T02 (`qae_circuit_spec.md`). |
| Exact starting point for Phase 3 | `docs/handoffs/phase_2_handoff.md` → "Exact starting point for Phase 3" |
| Required files to inspect | `MASTER_PROJECT.md` (§27.2 Phase 3, §30.2–§30.4), `docs/feature_spec.md`, `src/treescreen/features/store.py`, `docs/handoffs/phase_2_handoff.md` |
| Required tests to run | `python -m pytest -m "not real_data and not slow"` (expect **119 passed, 1 deselected**); `python -m pytest -m real_data` (expect 1 skipped) |
| Blocking dependencies | H7/H8 for Phase 2; real dataset acquisition (DR-32, 34, 35); learned segmentation (DR-41) before any real-image claims |

---

## Handoff sign-off table (H1–H10 in MASTER §27.4; four phases since CR-2)

| Phase | H1 impl | H2 unit | H3 integ | H4 docs | H5 status | H6 outputs | H7 push | H8 review+merge | H9 handoff note | H10 next member inspected merged repo | Phase status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ☑ | ☑ (synthetic) | ☑ (consumer side via Phase 2 tests) | ☑ | ☑ | ☑ (synthetic fixture) | ☑ | ◐ merged into `main` (PR #1), not `develop` | ☑ | ☑ (Person 2, 2026-12-11; KI-14 found & fixed) | TESTED |
| 2 | ☑ (learned segmentation deferred, DR-41) | ☑ (synthetic) | ◐ (C1 side ☑; Phase 3 consumer pending) | ☑ | ☑ | ☑ (synthetic feature tables, validators pass) | ☐ awaiting approval | ☐ | ☑ | ☐ | TESTED |
| 3 | ◐ (QAE `P3-T10` / `P4-T03` blocked by DR-31) | ☑ (synthetic; 40 passed, 1 skipped on quantum+gating) | ◐ (C2/C3 ☑; C4 producer ☑, Phase 5 consumer pending) | ☑ | ☑ | ◐ (`05` control outputs tested) | ☐ awaiting approval | ☐ | ☑ (`phase_3` + `phase_4`) | ☐ | PARTIAL |
| 4 | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | NOT STARTED |

## Scientific-validation ladder (separate from code status)

| Claim | Evidence required | Status |
|---|---|---|
| Pipeline executes | SYNTHETIC-VERIFIED | Phases 1–2 SYNTHETIC-VERIFIED; full 4-phase pipeline not reached (Phases 3–4 NOT STARTED) |
| Features extracted from real images | REAL-IMAGE-VERIFIED | not reached (no real images; learned segmentation pending) |
| τ is repeatable | pilot repeatability on ≥ 2 days | not reached (tooling exists: `11_pilot_repeatability.py`) |
| Segmentation overlap acceptable | vs manual masks | not reached (tooling exists) |
| Cues relate to tomography | LABEL-VALIDATED | not reached |
| Models generalise to unseen street blocks/wards | HELD-OUT EVALUATED on real data | not reached |
| Quantum gate vs classical AE gate (M4 vs M2) | real-data held-out CI | not reached; null result plausible |

## Change log (dated; newest first)

| Date | Author | Change | Docs touched |
|---|---|---|---|
| 2026-12-17 | Tanish (agent) | **Reconciled `data/hrdina-ingest` onto `main` (`5490f22`), Step 0 review, and private `context`/`groups`/`labels` (T1, T6–T8):** sanitized real tree IDs from `docs/datasets/hrdina_aidecay.md` and `tof_labels.py`; fixed `<Plane_Center>` `<Y>`-before-`<X>` parsing in `arborsonic.py`; reconciled 25/26 tree-max vs 24/25 height-matched counts; added `before_marking_photos` path safety, `extract_scan_dbh`, `build_step0_tables`, `scripts/19_build_step0_tables.py`, and synthetic tests in `tests/data/test_hrdina_validation_and_step0.py`; built/validated private Step 0 CSVs in `Tree_Decay_data/work/` (`280` all-sheet and `275` `Pred`-photo trees, `33` groups); T3–T5 & T11 blocked on Drive RGB photos. | `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md`, `docs/datasets/hrdina_aidecay.md`, `docs/reviews/step0_tanish_review.md`, `docs/handoffs/data_stream_handoff.md` |
| 2026-12-17 | Avani (agent) | **Step 0 (IMPLEMENTATION_PLAN.md §3) implemented:** shared interfaces package `src/treescreen/interfaces/` (formats + validators for `context.csv`, `groups.csv`, `labels.csv`, `folds.csv`, `masks.csv`, feature tables with a `cue_set` field (`park_rgb_v1` = a, β, λ, ω), embeddings, `predictions.csv`; CR-3 §6.3 banned-input check; model interface `TrainData`/`TestData`/`TreeModel` with `build_fold`, `check_scores`, `run_local_cv`, `RandomScoreModel`; LabelMe outline → mask converter), `scripts/17_outlines_to_masks.py`, `scripts/18_make_fake_files.py`, fake files `tests/fixtures/step0/` (24 FAKE trees, synthetic only), 41 tests in `tests/interfaces/`. Observed: full suite 216 passed, 1 skipped (`gpu`), 1 deselected (`real_data`); `ruff` + `black` clean. Design choices (formats, LabelMe, banned list) are in review in the Step 0 pull request; to be logged in MASTER §36 by Saee after review. | `docs/interfaces.md`, `docs/annotation_guide.md`, `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md` |
| 2026-12-16 | Tanish | **Real data ingestion and labels (CR-3 proposed):** `src/treescreen/data/{hrdina,arborsonic,tof_labels,protocols,tomogram_pictures}.py`, `scripts/14_detect_backpack.py`, `scripts/15_ingest_hrdina.py`, `scripts/16_tof_labels.py`, 33 synthetic tests in `tests/data/`, `docs/datasets/hrdina_aidecay.md`, `docs/decisions/CR-3-real-data-rescope.md`. No raw data committed. | `IMPLEMENTATION_STATUS.md`, `docs/datasets/*`, `docs/decisions/CR-3-*`, `src/treescreen/data/*`, `scripts/14-16`, `tests/data/*` |
| 2026-12-14 | Person 4 (agent) | **Phase 4 / CR-2 Phase 3 quantum & gating track implemented (non-circuit tasks):** created `docs/design/qae_circuit_spec.md` (DR-31 **BLOCKED BY DESIGN APPROVAL**), `docs/{quantum_training_budget,gating_spec}.md`, `docs/handoffs/phase_4_handoff.md`, `configs/{quantum,gate}.yaml`, `src/treescreen/quantum/{encoding,circuit,qae,unentangled_circuit,shots,noise}.py` (`circuit.py`/`qae.py` stubbed for DR-31), `src/treescreen/gating/{gate,gated_features}.py`, `scripts/05_run_quantum_anomaly.py`, and tests in `tests/{quantum,gating,integration/test_phase3_phase4.py}`. Observed 40 passed / 1 skipped (`gpu`) on quantum+gating+integration tests; `ruff` and `black` clean (94 files). | `IMPLEMENTATION_STATUS.md`, `docs/*`, `configs/*`, `src/treescreen/{quantum,gating}/*`, `scripts/05_*`, `tests/*` |
| 2026-12-11 | Person 2 (agent) | CR-2 amendment: added **P4-T01 Real dataset download and ingestion** as the first Phase 4 task (former P4-T01…T11 → P4-T02…T12); new DR-72; planned `scripts/13_download_dataset.py` | `MASTER_PROJECT.md`, `IMPLEMENTATION_STATUS.md`, `README.md`, `CR-2` |
| 2026-12-11 | Person 2 (agent) | **CR-2:** restructured the plan from five phases to four (old Phase 3 + 4 → Phase 3 "Anomaly detection (classical + quantum), gating, B1/B2", two tracks, branch `phase-3/anomaly-gating`; old Phase 5 → Phase 4, branch `phase-4/multiview-evaluation`); task IDs renumbered with former IDs listed; DR-29 amended; MASTER → v0.2.0 | `MASTER_PROJECT.md`, `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/decisions/CR-2-four-phase-restructure.md` |
| 2026-12-11 | Person 2 (agent) | **Phase 2 implemented (P2-T01…T11), TESTED / SYNTHETIC-VERIFIED:** `src/treescreen/features/*`, `configs/features.yaml`, `scripts/03_extract_features.py`, `scripts/11_pilot_repeatability.py`, 83 new tests, docs (`feature_spec`, `segmentation_model_card`, `thermal_calibration`, `phase_2_handoff`). Full suite 119 passed / 1 skipped, coverage 93 %, ruff + black clean. DR-33, 41–46 proposals recorded in MASTER §36.3 | all of the above + `MASTER_PROJECT.md` §25, §26.2, §36.3 |
| 2026-12-11 | Person 2 (agent) | Inspected the merged repository (H10 for Phase 1): fresh Linux clone gave 35 passed / 1 failed. Root cause: CRLF fixture checksums (KI-14). Fixed with LF-only CSV writing, 3 recomputed checksum lines and `.gitattributes`; noted `develop` lacks Phase 1 (KI-15) | `src/treescreen/data/{synthetic,schema}.py`, fixture `checksums.sha256`, `.gitattributes` |
| 2026-12-07 | Person 1 (agent) | Verified `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` (`770,840` bytes); created and validated empty real-data skeleton at `%USERPROFILE%\treescreen_data` (`EMPTY_PENDING_REAL_DATA`, F1/F3 approved); initialized `main`/`develop` (`2ef8908`) and committed (`1135397`) + pushed Phase 1 on `phase-1/dataset-pipeline` (H7 complete). Real dataset acquisition and validation remain PENDING. | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md` |
| 2026-12-07 | Person 1 (agent) | Installed Python 3.11.9 via winget, created `.venv`, pinned `requirements*.txt`, fixed `.gitignore` (`!tests/fixtures/**`) and duplicate-`tree_id` handling in `validate.py`, generated `tests/fixtures/synthetic_dataset/`, verified `pytest` (`36 passed, 1 real_data skipped`, 90% cov), `ruff`, `black`, and CLI scripts `00`–`02` on synthetic data. Marked Phase 1 `TESTED` (`SYNTHETIC-VERIFIED`). | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md`, `.gitignore`, `requirements*.txt`, `src/treescreen/data/validate.py`, `tests/*` |
| 2026-12-07 | Person 1 (agent) | Initialized local Git repo (`origin` empty), checked out `phase-1/dataset-pipeline`, wrote P1-T01..P1-T10 code/configs/docs/tests and draft `CR-1`. | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md` |
| 2026-12-06 | Documentation generation session | Initial creation of MASTER_PROJECT.md, IMPLEMENTATION_STATUS.md, README.md from the PDF and the project-lead decisions of 2026-12-06. All phases NOT STARTED; prototype recorded as REPORTED, UNVERIFIED. | all three |

## Agent update protocol

After every milestone: (1) re-inspect the repository and tests; (2) change only rows you have evidence for; (3) record test commands and observed results (counts, failures); (4) mark synthetic vs real data; (5) update §5.1–§5.7, the handoff table and the change log; (6) update MASTER/README if interfaces, decisions or commands changed; (7) never mark a phase `COMPLETED` before H1–H10 are all evidenced.
