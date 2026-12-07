# IMPLEMENTATION_STATUS.md — Implementation Tracker

> **Document role:** *What has actually been built, tested and remains pending.* This is **not** a copy of the methodology (see [`MASTER_PROJECT.md`](MASTER_PROJECT.md)) and not a usage guide (see [`README.md`](README.md)).
>
> **Precedence rule:** If this document and the repository disagree, **the repository (actual code and observed test results) wins.** Correct this file; do not "fix" the repository to match it.
>
> **Maintenance rule:** Update after every meaningful milestone. Only record evidence that was actually observed. Never list a planned file as implemented.

| Field | Value |
|---|---|
| Last updated | 2026-12-07 |
| Updated by | Person 1 (Antigravity coding agent) |
| Repository inspected? | **YES — local workspace and `origin` (`https://github.com/saeesawant0102/Tree_Decay.git`) inspected (2026-12-07).** `main` and `develop` initialized with Phase 0 baseline (`2ef8908`); Phase 1 committed and pushed on `phase-1/dataset-pipeline`. |
| Git branch / commit | `phase-1/dataset-pipeline` (implementation commit `1135397`, branched from `develop` at `2ef8908`) |
| Documents version | MASTER_PROJECT.md 0.1.0 |

## Evidence ladder (copied from MASTER §0.1 for convenience)

`PLANNED` → `IMPLEMENTED` → `UNIT-TESTED` → `INTEGRATION-TESTED` → `SYNTHETIC-VERIFIED` → `REAL-IMAGE-VERIFIED` → `LABEL-VALIDATED` → `HELD-OUT EVALUATED`

Phase statuses: `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `IMPLEMENTED`, `TESTED`, `COMPLETED` (COMPLETED requires handoff checklist H1–H10, MASTER §27.4).

---

## 5.1 Project status overview

| Phase | Owner | Status | Evidence level reached | Handoff ready? | Blocked by |
|---|---|---|---|---|---|
| Phase 0 — lead prerequisites (repo, PDF in `docs/reference/`, prototype reconciliation) | Project lead | IN PROGRESS | — | n/a | R-01…R-04 outstanding (`Urban_Tree_Screening_Paper_Updated.pdf` verified in `docs/reference/`; prototype not supplied) |
| Phase 1 — Dataset engineering | Person 1 | TESTED | SYNTHETIC-VERIFIED | Ready for PR / Lead review (H7 pushed) | Real data PENDING; Lead review/merge (H8) & Person 2 inspection (H10) pending |
| Phase 2 — Features | Person 2 | NOT STARTED | PLANNED | No | Phase 1 |
| Phase 3 — Classical anomaly + B1/B2 | Person 3 | NOT STARTED | PLANNED | No | Phase 2 |
| Phase 4 — Quantum + gating | Person 4 | NOT STARTED | PLANNED | No | Phase 3; **DR-31 circuit approval (BLOCKED BY DESIGN APPROVAL)** |
| Phase 5 — Multi-view model + evaluation | Person 5 | NOT STARTED | PLANNED | No | Phase 4; **DR-39 (B0 data source)** |

**Statement of fact:** Local workspace inspected 2026-12-07. Python 3.11.9 `.venv` was created, dependencies were installed and pinned in `requirements*.txt`, the synthetic fixture `tests/fixtures/synthetic_dataset/` was generated, `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` is present (`770,840` bytes), the empty real-data skeleton was created and validated at `%USERPROFILE%\treescreen_data` (`EMPTY_PENDING_REAL_DATA`), and all Phase 1 synthetic tests and CLI checks passed (`36 passed, 1 real_data skipped`, 90% coverage, `ruff` and `black` checks passed). Real dataset acquisition and validation remain PENDING.

---

## 5.2 Phase-wise implementation tracker

### Phase 1 — Dataset Engineering and Data Pipeline

| Field | Value |
|---|---|
| Assigned member | Person 1 |
| Current status | TESTED (`SYNTHETIC-VERIFIED` only — NOT `COMPLETED`) |
| Work completed | P1-T01…P1-T10 implemented, `.venv` created (Python 3.11.9), deps pinned, committed synthetic fixture generated, empty real-data skeleton created & validated at `%USERPROFILE%\treescreen_data` (`EMPTY_PENDING_REAL_DATA`), 36 synthetic unit/integration tests + CLIs + `ruff`/`black` verified |
| Files created / modified | `.gitignore`, `.env.example`, `pyproject.toml`, `requirements*.txt`, `.pre-commit-config.yaml`, `configs/{paths,dataset}.yaml`, `src/treescreen/common/*`, `src/treescreen/data/*`, `scripts/00..02_*.py`, `docs/{dataset_schema,drive_setup}.md`, `docs/decisions/CR-1-tomography-raw-path.md`, `docs/handoffs/phase_1_handoff.md`, `tests/conftest.py`, `tests/data/*.py`, `tests/integration/test_phase1_pipeline.py`, `tests/fixtures/synthetic_dataset/*` |
| Tests written / passed / failed | 37 total (36 synthetic + 1 `real_data`): 36 passed / 0 failed / 1 skipped (`real_data`) |
| Pending tasks | Real dataset acquisition, placement, and real-data validation (DR-32, 34, 35); Lead review & merge of `phase-1/dataset-pipeline` into `develop` (H8); Person 2 inspection (H10) |
| Known bugs | None observed in synthetic tests; `black` CLI multiprocess invocation hung inside Windows sandbox so per-file `black.format_file_in_place(..., WriteBack.CHECK)` was used for verification |
| Dependencies | Phase 0 lead confirmation (R-01..R-04); real dataset acquisition pending |
| Handoff readiness | Producer-side synthetic ready (`SYNTHETIC-VERIFIED`); awaits Lead review/merge (H8) and Person 2 inspection (H10) |
| Pending-confirmation items | DR-32, DR-34, DR-35, DR-36, DR-37, DR-38, DR-68, DR-70 (provisional F4/F6/F7) |

### Phase 2 — Computer Vision and Feature Extraction

| Field | Value |
|---|---|
| Assigned member | Person 2 |
| Current status | NOT STARTED |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | P2-T01 … P2-T11 |
| Known bugs | None |
| Dependencies | Merged Phase 1 (loader, schema, splits, fixtures) |
| Handoff readiness | Not ready |
| Pending-confirmation items | DR-32, DR-33, DR-41, DR-42, DR-43, DR-44, DR-45, DR-46, DR-65, DR-71 |

### Phase 3 — Classical Anomaly Detection and Baselines

| Field | Value |
|---|---|
| Assigned member | Person 3 |
| Current status | NOT STARTED |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | P3-T01 … P3-T09 |
| Known bugs | None |
| Dependencies | Merged Phase 2 feature tables and loader (Contract C2) |
| Handoff readiness | Not ready |
| Pending-confirmation items | DR-47, DR-48, DR-49, DR-50, DR-51, DR-54, DR-57 |

### Phase 4 — Quantum Anomaly Detection and Dynamic Gating

| Field | Value |
|---|---|
| Assigned member | Person 4 |
| Current status | NOT STARTED (circuit module will additionally be **BLOCKED BY DESIGN APPROVAL** until DR-31 is approved) |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | P4-T01 … P4-T09 |
| Known bugs | None |
| Dependencies | Merged Phase 3 (`AnomalyDetector`, `PercentileScorer`, audit, closed-form unentangled; agreed `docs/anomaly_interface.md`) |
| Handoff readiness | Not ready |
| Pending-confirmation items | **DR-31**, DR-52, DR-53, DR-54, DR-55, DR-56 |

### Phase 5 — Multi-View Model, Training, Integration and Evaluation

| Field | Value |
|---|---|
| Assigned member | Person 5 |
| Current status | NOT STARTED |
| Work completed / files / tests | None / none / 0-0-0 |
| Pending tasks | P5-T01 … P5-T11 |
| Known bugs | None |
| Dependencies | Merged Phases 1–4; B0 source (DR-39); B3 backbone (DR-40) |
| Handoff readiness | Not ready |
| Pending-confirmation items | DR-39, DR-40, DR-58, DR-59, DR-60, DR-61, DR-62, DR-63, DR-64, DR-66, DR-67 |

---

## 5.3 File-level implementation inventory

**Rule:** a row says `EXISTS` only if the file was inspected in the repository. Everything below other than the three documents is `PLANNED — file does not exist`. Update the *Implementation*, *Tests*, and *Last update* columns as files are created.

### Documents

| Path | Purpose | Owner | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|---|
| `MASTER_PROJECT.md` | Source of truth for the project | Lead | EXISTS (v0.1.0, uncommitted) | n/a | PDF | 2026-12-06 |
| `IMPLEMENTATION_STATUS.md` | This tracker | all | EXISTS (updated 2026-12-07) | n/a | — | 2026-12-07 |
| `README.md` | Setup/run/contribute | all | EXISTS (updated 2026-12-07) | n/a | — | 2026-12-07 |
| `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` | Authoritative methodology (MASTER names `Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf`; filename difference noted for Lead) | Lead | EXISTS (`770,840` bytes, placed by Person 1; pending Lead confirmation under R-02) | n/a | — | 2026-12-07 |

### Phase 1 files (Person 1)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements-gpu.txt`, `.pre-commit-config.yaml` | packaging, markers, pinned deps (Python 3.11.9 `.venv`) | EXISTS (pinned) | n/a | — | 2026-12-07 |
| `.gitignore`, `.env.example` | exclude data/secrets/outputs (keep `tests/fixtures/`); env template | EXISTS | n/a | — | 2026-12-07 |
| `configs/paths.yaml`, `configs/dataset.yaml` | paths; views/azimuth/thresholds/schema version `0.1.0-provisional` | EXISTS | synthetic tests pass | — | 2026-12-07 |
| `src/treescreen/common/{config,seeds,device,logging,manifest,constants}.py` | config, seeds, device fallback, run manifest, constants | EXISTS | 8 passed (synthetic) | — | 2026-12-07 |
| `src/treescreen/data/schema.py` | schema `0.1.0-provisional` + `create_empty_data_root` | EXISTS | 2 passed (synthetic) | — | 2026-12-07 |
| `src/treescreen/data/validate.py` | dataset validation (`ValidationReport`) | EXISTS | 14 passed (synthetic) | schema | 2026-12-07 |
| `src/treescreen/data/loaders.py` | `TreeDataset`, RGB/thermal loaders (`ThermalFrame`) | EXISTS | 3 passed (synthetic) | schema | 2026-12-07 |
| `src/treescreen/data/preprocess.py` | EXIF orientation/colour/thermal raw read | EXISTS | 3 passed (synthetic) | loaders | 2026-12-07 |
| `src/treescreen/data/splits.py` | street-block 5-fold, LOWO, inner folds (provisional F4/F6/F7) | EXISTS | 4 passed (synthetic) | validate | 2026-12-07 |
| `src/treescreen/data/synthetic.py` | synthetic dataset generator (`provenance=synthetic`) | EXISTS | 2 passed (synthetic) | schema | 2026-12-07 |
| `tests/conftest.py`, `tests/data/*.py`, `tests/integration/test_phase1_pipeline.py` | markers, unit & integration tests | EXISTS | 36 passed, 1 `real_data` skipped | above | 2026-12-07 |
| `tests/fixtures/synthetic_dataset/` | committed tiny synthetic fixture (`n_trees=12, seed=12345`) | EXISTS | round-trip + CLI verified | synthetic.py | 2026-12-07 |
| `scripts/00_check_env.py`, `01_validate_dataset.py`, `02_make_splits.py` | CLIs | EXISTS | CLI + integration pass (synthetic) | above | 2026-12-07 |
| `docs/dataset_schema.md`, `docs/drive_setup.md`, `docs/decisions/CR-1-tomography-raw-path.md` | documentation & draft CR-1 | EXISTS | n/a | — | 2026-12-07 |
| `docs/handoffs/phase_1_handoff.md` | handoff note | EXISTS | n/a | — | 2026-12-07 |

### Phase 2 files (Person 2)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `configs/features.yaml` | feature config | PLANNED | — | P1 | — |
| `src/treescreen/features/segmentation/` | trunk/cue/annulus/sealed masks | PLANNED | — | loaders, DR-41 | — |
| `src/treescreen/features/descriptors.py` | a, s, κ | PLANNED | — | segmentation | — |
| `src/treescreen/features/lean.py` | Eq. A common lean fit | PLANNED | — | descriptors | — |
| `src/treescreen/features/thermal.py` | τ with calibration flag | PLANNED | — | DR-32, DR-33 | — |
| `src/treescreen/features/quality.py` | q_vj, masks | PLANNED | — | descriptors | — |
| `src/treescreen/features/{assemble,store,viz,repeatability}.py` | assembler, loader, QC viz, pilot repeatability | PLANNED | — | above | — |
| `scripts/03_extract_features.py`, `11_pilot_repeatability.py` | CLIs | PLANNED | — | above | — |
| `docs/{feature_spec,segmentation_model_card,thermal_calibration}.md` | documentation | PLANNED | n/a | — | — |
| `tests/features/`, `docs/handoffs/phase_2_handoff.md` | tests, handoff | PLANNED | — | — | — |

### Phase 3 files (Person 3)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `configs/anomaly.yaml` | detector config | PLANNED | — | P2 | — |
| `src/treescreen/anomaly/{base,sound_views,percentile,audit}.py` | protocol, leakage guard, percentile scaler, audit | PLANNED | — | features store | — |
| `src/treescreen/anomaly/{mahalanobis,classical_ae,unentangled}.py` | three classical detectors | PLANNED | — | base | — |
| `src/treescreen/baselines/{b1_logistic,b2_trees}.py` | B1, B2 | PLANNED | — | features | — |
| `scripts/04_run_classical_anomaly.py`, `06_run_baselines.py` | CLIs | PLANNED | — | above | — |
| `docs/anomaly_interface.md` | agreed score convention (with P4) | PLANNED | n/a | — | — |
| `tests/anomaly/`, `docs/handoffs/phase_3_handoff.md` | tests, handoff | PLANNED | — | — | — |

### Phase 4 files (Person 4)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `docs/design/qae_circuit_spec.md` | circuit specification for approval | PLANNED — **required first (DR-31)** | n/a | — | — |
| `configs/quantum.yaml`, `configs/gate.yaml` | PennyLane/shots/seeds; gate settings | PLANNED | — | — | — |
| `src/treescreen/quantum/encoding.py` | fixed encoding, rotations | PLANNED | — | — | — |
| `src/treescreen/quantum/circuit.py` | approved circuit | **BLOCKED BY DESIGN APPROVAL** | — | DR-31 | — |
| `src/treescreen/quantum/qae.py` | QAE training/distance/percentile | BLOCKED BY DESIGN APPROVAL (needs circuit) | — | circuit | — |
| `src/treescreen/quantum/unentangled_circuit.py` | one-RY-per-qubit control | PLANNED | — | encoding, P3 closed form | — |
| `src/treescreen/quantum/{shots,noise}.py` | finite shots; optional noise hook | PLANNED | — | — | — |
| `src/treescreen/gating/{gate,gated_features}.py` | `DynamicGate`, M0–M4 wiring | PLANNED | — | P3 interface | — |
| `scripts/05_run_quantum_anomaly.py` | CLI | PLANNED (blocked until circuit approved) | — | — | — |
| `docs/gating_spec.md`, `tests/quantum/`, `tests/gating/`, `docs/handoffs/phase_4_handoff.md` | docs, tests, handoff | PLANNED | — | — | — |

### Phase 5 files (Person 5)

| Path | Purpose | Implementation | Tests | Depends on | Last update |
|---|---|---|---|---|---|
| `configs/model.yaml`, `configs/evaluation.yaml` | hyperparameters, protocol | PLANNED | — | — | — |
| `src/treescreen/models/{tensors,multiview,losses,train,tune,calibrate}.py` | model and training | PLANNED | — | P2–P4 | — |
| `src/treescreen/baselines/b0_visual.py` | B0 interface | PLANNED — **BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE (DR-39)** | — | DR-39 | — |
| `src/treescreen/baselines/b3_image.py` | B3 pretrained image baseline | PLANNED | — | trunk bbox (DR-46), DR-40 | — |
| `src/treescreen/evaluation/{metrics,bootstrap,compare,robustness,ranking,failure_analysis}.py` | evaluation | PLANNED | — | models | — |
| `src/treescreen/pipeline/{cv_runner,run_all}.py` | nested-CV orchestration | PLANNED | — | all | — |
| `scripts/07…10_*.py`, `12_run_pipeline_synthetic.py` | CLIs | PLANNED | — | above | — |
| `docs/{model_spec,evaluation_protocol}.md`, `tests/models/`, `tests/evaluation/`, `tests/integration/`, `docs/handoffs/phase_5_handoff.md` | docs, tests, handoff | PLANNED | — | — | — |

---

## 5.4 Integration status

| Interface | Contract | Status | Evidence |
|---|---|---|---|
| Phase 1 loader → Phase 2 feature extraction | C1 | PARTIAL (producer-side tested on synthetic data; consumer-side Phase 2 NOT TESTED) | `tests/integration/test_phase1_pipeline.py` (synthetic only) |
| Phase 2 feature tables → Phase 3 classical detectors | C2 | NOT TESTED | none |
| Phase 2 feature tables → Phase 4 quantum detectors | C2 | NOT TESTED | none |
| Phase 3 anomaly scores/interface → Phase 4 (and unentangled equivalence) | C3 | NOT TESTED; interface not yet agreed (`docs/anomaly_interface.md`) | none |
| Phase 3 scores → Phase 5 | C3 | NOT TESTED | none |
| Phase 4 gated features → Phase 5 multi-view model | C4 | NOT TESTED | none |
| Phase 2 trunk bbox → Phase 5 B3 | C2/C5 | NOT TESTED | none |
| Phase 5 pipeline → evaluation and final ranking | C5 | NOT TESTED | none |

## 5.5 Testing status

| Category | Written | Run | Passed | Failed | Data type | Notes |
|---|---|---|---|---|---|---|
| Unit tests | 33 (`tests/data/*.py` excluding `real_data`) | 33 | 33 | 0 | synthetic | Config/seeds/device/manifest, schema/empty skeleton, loaders/preprocess, splits, synthetic fixture, validation (`pytest --cov=treescreen`: 90% total coverage) |
| Integration tests | 3 (`tests/integration/test_phase1_pipeline.py`) | 3 | 3 | 0 | synthetic | End-to-end synthetic fixture → loader → validation → splits + CLI checks |
| Pipeline tests | 0 | 0 | 0 | 0 | — | |
| Dataset validation | covered in unit/integration + CLI | — | — | — | synthetic | `01_validate_dataset.py` verified on synthetic root (`VALID`) and empty skeleton (`EMPTY_PENDING_REAL_DATA`) |
| Model tests | 0 | 0 | 0 | 0 | — | |
| Reproducibility checks | covered in unit/integration + CLI | — | — | — | synthetic | `02_make_splits.py --seed 12345` run twice produced identical SHA-256 hash (`D7C85E08...`) |
| End-to-end execution | 0 | 0 | — | — | — | |
| Tests on real images / tomography | 1 (`tests/data/test_real_data_skip.py`) | 1 (skipped) | 0 | 0 | real | Skipped both when `TREESCREEN_DATA_ROOT` unset and when pointing to an empty skeleton (`1 skipped, 36 deselected`) |

### Reported prototype results (NOT verified by this project)

| Item | Reported value (PDF, 5 Dec 2026) | Status |
|---|---|---|
| Prototype of Algorithms 1–4 | exists | **REPORTED, UNVERIFIED — SOURCE CODE NOT AVAILABLE FOR INSPECTION** |
| Unit tests | 11, all pass | **REPORTED, not independently verified** |
| Five-fold pipeline end to end | runs, on made-up data only | REPORTED, UNVERIFIED |
| Not built per PDF | segmentation, B3, B0, hardware noise models, failure follow-up | consistent with Phases 2/5 being NOT STARTED |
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
| DR-31 | Exact QAE circuit (axes, CNOT connectivity, gate order, measurement) | **BLOCKED BY DESIGN APPROVAL** | Person 4 → Lead approval | before circuit code |
| DR-32 | Thermal camera model, radiometric vs JPEG, calibration | PENDING REAL-DATA CONFIRMATION | Lead / P1 / P2 | P1 record; P2 before τ |
| DR-33 | T_ref definition, AM/PM registration | OPEN | P2 + Lead | before P2 τ work |
| DR-34 | Tomography device, format, label schema | PENDING REAL-DATA CONFIRMATION | Lead / P1 | before real-data P1 sign-off |
| DR-35 | Street-block and ward definitions | PENDING REAL-DATA CONFIRMATION | Lead / P1 | before real-data splits |
| DR-36 | Dataset schema v1.0 finalisation | PROVISIONAL (`0.1.0-provisional` implemented; F4/F6/F7 approved by Person 1, lead approval pending) | P1 | at real-data confirmation |
| DR-37 | Repeated sessions handling (`is_primary_session`) | PROVISIONAL (schema + synthetic fixture implemented; lead approval pending) | P1 | P1 |
| DR-38 | Artefact formats (CSV/Parquet/JSON) | PROVISIONAL (CSV metadata + single JSON splits implemented) | P1/P2 | P1/P2 handoffs |
| DR-70 | Split construction details (greedy stratified group k-fold, `n_inner = min(4, n_train_blocks)`) | PROVISIONAL (approved by Person 1; project-lead approval pending) | P1 | P1 |
| DR-39 | B0 rating source | **PLANNED — BLOCKED BY CONFIRMATION OF AN EXISTING VISUAL INSPECTION RATING DATA SOURCE** | Lead / P5 | before Phase 5 B0 |
| DR-47 | Definition of "sound" for detector fitting | OPEN | P3 / Lead | before P3 coding |
| DR-52 | Four-cue detectors/gates when τ is excluded | OPEN | P3/P4 / Lead | before P4 handoff |
| DR-63 | Pre-specified bootstrap/Holm family, H1 direction, seed aggregation | OPEN | Lead | before any outer-fold results viewed |
| DR-64 | Inspection budget *b* | OPEN (default 10 %) | Lead | after pilot prevalence |
| DR-65 / DR-71 | τ noise tolerance; pilot execution | OPEN | Lead / P2 | before pilot analysis |
| DR-69 | Prototype reconciliation | OPEN | Lead | Phase 0 |
| DR-68 | Repo name/URL | OPEN (`https://github.com/saeesawant0102/Tree_Decay.git` configured locally as `origin`; remote currently empty; pending Lead confirmation) | Lead | Phase 0 |

Any change to the primary target (DR-01) or any other locked item requires the change-control procedure (MASTER §32.6). **No such change has been made.**

### 5.6.2 Known issues

| ID | Type | Description | Owner | Status |
|---|---|---|---|---|
| KI-01 | Data | No real data confirmed (images, thermal, tomography, ratings) | Lead | Open |
| KI-02 | Method | τ has no literature support as decay cue; pilot must establish it | P2/Lead | Open |
| KI-03 | Method | QAE has 32 trainable values vs 22 for classical AE; quantum repair was chosen on made-up data; must report both facts and repeat audit on pilot data | P3/P4 | Open |
| KI-04 | Method | Lean fit assumes straight trunk/level camera/no distortion; real-world error untested | P2 | Open |
| KI-05 | Method | Failures are too rare for a failure-primary study; failure analysis exploratory only | P5 | Accepted |
| KI-06 | Method | Anomalous ≠ decayed; species/site false alarms must be reported | P5 | Open |
| KI-07 | Method | Possible null result for the quantum gate | P4/P5 | Accepted |
| KI-08 | Literature | References only partly verified (per PDF); systematic IEEE Xplore search required before novelty claims | Lead | Open |
| KI-09 | Repo | Team repository not inspected when documents were generated; status is based only on supplied materials | Lead | Open |
| KI-10 | Methodology | Spec ambiguity: PDF refers to "sound" trees without defining it for sensitivity thresholds (DR-47); H1 direction vs two-sided test ambiguity (DR-63) | Lead | Open |
| KI-11 | Data | Real dataset acquisition and placement are **PENDING REAL-DATA CONFIRMATION**; empty real-data skeleton directories (`create_empty_data_root`, including reserved `raw/tomography/`) are intentional scaffolding, not acquired data | Lead / P1 | Open |
| KI-12 | Docs | Reference PDF filename difference: MASTER §25 names `Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf`, whereas Person 1's copy is `Urban_Tree_Screening_Paper_Updated.pdf` (noted for Lead) | Lead / P1 | Open |
| KI-13 | Interface | Provisional C1 refinement (F4): `inner_splits` accepts keyword-only `trees: pd.DataFrame | None = None` for `street_block_id` grouping (approved by Person 1; lead approval pending) | P1 | Open |

### 5.6.3 Deviations from the master methodology

None recorded.

### 5.6.4 Approved changes

None. (Approved *project decisions* of 2026-12-06 are APD entries DR-19…DR-30 in MASTER §36.2; they define implementation conventions, not changes to the methodology.)

---

## 5.7 Latest project state

| Item | Value |
|---|---|
| Current overall phase | **Phase 1 — TESTED (`SYNTHETIC-VERIFIED`; ready for Lead review/merge to `develop`; real-data validation PENDING)** |
| Latest completed milestone | P1-T01…P1-T10 implemented and synthetically verified (`36 passed, 1 real_data skipped`, 90% coverage, `ruff`/`black` pass, CLI scripts verified); `Urban_Tree_Screening_Paper_Updated.pdf` verified in `docs/reference/`; empty real-data skeleton created and validated at `%USERPROFILE%\treescreen_data` (`EMPTY_PENDING_REAL_DATA`). |
| What the next person must do | **Project lead:** Confirm R-01…R-04, review provisional F4/F6/F7 + `CR-1`, and review/merge `phase-1/dataset-pipeline` into `develop` (H8). **Person 2:** Pull merged `develop`, inspect Phase 1 code/handoff (H10), and begin Phase 2. |
| Exact starting point for Person 2 (after Phase 1 merge) | Inspect `src/treescreen/data/{schema,loaders,splits}.py`, `docs/dataset_schema.md`, `configs/dataset.yaml`, and `docs/handoffs/phase_1_handoff.md`; run `pytest -m "not real_data and not slow"`. |
| Required files to inspect | `MASTER_PROJECT.md`, `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md`, `src/treescreen/data/*` |
| Required tests to run | `.\.venv\Scripts\python.exe -m pytest -m "not real_data and not slow"` (`36 passed, 1 deselected`); `.\.venv\Scripts\python.exe -m pytest -m real_data` (`1 skipped, 36 deselected`); `.\.venv\Scripts\python.exe -m pytest --cov=treescreen` (`36 passed, 1 skipped`) |
| Blocking dependencies | Lead review/merge (H8); real dataset acquisition and placement (DR-32, DR-34, DR-35) remain PENDING |

---

## Handoff sign-off table (complete this per phase; H1–H10 in MASTER §27.4)

| Phase | H1 impl | H2 unit | H3 integ | H4 docs | H5 status | H6 outputs | H7 push | H8 review+merge | H9 handoff note | H10 next member inspected merged repo | Phase status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ☑ | ☑ (synthetic) | ☐ (producer only; P2 pending) | ☑ | ☑ | ☑ (synthetic fixture) | ☑ | ☐ | ☑ | ☐ | TESTED |
| 2 | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | NOT STARTED |
| 3 | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | NOT STARTED |
| 4 | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | NOT STARTED |
| 5 | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | ☐ | NOT STARTED |

## Scientific-validation ladder (separate from code status)

| Claim | Evidence required | Status |
|---|---|---|
| Pipeline executes | SYNTHETIC-VERIFIED | Phase 1 data pipeline SYNTHETIC-VERIFIED; full 5-phase pipeline not reached (Phases 2–5 NOT STARTED) |
| Features extracted from real images | REAL-IMAGE-VERIFIED | not reached |
| τ is repeatable | pilot repeatability on ≥ 2 days | not reached |
| Segmentation overlap acceptable | vs manual masks | not reached |
| Cues relate to tomography | LABEL-VALIDATED | not reached |
| Models generalise to unseen street blocks/wards | HELD-OUT EVALUATED on real data | not reached |
| Quantum gate vs classical AE gate (M4 vs M2) | real-data held-out CI | not reached; null result plausible |

## Change log (dated; newest first)

| Date | Author | Change | Docs touched |
|---|---|---|---|
| 2026-12-07 | Person 1 (agent) | Verified `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` (`770,840` bytes); created and validated empty real-data skeleton at `%USERPROFILE%\treescreen_data` (`EMPTY_PENDING_REAL_DATA`, F1/F3 approved); initialized `main`/`develop` (`2ef8908`) and committed (`1135397`) + pushed Phase 1 on `phase-1/dataset-pipeline` (H7 complete). Real dataset acquisition and validation remain PENDING. | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md` |
| 2026-12-07 | Person 1 (agent) | Installed Python 3.11.9 via winget, created `.venv`, pinned `requirements*.txt`, fixed `.gitignore` (`!tests/fixtures/**`) and duplicate-`tree_id` handling in `validate.py`, generated `tests/fixtures/synthetic_dataset/`, verified `pytest` (`36 passed, 1 real_data skipped`, 90% cov), `ruff`, `black`, and CLI scripts `00`–`02` on synthetic data. Marked Phase 1 `TESTED` (`SYNTHETIC-VERIFIED`). F1/F3 real skeleton and PDF placement remain pending. | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md`, `.gitignore`, `requirements*.txt`, `src/treescreen/data/validate.py`, `tests/*` |
| 2026-12-07 | Person 1 (agent) | Initialized local Git repo (`origin` empty), checked out `phase-1/dataset-pipeline`, wrote P1-T01..P1-T10 code/configs/docs/tests and draft `CR-1`. Blocked on Python 3.11 installation before running `.venv` install and tests. | `IMPLEMENTATION_STATUS.md`, `README.md`, `docs/handoffs/phase_1_handoff.md` |
| 2026-12-06 | Documentation generation session | Initial creation of MASTER_PROJECT.md, IMPLEMENTATION_STATUS.md, README.md from the PDF and the project-lead decisions of 2026-12-06. No repository was accessible; all phases NOT STARTED; prototype recorded as REPORTED, UNVERIFIED. | all three |

## Agent update protocol

After every milestone: (1) re-inspect the repository and tests; (2) change only rows you have evidence for; (3) record test commands and observed results (counts, failures); (4) mark synthetic vs real data; (5) update §5.1–§5.7, the handoff table and the change log; (6) update MASTER/README if interfaces, decisions or commands changed; (7) never mark a phase `COMPLETED` before H1–H10 are all evidenced.
