# Urban Tree Internal-Decay Screening

Multi-view RGB + thermal screening to **rank urban trees for arborist inspection**, using geometric/visual/thermal cues, anomaly scores learned from tomography-confirmed sound trees (classical and quantum), dynamic reliability gating, and a multi-view neural model.

> ⚠️ **Responsible-use statement.** This is an **inspection-prioritisation tool**. It ranks trees for expert inspection. It **never certifies that a tree is safe.** Any tree with a severe visible defect must go to an arborist regardless of model score. Outputs derived from synthetic data are **not scientific results.**

| Document | Purpose |
|---|---|
| [`MASTER_PROJECT.md`](MASTER_PROJECT.md) | What the project is, the methodology, contracts, decision register, agent instructions |
| [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) | What is actually built and tested; the next step |
| `README.md` (this file) | Setup, commands, workflow |

> **How to read command status.** Everything in this README is marked **PLANNED** unless the status table in §20 says otherwise. A planned command is a target interface, not something that works yet. If this file and the repository disagree, the repository wins.

---

## 1. Research objective

Estimate the probability that a tree has **≥ 30 % compromised cross-sectional area on tomography** (the primary binary target; 20 % and 40 % are sensitivity checks) and rank trees so that a limited inspection budget (default top 10 %, fixed after the pilot) captures as many truly decayed trees as possible. Monsoon tree failure is a secondary exploratory outcome.

## 2. Methodology in brief

1. **Data:** multiple views per tree (nominally six at 0°, 60°, …, 300°; north = 0, clockwise), RGB, thermal at ~08:30 and ~18:30, tree/site covariates, tomography labels with known sampling probabilities.
2. **Descriptors per view:** decay-cue area ratio `a`, root-zone sealing ratio `s`, lean `λ` (from one 3D lean vector fitted across views), thermal residual `τ`; plus masks and cue-quality scores.
3. **Anomaly detectors** (fitted on training-fold tomography-confirmed sound views only): Mahalanobis, classical autoencoder (4→2→4), four-qubit quantum autoencoder (fixed encoding, four cue-order rotations), unentangled control (all four cues).
4. **Dynamic gate:** `g = 1 + tanh(γρ + δq)`, `z = g ⊙ x`.
5. **Multi-view model:** circular Conv1D over azimuth → shared view encoder → attention pooling → fusion with covariates → sigmoid.
6. **Evaluation:** 5 outer folds by street block, leave-one-ward-out, weighted recall at inspection budget, precision, PR-AUC, Brier, calibration, paired block bootstrap; models B0–B3 and M0–M4; primary contrast **M4 vs M2**.

Details and equations: [`MASTER_PROJECT.md`](MASTER_PROJECT.md) §7–§8.

## 3. Architecture summary

```mermaid
flowchart LR
    D["Phase 1: dataset + splits"] --> F["Phase 2: features"]
    F --> C["Phase 3: classical anomaly + B1/B2"]
    C --> Q["Phase 4: quantum anomaly + gate"]
    Q --> M["Phase 5: multi-view model + evaluation"]
    F -. "feature tables" .-> Q
    F -. "trunk crops" .-> M
```

## 4. Technology stack

Python 3.11 · numpy / pandas / pyarrow / scipy · scikit-learn · PyTorch (CPU default, optional CUDA) · OpenCV / Pillow · segmentation model (SAM and/or Mask2Former, selection pending) · **PennyLane** (`default.qubit`) · matplotlib · pytest, ruff, black · Git/GitHub · Google Drive (data) · Google Antigravity (agent IDE). Pinned versions will live in `requirements*.txt` (**PLANNED**).

## 5. Repository structure (planned — see MASTER §25 for the full tree)

```text
<REPO_NAME>/
├── MASTER_PROJECT.md  IMPLEMENTATION_STATUS.md  README.md
├── configs/        # YAML configuration (paths, dataset, features, anomaly, quantum, gate, model, evaluation)
├── docs/           # schema, specs, decisions, handoffs, reference PDF
├── src/treescreen/ # common, data, features, anomaly, baselines, quantum, gating, models, evaluation, pipeline
├── scripts/        # thin command-line wrappers (00_ … 12_)
├── tests/          # unit / integration tests and synthetic fixtures
├── notebooks/      # exploratory only
└── outputs/        # git-ignored run results
```

**Large datasets are never committed.** They live in shared storage (Google Drive) and are located through `TREESCREEN_DATA_ROOT`.

## 6. Dataset acquisition (Google Drive)

> Real dataset availability is **PENDING REAL-DATA CONFIRMATION** (camera model, radiometric vs JPEG thermal, tomography format, ward/block definitions are unconfirmed). Until real data exist, develop and test with the synthetic fixtures (**PLANNED** from Phase 1).

1. Ask the project lead for access to the shared Drive folder: `<DRIVE_LINK_PENDING>`.
2. Install **Google Drive for Desktop** and make the folder available offline, **or** download it and copy it to a local SSD (recommended: streaming drives are slow for image reads).
3. Do **not** copy data into the repository folder. Never commit raw images, `.env` files, credentials or private location data.

Provisional dataset layout (schema `0.1.0-provisional`; details in MASTER §10–§11):

```text
<DATA_ROOT>/
├── manifest.yaml
├── raw/rgb/<tree_id>/<session_id>/<view_id>.<ext>
├── raw/thermal/<tree_id>/<session_id>/<view_id>_am.<ext>   # ~08:30
│                                      └── <view_id>_pm.<ext> # ~18:30
├── metadata/{trees.csv, views.csv, tomography.csv, [inspection_ratings.csv], [followup_events.csv]}
├── annotations/  interim/  processed/  splits/
```

## 7. Dataset directory configuration

Paths are configurable (**PLANNED**: `configs/paths.yaml`, `.env.example`). Windows PowerShell:

```powershell
# current session only
$env:TREESCREEN_DATA_ROOT   = "D:\treescreen_data"          # or your Drive path, e.g. "G:\My Drive\<DRIVE_FOLDER_NAME>"
$env:TREESCREEN_OUTPUT_ROOT = "$PWD\outputs"

# persist for your user account (open a new terminal afterwards)
setx TREESCREEN_DATA_ROOT "D:\treescreen_data"
```

## 8. Python environment setup (Windows PowerShell)

Requires Python **3.11**. CPU-only works everywhere; GPU is optional.

See [`docs/drive_setup.md`](docs/drive_setup.md) for the full Windows PowerShell setup guide.

```powershell
git clone https://github.com/saeesawant0102/Tree_Decay.git
cd Tree_Decay
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
```

macOS / Linux: `python3.11 -m venv .venv && source .venv/bin/activate`.

## 9. Dependency installation (Phase 1 pinned for Python 3.11; CPU default)

```powershell
pip install -r requirements.txt          # CPU runtime (default; pinned)
pip install -r requirements-dev.txt      # tests, lint (pinned)
# OPTIONAL GPU: see requirements-gpu.txt and install the CUDA build of PyTorch matching your driver,
# then set  device: cuda  in configs/model.yaml. The pipeline falls back to CPU if CUDA is unavailable.
python scripts/00_check_env.py           # IMPLEMENTED: verifies Python 3.11, imports, device, PennyLane
```

Not every teammate has the same GPU/CUDA setup, so no pipeline step may require CUDA.

## 10. Run dataset validation (IMPLEMENTED, Phase 1)

```powershell
python scripts/01_validate_dataset.py --config configs/paths.yaml
python scripts/02_make_splits.py --seed 12345       # street-block 5-fold, leave-one-ward-out
```

## 11. Run feature extraction (PLANNED, Phase 2)

```powershell
python scripts/03_extract_features.py --config configs/features.yaml
python scripts/11_pilot_repeatability.py            # τ test-retest, segmentation overlap
```

Output: `processed/features_views.parquet`, `features_trees.parquet`. Downstream models do **not** re-run segmentation.

## 12. Run classical anomaly detection (PLANNED, Phase 3)

```powershell
python scripts/04_run_classical_anomaly.py --config configs/anomaly.yaml
python scripts/06_run_baselines.py --config configs/evaluation.yaml    # B1, B2 (B3/B0 added in Phase 5)
```

These scripts produce per-fold diagnostics and the sensitivity audit. In the real pipeline, detectors are re-fitted **inside every training fold** to prevent leakage.

## 13. Run quantum anomaly detection (PLANNED, Phase 4)

```powershell
python scripts/05_run_quantum_anomaly.py --config configs/quantum.yaml
```

- Simulator: PennyLane `default.qubit`; training analytic (`shots=None`); finite-shot evaluation 10,000 (primary), 1,000 / 5,000 (sensitivity). Seeds configurable.
- **Blocked until the QAE circuit specification (`docs/design/qae_circuit_spec.md`) is written by Person 4 and approved by the project lead (DR-31).**
- Results are simulator results, **not** quantum-hardware results.

## 14. Train the multi-view model (PLANNED, Phase 5)

```powershell
python scripts/07_train_multiview.py --config configs/model.yaml
```

Hyperparameters are tunable in `configs/model.yaml`; selection occurs in inner folds only, with equal search budgets for all models.

## 15. Run evaluation (PLANNED, Phase 5)

```powershell
python scripts/08_evaluate.py   --config configs/evaluation.yaml
python scripts/09_robustness.py --config configs/evaluation.yaml
python scripts/10_inspection_ranking.py --config configs/evaluation.yaml
python scripts/12_run_pipeline_synthetic.py      # smoke test on synthetic data ONLY
```

B0 (existing visual inspection rating) is **blocked pending a genuine rating source (DR-39)**; B3 (pretrained image network) is planned. Neither is silently dropped.

## 16. Run tests (Phase 1 synthetic + real_data skip IMPLEMENTED)

```powershell
pytest -m "not real_data and not slow"          # IMPLEMENTED (Phase 1): fast synthetic tests
pytest -m real_data                              # IMPLEMENTED (Phase 1): skips when real data absent (skipped ≠ passed)
pytest -m quantum                                # PLANNED (Phase 4): PennyLane tests
pytest --cov=treescreen                          # IMPLEMENTED (Phase 1)
```

Synthetic-data tests show that code runs, **not** that models work on real trees.

## 17. Git branch and collaboration workflow

| Branch | Use |
|---|---|
| `main` | stable, reviewed milestones only |
| `develop` | shared integration branch |
| `phase-1/dataset-pipeline` … `phase-5/multiview-evaluation` | one per team member |

```powershell
git fetch origin
git checkout develop
git pull origin develop
git checkout -b phase-N/<name>            # or: git checkout phase-N/<name>; git merge develop
# ... work, test, update docs ...
git status
git add <specific files>
git commit -m "phaseN(<module>): <summary>"
git push -u origin phase-N/<name>         # then open a Pull Request into develop
```

The project lead reviews every PR and resolves conflicts; automatic merges are not assumed safe. **AI agents must not commit, push or merge without your explicit approval.**

## 18. Five-phase contribution guide

| Phase | Owner | Branch | Summary | Hand-off to next |
|---|---|---|---|---|
| 1 | Person 1 | `phase-1/dataset-pipeline` | schemas, loaders, validation, splits, fixtures | loader + splits |
| 2 | Person 2 | `phase-2/feature-extraction` | segmentation, descriptors, lean, τ, quality | feature tables |
| 3 | Person 3 | `phase-3/classical-anomaly` | Mahalanobis, AE, unentangled, percentile, audit, B1/B2 | anomaly interface |
| 4 | Person 4 | `phase-4/quantum-gating` | QAE, unentangled circuit, dynamic gate | gated features |
| 5 | Person 5 | `phase-5/multiview-evaluation` | model, nested CV, calibration, evaluation, B0/B3, ranking | final results |

**Starting a phase (using Google Antigravity):**
1. Pull the merged `develop` branch and create/check out your phase branch.
2. Paste the **reusable agent preamble** (MASTER Appendix A) and your **phase block** (Appendix B) into the agent.
3. The agent must read all three Markdown documents, inspect the real repository and Git state, verify the previous phase by running its tests, and present a plan **before** coding.
4. Finish only when the handoff checklist H1–H10 (MASTER §27.4) is evidenced: implementation, tests, docs, status update, pushed, reviewed and merged, handoff note, and the next person has inspected the merged repo.

Every phase updates `IMPLEMENTATION_STATUS.md`; update `MASTER_PROJECT.md` / this README if interfaces, decisions or commands changed.

## 19. Pending decisions you should know about

Full list in MASTER §36. Critical ones: **DR-31** exact QAE circuit (blocked by design approval) · **DR-32** thermal radiometry/calibration · **DR-34** tomography format · **DR-35** street-block/ward definitions · **DR-39** B0 rating source · **DR-36** dataset schema v1.0 · **DR-63** pre-specified comparison settings (must be fixed before any outer-fold results are viewed).

## 20. Current implementation status

*(Last updated 2026-12-07 — see [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) for the authoritative, detailed tracker. Note: reference PDF filename difference — `Urban_Tree_Screening_Paper_Updated.pdf` vs MASTER's `Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf` — is recorded in `IMPLEMENTATION_STATUS.md` §5.6 for the project lead.)*

| Phase | Status |
|---|---|
| 1 Dataset | TESTED (`SYNTHETIC-VERIFIED`; real dataset acquisition & validation PENDING; Lead review/merge pending) |
| 2 Features | NOT STARTED |
| 3 Classical anomaly | NOT STARTED |
| 4 Quantum + gating | NOT STARTED (circuit **BLOCKED BY DESIGN APPROVAL**) |
| 5 Model + evaluation | NOT STARTED (B0 **BLOCKED** on rating source) |

| Command / script | Status |
|---|---|
| `scripts/00_check_env.py`, `01_validate_dataset.py`, `02_make_splits.py` | **IMPLEMENTED (verified on synthetic data)** |
| `scripts/03_extract_features.py` … `scripts/12_run_pipeline_synthetic.py` | **all PLANNED — none implemented** |
| `requirements*.txt`, `configs/{paths,dataset}.yaml` | **IMPLEMENTED (pinned after Python 3.11.9 `.venv` install test)** |
| `configs/{features,anomaly,quantum,gate,model,evaluation}.yaml` | PLANNED |

A first Python prototype of the algorithms is **reported** to exist with 11 passing tests on made-up data, but its source was not available for inspection: **REPORTED, UNVERIFIED.** No real-data experiment has been run, and no scientific result exists yet.

## 21. Limitations

- Visible external cues are not the same as internal decay; segmentation models do not detect biological decay.
- Thermal residual τ has no literature support as a decay cue; it must be validated in the pilot, and ordinary JPEG thermal images do not give calibrated temperatures.
- The tomography labels cover only sampled trees; untested trees are not "sound".
- Anomalous ≠ decayed; false alarms by species and site type must be reported.
- A null result for the quantum gate is plausible and will be reported if it occurs.
- Real-world lean-estimation error is untested.
- Reference list only partly verified; confirm on IEEE Xplore/proceedings before submission.

**This tool prioritises inspection. It does not certify tree safety.**
