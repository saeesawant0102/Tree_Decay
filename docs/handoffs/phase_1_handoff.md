# Phase 1 handoff — 2026-12-07

- Author: Person 1
- Branch / commit: `phase-1/dataset-pipeline` (implementation commit `1135397`, branched from `develop` at `2ef8908`; pushed to `origin`)
- Merged into develop: No (PR into `develop` ready for Lead review per H8)
- Status: **TESTED (`SYNTHETIC-VERIFIED`)** — NOT `COMPLETED` (awaiting Lead review/merge H8 and Person 2 inspection H10; real dataset acquisition and validation remain PENDING)

---

## What was completed (with file paths)
- **P1-T01 Skeleton & tooling:**
  - `.gitignore`, `.env.example`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements-gpu.txt`, `.pre-commit-config.yaml`
  - `src/treescreen/__init__.py`, `src/treescreen/common/__init__.py`, `src/treescreen/data/__init__.py`, `docs/reference/README.md`
- **P1-T02 Config, seeds, device, manifest, logging:**
  - `configs/paths.yaml`
  - `src/treescreen/common/{constants,config,seeds,device,logging,manifest}.py`
  - `scripts/00_check_env.py`
- **P1-T03 Schema & docs:**
  - `configs/dataset.yaml` (`0.1.0-provisional`)
  - `src/treescreen/data/schema.py` (includes `create_empty_data_root`)
  - `docs/dataset_schema.md`, `docs/decisions/CR-1-tomography-raw-path.md` (DRAFT)
- **P1-T04 Validation:**
  - `src/treescreen/data/validate.py` (`ValidationReport`, `validate_dataset`)
  - `scripts/01_validate_dataset.py`
- **P1-T05 & P1-T06 Loaders & preprocessing:**
  - `src/treescreen/data/preprocess.py` (`load_and_normalize_rgb`, `read_thermal_raw`, `verify_image_readable`)
  - `src/treescreen/data/loaders.py` (`TreeDataset`, `ThermalFrame`)
- **P1-T07 Splits:**
  - `src/treescreen/data/splits.py` (`make_outer_splits`, `inner_splits`, `evaluate_supervised_eligibility`, `save_splits_json`, `Splits`, `Split`)
  - `scripts/02_make_splits.py`
- **P1-T08 Synthetic generator & fixture:**
  - `src/treescreen/data/synthetic.py` (`generate_synthetic_dataset`)
  - `tests/fixtures/synthetic_dataset/` (`n_trees=12, seed=12345`)
- **P1-T09 & P1-T10 Docs & tests:**
  - `docs/drive_setup.md`, `tests/conftest.py`, `tests/data/*.py`, `tests/integration/test_phase1_pipeline.py`
  - Pinned `requirements.txt` and `requirements-dev.txt` after fresh Python 3.11.9 `.venv` install

- **Real-data empty skeleton (F1/F3):** Created at `%USERPROFILE%\treescreen_data` via `create_empty_data_root()` and verified with `scripts/01_validate_dataset.py` (`Validation status: EMPTY_PENDING_REAL_DATA`, 0 rows, `data_provenance: None`).
- **Reference PDF:** Verified `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` exists (`770,840` bytes).

## What was NOT completed / deferred (owner, reason)
- **Git PR review/merge into `develop` and Person 2 inspection** (H8, H10): `phase-1/dataset-pipeline` awaits Lead review and merge before Phase 2 starts.
- **Real-data confirmation, acquisition & validation** (Lead / Person 1): DR-32, DR-34, DR-35, DR-36 remain provisional/pending; real dataset acquisition, placement, and validation are PENDING.

## Interfaces exposed (Contract C1 — PROVISIONAL where noted)
- `TreeDataset.from_config(cfg: Config) -> TreeDataset` / `TreeDataset.from_root(data_root: Path | str) -> TreeDataset`
  - `.trees: pd.DataFrame`, `.views: pd.DataFrame` (sortable by `view_slot`), `.labels: pd.DataFrame` (tomographed trees only), `.ratings: pd.DataFrame | None`
  - `load_rgb(view_id: str) -> np.ndarray` (`uint8`, `H x W x 3`, RGB, EXIF-corrected)
  - `load_thermal(view_id: str, session: Literal["am", "pm"]) -> ThermalFrame(raw, is_radiometric, temperature_c=None, metadata)`
- `make_outer_splits(trees, labels, kind: Literal["block5", "lowo"], seed: int) -> Splits`
- `inner_splits(train_tree_ids, n_inner: int | None = None, seed: int = 12345, *, trees: pd.DataFrame | None = None, labels: pd.DataFrame | None = None) -> list[Split]` *(PROVISIONAL F4: `trees` required keyword-only)*
- Nullable columns preserve `NaN` / `pd.NA` (never sentinels). Unlabelled trees are never given labels, weights, or sound status.

## Tests run
- `.\.venv\Scripts\python.exe -m pytest -m "not real_data and not slow"` → **36 passed, 1 deselected** (111.30s; synthetic data only).
- `.\.venv\Scripts\python.exe -m pytest -m real_data` → **1 skipped, 36 deselected** (both with `TREESCREEN_DATA_ROOT` unset and when pointing at a temporary empty skeleton).
- `.\.venv\Scripts\python.exe -m pytest --cov=treescreen` → **36 passed, 1 skipped**, **90% total coverage** (908 stmts, 95 missed).
- `.\.venv\Scripts\ruff.exe check src tests scripts` → **All checks passed!**
- `black` (`black.format_file_in_place(..., WriteBack.CHECK)`) across all 27 Python files → **black check PASSED** (note: `black` CLI multiprocessing hung in the Windows sandbox, so single-process `black` API check was used).
- `.\.venv\Scripts\python.exe scripts/00_check_env.py` → **Environment check PASSED** (Python 3.11.9, all 11 imports OK, CPU resolved, PennyLane 0.45.1 informational).
- `.\.venv\Scripts\python.exe scripts/01_validate_dataset.py --config configs/paths.yaml` (on synthetic temp root) → **Validation status: VALID** (exit 0).
- `.\.venv\Scripts\python.exe scripts/02_make_splits.py --config configs/paths.yaml --seed 12345` (run twice on synthetic temp root) → exit 0, identical SHA-256 hash (`D7C85E0829525245D60DE7217112BA175DE50DBF9FB58DC81AC95D5799F052DF`).
- Consumer-side Contract C1 integration (Phase 2): **NOT TESTED**.

## Data used
- Synthetic fixtures only (design & tests); **no real data** exists.

## Decisions made / changed (DR IDs; approvals)
- **Provisional (approved by Person 1; project-lead approval pending):** F4 (`inner_splits` `trees` kwarg), F6 (`eligible_supervised` criteria), F7 (greedy stratified group k-fold, `n_inner = min(4, n_train_blocks)`, single `splits_<schema>_<seed>.json`, `view_available=True` requires readable `rgb_path`).
- **Draft CR:** `docs/decisions/CR-1-tomography-raw-path.md` (DRAFT, not approved).
- **Pending DRs:** DR-32, DR-34, DR-35, DR-36, DR-37, DR-38, DR-68, DR-70.

## Known issues
- Real dataset acquisition, placement, and real-data validation are **PENDING**; empty real-data directories at `%USERPROFILE%\treescreen_data` are intentional scaffolding, never acquired data.
- Reference PDF filename in `docs/reference/Urban_Tree_Screening_Paper_Updated.pdf` differs from MASTER §25's `Urban_Tree_Decay_Screening_Literature_Review_and_Algorithm.pdf` (noted for Lead).

## Exact starting point for Person 2 (after Phase 1 is tested, committed, and merged)
1. Inspect `src/treescreen/data/{schema,loaders,splits}.py`, `docs/dataset_schema.md`, and `configs/dataset.yaml`.
2. Run `pytest -m "not real_data and not slow"` and load `tests/fixtures/synthetic_dataset/` via `TreeDataset.from_root(...)`.
