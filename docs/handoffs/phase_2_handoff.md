# Phase 2 handoff — 2026-12-11

- Author: Person 2 (implemented with an AI coding agent)
- Branch / commit: local branch `phase-2/feature-extraction`, created from `main` at `beb63c6` (Phase 1 is merged into `main` via PR #1; `origin/develop` still points to the Phase 0 commit `2ef8908` — see Known issues). **Not yet committed or pushed** (H7 pending user approval).
- Merged into develop: No
- Status: **TESTED (`SYNTHETIC-VERIFIED`)** — NOT `COMPLETED` (H7 push, H8 lead review/merge and H10 next-phase inspection pending; no real images exist)

---

## What was completed (with file paths)

| Task | Files |
|---|---|
| P2-T01 segmentation choice + model card | `src/treescreen/features/segmentation/{__init__,base,color,manual}.py`, `docs/segmentation_model_card.md`. Backends: `color_threshold` (synthetic-only placeholder), `manual` (reference masks). SAM / Mask2Former **PLANNED, not implemented** (DR-41) |
| P2-T02 masks | trunk, visible cue, sealed surface (segmented); root-zone annulus (geometric, `ground_plane.py`) |
| P2-T03 a_v, s_v, κ_v | `features/descriptors.py`, `features/ground_plane.py` (DR-42 proposal: front-half ground annulus, Z³ area weights, image-ellipse fallback) |
| P2-T04 Eq. A lean | `features/lean.py` (rank/condition check, residuals, λ, λ_v) |
| P2-T05 τ_v | `features/thermal.py`, `docs/thermal_calibration.md` (never claims calibration without `temperature_c`) |
| P2-T06 q_vj, mask rules | `features/quality.py`, rules in `docs/feature_spec.md` §4 |
| P2-T07 trunk bboxes | `trunk_bbox_x0,y0,x1,y1` columns |
| P2-T08 assembler, validators, loader | `features/assemble.py`, `features/store.py` (`write_feature_tables`, `load_feature_tables`, `FeatureTables.view_matrix`, `validate_feature_tables`), `features/config.py`, `configs/features.yaml` |
| P2-T09 QC visualisation | `features/viz.py` (overlays, mask PNGs, descriptor histograms stamped for synthetic data) |
| P2-T10 pilot repeatability | `features/repeatability.py`, `scripts/11_pilot_repeatability.py` (τ test-retest pooled SD; IoU/Dice vs manual masks; DR-14 helper never decides without a pre-set tolerance) |
| P2-T11 tests + docs | `tests/features/*.py` (78 tests), `tests/integration/test_phase2_pipeline.py` (5 tests), shared fixtures in `tests/conftest.py`, `features/synthetic_scenes.py` (pinhole-rendered scenes with ground truth), `docs/feature_spec.md` |
| CLI | `scripts/03_extract_features.py` (exit 0 ok / 1 invalid or empty data or feature validation failure / 2 config error) |

**Phase 1 integration fix (approved scope: integration fix):** the committed fixture's `checksums.sha256` had been computed from Windows CRLF CSVs while Git stores LF, so `test_cli_fixture_validate_error_exit_and_empty_skeleton` failed on Linux/macOS clones. Fixed by writing CSVs with `lineterminator="\n"` (`data/synthetic.py`, `data/schema.py`), recomputing the three CSV checksum lines, and adding `.gitattributes` (`tests/fixtures/** -text`, binaries). CSV content is unchanged (verified byte-for-byte against a regeneration).

## What was NOT completed / deferred (owner, reason)

- **Learned segmentation backend (DR-41)** — Person 2 + lead: needs model choice, weights download and prompting strategy; not available in this environment. The colour backend must not be used on real photographs.
- **Real-image verification, manual pilot annotations, τ repeatability on real data** — lead / Person 2: no real data exist (DR-32, 33, 45, 65, 71).
- **Manual lean reference measurements** (part of DR-45) — format not defined.
- **H7 push / H8 merge / H10 inspection** — awaiting user approval to commit; then lead review.

## Interfaces exposed (Contract C2 — PROVISIONAL until lead approval)

- `load_feature_tables(path) -> FeatureTables(views: DataFrame, trees: DataFrame, manifest: dict)`
- `FeatureTables.view_matrix(tree_ids: list[str] | None = None, v_max: int | None = None) -> ViewArrays(tree_ids, X float32 (N,V,4), mask bool (N,V), Q float32 (N,V,4), azimuth float32 (N,V), t float32 (N,2))`; cue order `(a, s, lambda, tau)`; ascending `view_slot`; absent/invalid → NaN (X, t) / False (mask) / 0 (Q).
- `validate_feature_tables(ft) -> list[str]` (empty = valid); `write_feature_tables(out_dir, views, trees, manifest)` validates before writing.
- `extract_features(ds: TreeDataset, cfg: FeatureConfig, *, v_max=6, azimuth_slots=(0,…,300), all_sessions=False, keep_masks=False) -> ExtractionResult`.
- Columns, dtypes, units and NaN rules: `docs/feature_spec.md` §2–§4. Downstream rule: use rows with `mask == True` **and** the needed cues finite.
- `cue_tau` is in **relative raw units** whenever `tau_is_calibrated` is False (always the case today).

## Tests run (2026-12-11, Linux, Python 3.11.18, fresh `.venv` from pinned requirements)

- `python -m pytest -m "not real_data and not slow"` → **119 passed, 1 deselected** (36 Phase 1 + 83 Phase 2; synthetic data only).
- `python -m pytest --cov=treescreen` → **119 passed, 1 skipped** (`real_data`, `TREESCREEN_DATA_ROOT` unset); total coverage **93 %**.
- `ruff check src tests scripts` → All checks passed; `black --check src tests scripts` → 55 files unchanged.
- `scripts/03_extract_features.py --save-qc --save-masks` on synthetic scenes → exit 0, tables valid; on the Phase 1 fixture → exit 0 (most views `segmentation_failed` by design: random-stripe images); on the empty skeleton → exit 1; with `backend: sam` → exit 2.
- `scripts/11_pilot_repeatability.py` on synthetic scenes → exit 0, `tau_decision_DR14 = undecided_tolerance_not_set`.
- Accuracy against synthetic ground truth: `docs/feature_spec.md` §8 (a exact; κ ≤ 0.12°; t ≤ 0.005; τ ≤ 5 %; s mean error ≈ 0.017 at test resolution, unbiased at 2× resolution).
- **Consumer-side Contract C2 integration (Phase 3): NOT TESTED** (Phase 3 not started).

## Data used

Synthetic only: the committed Phase 1 fixture (`tests/fixtures/synthetic_dataset`) and synthetic scenes generated at test time (`generate_synthetic_scene_dataset`, seed 2026). **No real data.** All outputs carry `data_provenance = "synthetic"` and the manifest notice "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT".

## Decisions made / changed (DR IDs; approvals)

- Proposals implemented, **lead approval pending**: DR-33 (T_ref, registration), DR-42 (ground-plane correction), DR-43 (λ_v, q, lean thresholds), DR-44 (mask/NaN rules), DR-45 (annotation layout), DR-46 (bbox export). DR-41 stays open.
- Feature schema `0.1.0-provisional`; extra columns `session_id`, `mask_reason`, `s_method` (views) and `lean_reason` (trees) beyond MASTER §30.2.
- **CR-2** (`docs/decisions/CR-2-four-phase-restructure.md`): the plan now has four phases. The next phase is **Phase 3 — Anomaly detection (classical + quantum), dynamic gating and tabular baselines** (Persons 3 and 4, branch `phase-3/anomaly-gating`).

## Known issues

- `develop` does not contain Phase 1 (PR #1 was merged into `main`). Before Phase 2 is merged, the lead should fast-forward `develop` to `main` (or merge `main` into `develop`) so the MASTER §32.2 flow holds.
- The colour-threshold backend is tuned to the synthetic palette and will not work on real photos (DR-41).
- s_v accuracy is limited by pixel resolution at the annulus (≈ 11 image rows in test scenes); real images are larger. Root flare, camera pitch and uneven ground are untested error sources (KI-04, `docs/feature_spec.md` §6).
- The reference PDF filename differs from MASTER §25 (KI-12, unchanged).

## Exact starting point for Phase 3 (Persons 3 and 4, after Phase 2 is merged)

1. Read `docs/feature_spec.md`, this note, and `src/treescreen/features/store.py`.
2. Run `python -m pytest -m "not real_data and not slow"` (expect 119 passed).
3. Produce feature tables to work with:
   ```bash
   python -c "from treescreen.features.synthetic_scenes import generate_synthetic_scene_dataset as g; g('/tmp/scenes')"
   TREESCREEN_DATA_ROOT=/tmp/scenes python scripts/03_extract_features.py --config configs/features.yaml
   ```
   PowerShell: `$env:TREESCREEN_DATA_ROOT = "$env:TEMP\scenes"` before the second command (generate into that folder).
4. Load with `load_feature_tables("<root>/processed")`; build detector inputs from rows with `mask & all cues finite`.
5. First joint task: P3-T01 `docs/anomaly_interface.md` (Persons 3 + 4); Person 4 starts P3-T02 `qae_circuit_spec.md` in parallel.
