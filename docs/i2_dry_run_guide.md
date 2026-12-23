# I2 Dry-Run Guide for Tanish (`docs/i2_dry_run_guide.md`)

> **Purpose:** Run the full nested grouped CV pipeline end-to-end on the real Step 0 bundle with **globally shuffled labels** (`--shuffle global`) before Gate 2. Every model must achieve `ROC-AUC` near `0.50` and leakage invariants must hold.
>
> **Privacy & safety rule:** Run outputs (`predictions.csv`, `effective_labels.csv`) contain per-tree entries and **must go to a Drive or git-ignored directory (e.g. `outputs/`) — never commit them to Git**. Post **summary tables only**. This is a software dry run, never a safety certification.

---

## 1. Required Inputs

A validated Step 0 bundle directory (`<BUNDLE_DIR>`) containing at minimum:
- `context.csv` (T7: `tree_id`, `genus`, `leaf_type`, `height_m`, `dbh_cm`, `data_provenance`)
- `groups.csv` (T8: `tree_id`, `group_id`, `site_id`, `data_provenance`)
- `labels.csv` (`tree_id`, `label_status`, `decayed`, `threshold_pct`, `data_provenance`)
- `folds.csv` (generated from `groups.csv` by S2 below)
- `features/features_views.parquet`, `features/features_trees.parquet`, `features/feature_manifest.json` (`park_rgb_v1`, from I1)
- `embeddings/embeddings.parquet`, `embeddings/embedding_manifest.json` (if running `B3`)
- Optional reporting-only metadata CSV (`--group-metadata <META_CSV>`) mapping `tree_id` or `group_id` to `survey_period`, `genus`, `leaf_type`, or `label_source` for subgroup tables.

---

## 2. Exact Commands (Run in Drive / Git-Ignored Output Folder)

### Step A — Generate `folds.csv` (5 repeats × 5 outer × 4 inner, group-only)

```powershell
python scripts/19_make_folds.py `
  --groups "<BUNDLE_DIR>\groups.csv" `
  --labels "<BUNDLE_DIR>\labels.csv" `
  --out "<BUNDLE_DIR>\folds.csv" `
  --repeats 5 --outer-folds 5 --inner-folds 4 --seed 12345
```

### Step B — Run I2 Dry Run (`--shuffle global`) + Evaluation

*(Once Aashka's `K8` models are merged into `main`, replace/add `--model module.path:Factory` entries alongside `random` and `dummy_cov`.)*

```powershell
python scripts/20_run_cv.py `
  --bundle "<BUNDLE_DIR>" `
  --out "outputs\i2_dry_run" `
  --run-id "i2_global_shuffle" `
  --model random `
  --model dummy_cov `
  --model dummy_cue `
  --shuffle global `
  --seed 12345 `
  --budget 0.30 `
  --n-boot 2000 `
  --evaluate
```

*(Optional diagnostic check — within-group shuffle; preserves each group's decay rate, so AUC above 0.50 can reflect site/season structure and is not by itself a code leak:)*

```powershell
python scripts/20_run_cv.py `
  --bundle "<BUNDLE_DIR>" `
  --out "outputs\i2_within_group_diag" `
  --run-id "i2_within_group" `
  --model dummy_cov `
  --model dummy_cue `
  --shuffle within_group `
  --seed 12345 `
  --evaluate
```

---

## 3. Outputs & What to Post

### Generated in `<OUT_DIR>` (stay in Drive / git-ignored `outputs/`)
- `predictions.csv` — Step 0 out-of-fold predictions (**DO NOT SHARE OR COMMIT**)
- `effective_labels.csv` — the single per-run shuffled label table (**DO NOT SHARE OR COMMIT**)
- `run_metadata.json` — git commit, dirty state, config hash, `labels_sha256`, `folds_sha256`, inner-fold selections
- `eval/summary_metrics.csv` — repeat-averaged `recall@30%`, `precision@30%`, `PR-AUC`, `ROC-AUC`, calibration
- `eval/bootstrap_cis.csv` — 2,000-group block-bootstrap 95% CIs and `n_skipped_single_class`
- `eval/paired_comparisons.csv` — paired differences (`M0 vs B1cov` if present)
- `eval/subgroup_metrics.csv` — site / survey-period stratified summaries
- `eval/evaluation_summary.json` — provenance notice + `M4 vs M2` non-inferiority result (if both present)

### What to Post to the Team (Gate 2)
Post **summary tables and metadata only** (`eval/summary_metrics.csv`, `eval/bootstrap_cis.csv`, `eval/paired_comparisons.csv`, `eval/subgroup_metrics.csv`, `eval/evaluation_summary.json`, and checksums/commit from `run_metadata.json`). **Never post `predictions.csv`, `effective_labels.csv`, or any per-tree values.**

---

## 4. Expected Behaviour

- **Global shuffle (`--shuffle global`):** Every model should land near `ROC-AUC ≈ 0.50` and `recall@30% ≈ 0.30` (within the Gate 2 pass band agreed in `docs/analysis_plan_v1.md`). Any model substantially above `0.50` under global shuffle indicates a bug or leak that must be diagnosed before Gate 2 passes.
- **Within-group shuffle (`--shuffle within_group`):** Group decay rates stay unchanged; covariates/cues that correlate with site or survey month may remain above `0.50` without indicating code leakage.
- **Fail-closed guards:** Any banned column (`site_id`, `survey_date`, `severity`, `felled`, `compromised_pct`, `label_source`, etc.) or `Po` mask path causes immediate exit before any fold trains.
