# Dataset Schema (`0.1.0-provisional`)

> **Status:** PROVISIONAL (`DR-36`). Real-data acquisition and placement are **PENDING REAL-DATA CONFIRMATION**.
> Empty skeleton directories are intentional scaffolding, never acquired data.

---

## 1. Directory Layout (`$TREESCREEN_DATA_ROOT`)

```text
$TREESCREEN_DATA_ROOT/
├── manifest.yaml
├── raw/
│   ├── rgb/<tree_id>/<session_id>/<view_id>.<ext>
│   ├── thermal/<tree_id>/<session_id>/<view_id>_am.<ext>
│   │                               └── <view_id>_pm.<ext>
│   └── tomography/                  # RESERVED EMPTY DIRECTORY — not part of schema 0.1.0-provisional (pending DR-34)
├── metadata/
│   ├── trees.csv
│   ├── views.csv
│   ├── tomography.csv
│   ├── [inspection_ratings.csv]     # OPTIONAL — genuine ratings only (DR-39); never created in empty skeleton
│   ├── [followup_events.csv]        # OPTIONAL — exploratory failure follow-up (DR-67)
│   └── checksums.sha256
├── annotations/
├── interim/
├── processed/                       # Phase 2 Parquet outputs (not populated in Phase 1)
└── splits/
    └── splits_<schema>_<seed>.json  # Single JSON containing block5 + lowo + metadata
```

**Note on `raw/tomography/`:** Created in the empty skeleton solely as a reserved empty directory. It is **not part of schema `0.1.0-provisional`** (format pending **DR-34**). Phase 1 validators and loaders neither require nor read it. Any future schema column referencing raw tomography files is drafted in [`CR-1-tomography-raw-path.md`](decisions/CR-1-tomography-raw-path.md) (DRAFT, not approved).

**Empty skeleton `manifest.yaml`:** Uses `dataset_status: EMPTY_PENDING_REAL_DATA` and `data_provenance: null` (never `"real"` or `"synthetic"` when empty).

---

## 2. Labelled vs. Unlabelled Trees (`DR-28`, `L7`)

1. **Labelled trees:** Trees with a valid matched row in `tomography.csv`.
   - Derived labels: `y_30 = int(compromised_pct >= 30.0)` (inclusive boundary), `y_20 = int(compromised_pct >= 20.0)`, `y_40 = int(compromised_pct >= 40.0)`.
   - Sample weight: `weight = 1 / sampling_probability` (`p_i` in `(0, 1]`, preserved from `tomography.csv` and never re-estimated).
   - **Supervised eligibility (`eligible_supervised`, PROVISIONAL — Person 1 approved, lead approval pending):** valid `tomography.csv` row, valid derived `y_30`/`y_20`/`y_40`, `sampling_probability` in `(0, 1]`, and non-null `street_block_id` and `ward_id`. `ambiguous_flag` and `quality_flag` are exposed for downstream filtering (`DR-47`), not excluded in Phase 1.
2. **Unlabelled trees:** Trees in `trees.csv` with **no** row in `tomography.csv`.
   - Tomography fields remain genuinely absent (`NaN` / `pd.NA`), never sentinel values.
   - Never treated as sound, never assigned `y_30`/`y_20`/`y_40` or `sampling_probability`, never placed in `train_tree_ids` / `test_tree_ids`, and never used for supervised training or sound-view anomaly fitting.
   - Still loaded, validated, and preprocessed like any other tree.

---

## 3. Table Schemas (`src/treescreen/data/schema.py`)

### 3.1 `trees.csv` (Primary Key: `tree_id`)

| Column | Dtype | Nullable | Notes / Pending DR |
|---|---|---|---|
| `tree_id` | string | no | Unique key |
| `species`, `species_group` | string | yes | `species_group` used for strata/robustness |
| `dbh_cm`, `height_m`, `crown_size_m` | float64 | yes | `crown_size_m` definition pending (`DR-36`) |
| `pit_length_m`, `pit_width_m` | float64 | yes | Pit dimensions |
| `excavation_history`, `pruning_history`, `wind_exposure` | string | yes | Coding pending (`DR-36`) |
| `site_type` | string | yes | |
| `street_block_id`, `ward_id` | string | yes (no for supervised) | Definitions pending (`DR-35`) |
| `latitude`, `longitude` | float64 | yes | Private; never committed to Git or split files |
| `severe_visible_defect_flag` | boolean | yes | Drives arborist override (`DR-13`) |
| `data_provenance` | string | no | `real` or `synthetic` (never mixed) |
| `schema_version` | string | no | `"0.1.0-provisional"` |

### 3.2 `views.csv` (Primary Key: `view_id`, Unique: `(tree_id, session_id, view_slot)`)

- `view_id = <tree_id>_<session_id>_s<slot>`
- `azimuth_deg` in `[0, 360)` (geographic north = `0`, clockwise).
- `view_slot` in `0..V_MAX-1` (`V_MAX = 6` default).
- `view_available=True` requires `rgb_path` non-null, relative, inside data root, and readable.
- `thermal_am_path` / `thermal_pm_path` are nullable; if non-null, they must exist inside data root and be readable.
- `view_available=False` requires no image files.
- Pending fields: `thermal_is_radiometric`, `camera_model_rgb`, `camera_model_thermal` (`DR-32`); `thermal_ref_description`, `thermal_ref_value` (`DR-33`); `is_primary_session` (`DR-37`).

### 3.3 `tomography.csv` (Primary Key: `tree_id`)

- `compromised_pct` in `[0, 100]`, non-null.
- `y_30`, `y_20`, `y_40` (`Int8`, non-null): derived and validated against `compromised_pct`.
- `sampling_probability` in `(0, 1]`, non-null.
- Pending fields: `tomography_device`, `tomography_method` (`DR-34`).

### 3.4 Optional Tables

- `inspection_ratings.csv` (`DR-39`): genuine existing ratings only.
- `followup_events.csv` (`DR-67`): exploratory post-monsoon events and censoring.

---

## 4. Split Construction (`DR-70`, PROVISIONAL)

- **Method:** Deterministic greedy stratified group k-fold balancing positive (`y_30 == 1`) count and total tree count across groups (`street_block_id` for `block5`, `ward_id` for `lowo`), with seeded shuffle tie-breaking.
- **Limits:** With few positives or uneven block sizes, positive balance across folds is best-effort. Per-fold positive and tree counts are recorded in `splits/splits_<schema>_<seed>.json`.
- **Requirements:** `block5` requires ≥ 5 eligible blocks; `lowo` requires ≥ 2 eligible wards; `inner_splits` defaults to `min(4, n_train_blocks)` and requires ≥ 2 training blocks.
- **Output:** Single JSON `splits/splits_<schema>_<seed>.json` containing `block5`, `lowo`, metadata, per-fold counts, `eligible_supervised`, `unlabelled_tree_ids`, `ineligible_tree_ids`, `sampling_probabilities`, and `data_root_fingerprint` (no coordinates or private data).
