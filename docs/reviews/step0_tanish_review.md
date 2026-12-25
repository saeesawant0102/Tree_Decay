# Step 0 Review — Tanish's Data Stream (`docs/interfaces.md` & `docs/annotation_guide.md`)

**Reviewer:** Tanish (T1–T11 real-data stream)
**Reviewed base:** `main` at `5490f22a1d3b6ba7770e5461a6cd8d86ad449fd4` (PR #3)
**Synthetic verification:** `tests/data/test_hrdina_validation_and_step0.py`, `tests/interfaces/`

---

## 1. Summary of Contract Alignment

- **No thermal images:** Confirmed. `park_rgb_v1 = ("a", "beta", "lambda", "omega")` in `src/treescreen/interfaces/formats.py` removes thermal `tau` and sealed-pit `s`, matching AiDecayData (RGB + ArborSonic 3D tomography only, no thermal data).
- **Context columns (`context.csv`, §2.1):** `tree_id`, `genus`, `leaf_type` (`broadleaf` | `conifer`), `height_m`, `dbh_cm`, `data_provenance`. All `Trees-info.xlsx` `TreeType` values (`broadleaved`, `coniferous`) map cleanly; 1 of 280 sheet trees has missing `height_m` (allowed by `nullable=True`).
- **View IDs (`view_id = <tree_id>_<session_id>_s<slot>`, §1):** Matches `hrdina.py` (`<tid>_YYYY-MM-DD_s<0..5>`) and passes `_ID` regex (`^[A-Za-z0-9][A-Za-z0-9_.\-]*$`).
- **EXIF orientation & masks (§2.5, `annotation_guide.md`):** `TreeDataset.load_rgb` (`preprocess.py`) and `scripts/17_outlines_to_masks.py` (`_photo_size`) both apply `ImageOps.exif_transpose`, so mask dimensions match EXIF-corrected images when photos exist under `raw/rgb/<tree_id>/<session>/<view_id>.*`.

---

## 2. Methodological Caveats (Must Be Preserved in Downstream Docs & Analysis)

1. **`dbh_cm` is scan-derived, not a standard field-tape DBH:**
   - In AiDecayData, `dbh_cm` is derived from ArborSonic `.f3d` (`01-Improved`) sensor geometry (`circumference / pi`), NOT a field tape measurement at 1.30 m.
   - Across the 280 sheet trees, the scan layer closest to 130 cm is **150 cm** for 250 trees, **100 cm** for 10 trees, and **50–135 cm** for 20 trees (after fixing `<Plane_Center>` `<Y>`-before-`<X>` parsing in `arborsonic.py`).
   - 255 of 280 trees use `Irregular` 10-sensor polygon perimeter rather than `Circle` circumference (median `perim_improved / circle_original = 0.969`, with 18 outlier layers `<0.90` or `>1.05` caused by irregular stems or mistyped sensor distances). Do not treat `dbh_cm` as a low-cost, readily available field covariate without noting this provenance.
2. **Site/date `group_id` is NOT a demonstrated independent spatial block:**
   - Mašťov's 24 `group_id` values (`Mastov:<ddmmyy>`) are survey-date proxies along the walking route; no GPS coordinates exist in AiDecayData to demonstrate spatial separation between survey dates.
   - `Karlovy-Vary` (10 trees) and `Hory` (3 trees) are single site-level groups, and group sizes range from 1 to 23 trees.
3. **Device output is not physical ground truth:**
   - ArborSonic 3D defect area % (and subjective 0–3 severity) is a device-computed tomogram output, not verified cross-section rot, disease diagnosis, true structural safety, or actual mechanical failure.

---

## 3. Defects Identified in Step 0 Code & Specs (Verified on Synthetic Cases)

| # | Location | Defect | Evidence / Impact |
|---|---|---|---|
| D1 | `src/treescreen/interfaces/formats.py` (`BANNED_INPUT_COLUMNS`) | Missing Phase 1 / v3 label & metadata column names: `y_30`, `y_20`, `y_40`, `y20`, `y40`, `defect_max_pct`, `picture_max_pct`, `picture_flags`, `tomography_date`, `species_group`, `sampling_probability`, `sampling_stratum`. | `check_no_banned_inputs` and `validate_table(..., model_input=True)` currently accept a model-input table containing e.g. `y_30` or `defect_max_pct`. |
| D2 | `scripts/17_outlines_to_masks.py` (lines 65–104) | (a) `_photo_size` returns `None` when `raw/rgb/<tree_id>/*/<view_id>.*` is absent, silently skipping size/EXIF verification. (b) `write_mask` writes PNGs *before* `validate_masks_index` runs (line 98), leaving orphan mask files on disk if index validation fails (contradicts `docs/annotation_guide.md` §6). (c) If all outline files fail and `masks.csv` does not yet exist, an empty `masks.csv` is written. | Verified synthetically: invalid `tree_id` characters or all-failing batch still writes PNGs or an empty `masks.csv`. |
| D3 | `src/treescreen/interfaces/formats.py` (`validate_table`, `validate_masks_index`) | (a) Empty (0-row) DataFrames pass `validate_context`, `validate_groups`, `validate_labels`, `validate_folds`, `validate_feature_views`, and `validate_masks_index`. (b) `validate_masks_index` does not verify `view_id.startswith(f"{tree_id}_")` (only `17_outlines_to_masks.py` checks it). | Verified synthetically: `validate_context(empty)` and mismatched `tree_id`/`view_id` in `masks.csv` return `[]`. |
| D4 | `src/treescreen/interfaces/formats.py` (`read_csv`, line 607) | `pd.to_numeric(..., errors="coerce").astype("Int64")` converts non-numeric garbage (e.g. `"abc"`) into `pd.NA`. For nullable `int` columns (`decayed` when `label_status == "uncertain"`), `"abc"` silently becomes valid null on round-trip. | Verified synthetically: `"abc"` in `decayed` on an `uncertain` row passes `read_csv` + `validate_labels`. |
| D5 | `docs/annotation_guide.md` §2 vs `scripts/17_outlines_to_masks.py` | Annotation guide requires view slots `0, 2, 4` (with fallback `1, 3, 5` noted), and `LabelMe` opened on `raw/rgb/...`; converter does not check slot rules or record fallback notes. | Procedural gap; requires annotator discipline until automated slot checking is added. |
| D6 | `src/treescreen/interfaces/formats.py` (`_ID`) vs `src/treescreen/data/hrdina.py` (`street_block_id`) | Step 0 `_ID` permits only `[A-Za-z0-9_.-]`, whereas `hrdina.py`'s Phase 1 `build_dataset` writes colons in `street_block_id` (`lanovy-park:Tomograf-...`, `Mastov:<ddmmyy>`). | `validate_groups` rejected colon-delimited `group_id`s until `build_step0_tables` switched to underscores (`lanovy-park_Tomograf-...`, `Mastov_<ddmmyy>`). |
