# Real-Data Stream Handoff (Tanish, T1–T11)

**Branch:** `data/hrdina-ingest-reconciled` (based on `main` `5490f22`, retaining `ce5cc80` and `1c37574` provenance; no raw/private data in Git).

## 1. Aggregate Data Summary & Verification (`hrdina_tree_labels_v3.csv`)

- **Labels SHA-256:** `c192a5f2332659e5de7addfa487f6022ea6557375358c9a39234b9aecf090e2f` (verified).
- **Row counts (280 sheet trees):** 279 labelled (`123` protocol, `12` stored-image, `144` picture) and `1` uncertain; **87** at `>= 30 %` (`31 %`).
- **Photo availability (`Pred` before chalk marking):** `275` sheet trees have `Pred` photos (`274` labelled, `86` at `>= 30 %`; `1` uncertain tree has `Pred` photos). `5` sheet trees have `0` `Pred` photos (`TomographLevels == excluded` & `StemShape == excluded`, all `5` carry protocol labels). `6` additional sheet trees with `Pred` photos have `StemShape == excluded` (all `6` carry protocol labels).
- **Reconciliation of 25/26 vs 24/25 report-vs-picture comparison:**
  - Across all **26** Mašťov trees with both a Word report and a 3D tomogram picture, **25/26** agree at the `30 %` tree-maximum cutoff and tree-max MAE is **1.6 pp** (`1.5923 pp`; the 1 disagreement is `28.0 %` vs `31.7 %`).
  - On an exact **scan-height** join, 1 of the 26 trees had unparsed `.f3d` heights (`height_cm = NaN` due to `<Y>` preceding `<X>` inside `<Plane_Center>` in `arborsonic.py`, now fixed), leaving **25** height-matched trees (**49** matched heights; **24/25** tree agreement and **1.5 pp** per-height MAE, or **0.75 pp** across the 48 heights excluding 1 `odd_shape` outlier).
- **Device-output disclaimer:** ArborSonic 3D defect area % is a device-computed tomogram value, not verified physical cross-section truth, disease diagnosis, true safety, or actual mechanical failure.

## 2. Private Step 0 Tables (`context.csv`, `groups.csv`, `labels.csv`)

Generated via `scripts/19_build_step0_tables.py` into two separate private work folders (outside Git):
1. `Tree_Decay_data/work/step0_all_sheet/`: **280** trees (`279` labelled, `87` decayed, `1` uncertain), **33** groups, `0` missing `dbh_cm`, `1` missing `height_m`.
2. `Tree_Decay_data/work/step0_with_pred/`: **275** trees (`274` labelled, `86` decayed, `1` uncertain), **33** groups (`0` groups lost), `0` missing `dbh_cm`, `1` missing `height_m`.

- **Scan-derived DBH caveat:** `dbh_cm` is derived from `02-Tomography/01-Improved` `.f3d` geometry (`circumference / pi`) at the layer closest to `130 cm` (`150 cm` for 254/280 trees, `100 cm` for 10, `50–135 cm` for 16; `255` `Irregular` polygon perimeter, `25` `Circle` circumference), NOT a field-tape DBH at 1.30 m.
- **Spatial group caveat:** The **33** groups (`lanovy-park`: 7 circuits, `Mastov`: 24 survey dates, `Karlovy-Vary`: 1, `Hory`: 1; group sizes `1..23`) have 0 source-mapping mismatches, but Mašťov's 24 date groups are survey-date proxies along the walking route rather than GPS-verified independent spatial blocks.
- **Leakage check:** `validate_context`, `validate_groups`, `validate_labels`, and `check_no_banned_inputs` pass; `context.csv` and `groups.csv` share only `tree_id` and `data_provenance`.

## 3. Ready vs Blocked for Teammates

- **For Saee (S1, S2, S6):** `data/hrdina-ingest-reconciled` is sanitized and ready for PR review (S1) once pushed by Tanish; aggregate counts above can populate S6/S7 placeholders, noting T5/Stage 1 dataset build is still blocked; S2 can test `splits` against `groups.csv` schema (`33` groups, min size `1`, max size `23`).
- **For Avani (Step 0 review, V1–V6):** See `docs/reviews/step0_tanish_review.md` for defects D1–D6 (notably `y_30`/`defect_max_pct` missing from `BANNED_INPUT_COLUMNS`, `17_outlines_to_masks.py` pre-validation PNG writes, empty-table acceptance, and `:` vs `_` ID regex).
- **For Aashka (K1–K8):** `context.csv` has `genus`, `leaf_type` (`broadleaf`/`conifer`), `height_m` (1 missing), and scan-derived `dbh_cm` (`0` missing). No thermal features (`park_rgb_v1`).
- **Blocked tasks (T3, T4, T5, T11):** Google Drive RGB photos (`My Drive/Tree_Decay_data/hrdina_AiDecayData/01-Photo-iPhone12Pro`) and `ultralytics` are not accessible in this local workspace. Next action: run `scripts/14_detect_backpack.py` on 3 trees in Colab/Drive, visually inspect the photo grid, complete T3–T5 and T11, then re-run `scripts/01_validate_dataset.py`.
