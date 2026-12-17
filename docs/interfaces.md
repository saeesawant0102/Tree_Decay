# Interfaces: shared file formats and the model interface (Step 0)

> **Version** `1.0.0` (`treescreen.interfaces.INTERFACES_VERSION`). **Status:** in review (Step 0 pull request). Saee reviews §2.3–§2.4, §2.8 and the fake files; Aashka reviews §3; Tanish reviews §2.1–§2.2, §2.5 and `docs/annotation_guide.md`.
>
> **Why this file exists.** Every stream reads and writes the same files, so nobody waits for someone else's real output. Each format below has a validator in `src/treescreen/interfaces/formats.py` and a fake example in [`tests/fixtures/step0/`](../tests/fixtures/step0/).
>
> **Extends** [`dataset_schema.md`](dataset_schema.md) (Phase 1 dataset: `trees.csv`, `views.csv`, `tomography.csv`) and [`anomaly_interface.md`](anomaly_interface.md) (detectors and percentiles). Those stay valid. The formats here sit on top of them for the real-data study in [CR-3](decisions/CR-3-real-data-rescope.md) (on branch `data/hrdina-ingest`).

## 1. General rules

| Rule | Detail |
|---|---|
| Where files live | Real files only in Tanish's Drive. Fake files in `tests/fixtures/step0/`. **No real photos, labels, tree IDs or per-tree values in Git.** |
| Bundle | One folder holding the files of §2 with the layout below. `treescreen.interfaces.load_bundle(path)` reads and validates it all. |
| IDs | `tree_id` and `view_id` as in the Phase 1 dataset (`view_id = <tree_id>_<session_id>_s<slot>`). Letters, digits, `_`, `.`, `-` only. Fake IDs are `FAKE001`…; never put real IDs in fixtures. |
| CSV | UTF-8, comma, header row, LF line endings (`formats.write_csv`), empty cell = missing. |
| Parquet | For wide numeric tables (features, embeddings). |
| `data_provenance` | `real` or `synthetic` in every table; one value per bundle. |
| Validation | Every writer validates before writing; every reader validates after reading. Errors list every problem. |

```text
<bundle>/
├── context.csv            §2.1  model input
├── groups.csv             §2.2  validation groups (never a model input)
├── labels.csv             §2.3  reference labels (never a model input)
├── folds.csv              §2.4  nested grouped folds
├── masks.csv              §2.5  index of trunk-mask PNGs
├── annotations/masks/<tree_id>/<view_id>_trunk.png   manual outlines (Tanish, T11)
├── interim/masks/<backend>/<tree_id>/<view_id>_trunk.png   automatic masks (Avani, V1)
├── features/features_views.parquet, features_trees.parquet, feature_manifest.json   §2.6
├── embeddings/embeddings.parquet, embedding_manifest.json   §2.7
└── predictions.csv        §2.8  written by the runner
```

## 2. File formats

### 2.1 `context.csv` — tree covariates (model input; built by Tanish, T7)

One row per tree in the study. These are the only tree-level inputs a model may use (B1-cov uses exactly these).

| Column | Type | Rule |
|---|---|---|
| `tree_id` | str | unique |
| `genus` | str | botanical genus, e.g. `Picea` |
| `leaf_type` | str | `broadleaf` or `conifer` |
| `height_m` | float | ≥ 0; empty if unknown |
| `dbh_cm` | float | ≥ 0; from scan circumference ÷ π (the only scan-derived input allowed, CR-3 §6.3); empty if unknown |
| `data_provenance` | str | `real` / `synthetic` |

Missing `height_m` or `dbh_cm` is allowed. A model that needs a value fills it **inside `fit` from training trees only**.

### 2.2 `groups.csv` — validation groups (built by Tanish, T8)

| Column | Type | Rule |
|---|---|---|
| `tree_id` | str | unique; same trees as `context.csv` |
| `group_id` | str | validation block: rope-park circuit, Mašťov survey date, Karlovy Vary or Hory (33 groups, CR-3 §6.1) |
| `site_id` | str | locality, for leave-one-site-out (RQ4); a group lies in exactly one site |
| `data_provenance` | str | |

Group and site are **never model inputs** (banned list, §4).

### 2.3 `labels.csv` — reference labels (built by Tanish from `hrdina_tree_labels_v3.csv`)

| Column | Type | Rule |
|---|---|---|
| `tree_id` | str | unique; same trees as `context.csv` |
| `label_status` | str | `labelled` or `uncertain` |
| `decayed` | int | 1 = ArborSonic defect area ≥ `threshold_pct` at any scanned height, else 0; **empty iff `uncertain`** |
| `threshold_pct` | float | 30 for the primary analysis; one value per file (sensitivity runs use other files) |
| `data_provenance` | str | |

Only the runner reads this file. Models receive labels of training trees only (§3).

### 2.4 `folds.csv` — nested grouped folds (made by Saee's code, S2)

Long format: one row per **(repeat, outer fold, tree)**. Only `labelled` trees appear.

| Column | Type | Rule |
|---|---|---|
| `repeat` | int | 0…R−1 (plan: R = 5) |
| `outer_fold` | int | 0…K−1 (plan: K = 5) |
| `tree_id` | str | |
| `split` | str | `train` or `test` |
| `inner_fold` | int | 0…J−1 for train rows (plan: J = 4), −1 for test rows |
| `group_id` | str | copy of `groups.csv`, so the file can be checked alone |
| `seed` | int | seed that made this repeat (one per repeat) |

Rules checked by `validate_folds`: in each repeat every tree is a test tree in exactly one outer fold; each outer fold lists every tree once; a group is never split between train and test, nor across inner folds; at least two inner folds; `group_id` matches `groups.csv`; no `uncertain` tree.

### 2.5 Trunk masks and `masks.csv`

Mask file: single-channel 8-bit PNG, 0 = background, 255 = trunk, **same height × width as the photo** returned by `TreeDataset.load_rgb` (EXIF-corrected). Manual outlines go to `annotations/masks/<tree_id>/<view_id>_trunk.png` (visible defects optionally to `<view_id>_cue.png`). That is the layout Phase 2's `ManualMaskSegmenter` and IoU scoring already read. Automatic masks go to `interim/masks/<backend>/<tree_id>/<view_id>_trunk.png`.

`masks.csv` lists them:

| Column | Type | Rule |
|---|---|---|
| `tree_id`, `view_id` | str | |
| `source` | str | `manual:<annotator>` or `auto:<backend>`; key is (`view_id`, `source`) |
| `mask_path` | str | relative POSIX path inside the bundle, `.png` |
| `height`, `width` | int | must equal the PNG size |
| `data_provenance` | str | |

Helpers: `treescreen.interfaces.masks` (`read_mask`, `write_mask`, `labelme_to_masks`); `scripts/17_outlines_to_masks.py` converts LabelMe outlines (see `annotation_guide.md`).

### 2.6 Feature tables (Avani, V3; generalises Phase 2 Contract C2)

`features/feature_manifest.json` names the **cue set**. The cue columns follow it:

| Cue set | Cues (in order) | Use |
|---|---|---|
| `park_rgb_v1` (default) | `a`, `beta`, `lambda`, `omega` | real-data study (CR-3 §4.3) |
| `mumbai_v1` | `a`, `s`, `lambda`, `tau` | original design (Phase 2 tables) |

`features_views.parquet`: one row per tree × view slot (all 6 slots).

| Column | Type | Rule |
|---|---|---|
| `tree_id`, `view_id` | str | key (`tree_id`, `view_slot`) |
| `view_slot` | int | 0…5 |
| `azimuth_deg` | float | [0, 360) |
| `mask` | bool | view usable |
| `cue_<c>` for each cue | float | empty (NaN) if invalid |
| `q_<c>` for each cue | float | [0, 1], 1 = best; 0 wherever the cue is NaN |
| `data_provenance` | str | |

Rules: `mask = False` ⇒ every cue NaN and every q = 0; NaN cue ⇒ q = 0; every tree has exactly slots 0–5. Extra columns are not allowed, so trunk boxes and other extras go in other files.

Written for the real-data study by `scripts/03_extract_features.py --config configs/features_park.yaml` (`treescreen.features.park`, definitions in `feature_spec.md` §10).

`features_trees.parquet`: `tree_id`, `lean_tx`, `lean_ty` (NaN unless `lean_valid`), `lean_valid` (bool), `n_usable_views` (0–6), `data_provenance`.

Manifest keys: `interfaces_version`, `cue_set`, `cue_order` (must equal the cue set), `data_provenance`, `segmentation_backend`.

### 2.7 Embeddings (Avani, V5)

`embeddings/embeddings.parquet`: one row per **usable view**. Columns `tree_id`, `view_id`, `view_slot`, then `emb_000` … `emb_{D−1}` (float32, finite), then `data_provenance`. `embedding_manifest.json` keys: `interfaces_version`, `model_name` (e.g. `dinov2_vits14`), `weights`, `dim` (= D), `crop_rule`, `data_provenance`. A model averages or attends over a tree's rows itself; trees with no usable view have no rows. Written by `scripts/22_extract_embeddings.py` (`treescreen.features.embeddings`: masked square trunk crops, frozen DINOv2, cached per view).

### 2.8 `predictions.csv` — out-of-fold scores (written by the runner, S3)

| Column | Type | Rule |
|---|---|---|
| `run_id` | str | one per run (commit + config + checksums are logged in the run log, not here) |
| `model_id` | str | e.g. `B1cov`, `M0`, `M2`, `M4` |
| `repeat`, `outer_fold` | int | must match `folds.csv` |
| `tree_id` | str | key (`run_id`, `model_id`, `repeat`, `tree_id`) |
| `score` | float | finite; **higher = more likely decayed** |

For each (run, model, repeat), the rows must be exactly the test trees of `folds.csv`. The file holds **no labels**. Evaluation (S4) joins `labels.csv` itself. Real predictions are per-tree values: they stay in Drive.

## 3. Model interface (Step 0.2)

A model is fitted on the training trees of one fold and returns one score per test tree.

```python
from treescreen.interfaces import TrainData, TestData, TreeModel, build_fold, run_local_cv

class MyModel:                      # satisfies the TreeModel protocol
    model_id = "M0"
    def fit(self, train: TrainData) -> "MyModel": ...
    def score(self, test: TestData) -> pd.Series: ...   # index = test.tree_ids, finite, higher = more likely decayed
```

| `TrainData` field | Content |
|---|---|
| `tree_ids` | training trees of this outer fold |
| `y` | `decayed` (0/1) of training trees, indexed by `tree_id` |
| `inner_folds` | inner fold (0…J−1) of each training tree: **all tuning, calibration and early stopping use these** |
| `groups` | `group_id` of each training tree, only for custom grouped inner splits: **never a feature** |
| `context` | `context.csv` rows (indexed by `tree_id`) |
| `feature_views`, `feature_trees`, `embeddings` | rows of these trees, or `None` if the bundle has no such file |
| `cue_order`, `repeat`, `outer_fold`, `seed` | cue order from the feature manifest; fold identity; seed to use |

`TestData` has `tree_ids`, `context`, `feature_views`, `feature_trees`, `embeddings`, `cue_order`, and **no labels and no groups**.

Rules:

1. **A fresh model per fold.** Runners take a factory (`Callable[[], TreeModel]`, usually the class itself) and call it once per outer fold.
2. **Everything is learned inside `fit` from training trees:** scaling, imputation, detector fitting (sound training trees only, as in `anomaly_interface.md`), gates, hyperparameters (inner folds only, equal budgets across models, CR-3 §7.5).
3. `score` must not refit or look at other trees. Its output is checked by `check_scores` (a Series covering exactly the test trees, finite, no duplicates).
4. Use `train.seed` for all randomness, so runs repeat exactly.
5. `build_fold` re-checks that no input table holds a banned column (§4).

`run_local_cv(factory, bundle, run_id=...)` loops over every repeat and outer fold and returns a valid `predictions.csv` table. It is enough for development until Saee's runner (S3) is merged. `RandomScoreModel` is a reference model (seeded random scores, expected AUC ≈ 0.5) for dry runs. Baseline B3 (`treescreen.baselines.B3EmbeddingCovariates`: tree-mean embedding + covariates, PCA + logistic regression, C tuned on inner folds) is a full example of a model written to this interface.

## 4. Banned model inputs (CR-3 §6.3, enforced in code)

`formats.BANNED_INPUT_COLUMNS`: column names that make a model-input table (context, features, embeddings) invalid, compared case-insensitively. They are labels and label derivatives (`decayed`, `label`, `compromised_pct`, `label_source`, `tof_*`, `layers_height_m_pct`), the author's tomogram readings (`severity`, `decay*`, `felled`/`felling*`, `tomograph_levels`, `stem_shape`), and group variables (`group_id`, `site_id`, `site`, `locality`, `circuit`, `street_block_id`, `ward_id`, `survey_date`, `capture_date`, `date`). Photos taken after chalk marking (`Po`) are excluded upstream by the Phase 1 ingestion (only `Pred` photos are used). `check_no_banned_inputs(df)` fails closed.

## 5. Fake files (Step 0.5)

`tests/fixtures/step0/` holds every format above with 24 invented trees (`FAKE001`–`FAKE024`), 2 sites, 8 groups, 2 repeats × 4 outer × 2 inner folds, 6 views per tree, 8-d embeddings, 18 tiny masks (manual + automatic for 9 views) and predictions from `RandomScoreModel`. Edge cases are built in: `FAKE024` is `uncertain` (not in folds), `FAKE007` has no DBH, `FAKE005` has an invalid lean fit, and some views are masked. A weak signal is injected on purpose so model code can be smoke-tested. **It means nothing about real trees.**

Regenerate with `python scripts/18_make_fake_files.py --out <empty folder>`. A test checks that the committed copy matches the generator exactly.

## 6. Changing a format

A format change is a pull request that updates this file, `formats.py`, the fake files and the tests together, bumps `INTERFACES_VERSION`, and is reviewed by every person who reads the format (§ header). After Gate 1 it is also a logged decision (MASTER §36).
