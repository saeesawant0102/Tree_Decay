# B1/B2 baseline handoff

**Status:** implemented and tested on synthetic data; fixed defaults, no nested tuning, calibration or real-data validation. B1 is logistic regression with weighted training-fold standardisation. B2 is the equal average of histogram gradient boosting and random forest positive-class probabilities. These are provisional DR-57 choices; they are not evidence of clinical or field performance.

For each tree, median `(a, s, lambda, tau)` is calculated over views where `mask` is true and all four cues are finite, then joined with explicitly selected numeric tree-level covariates. Trees missing a complete view or any requested covariate are excluded and reported; there is no imputation. Categorical covariates need a fold-fitted encoding procedure in Phase 4; select and document all covariates before evaluating. Neither the model nor the results should be described as including all covariates if they are not supplied.

`run_baseline_fold` requires disjoint training/test tree IDs **and** disjoint street blocks. For `lowo`, it additionally requires exactly one test ward and disjoint train/test wards. Only training rows with tomography, an explicitly accepted quality flag, `ambiguous_flag == False`, valid percent and valid sampling probability can train the models; weight is `1 / sampling_probability`. Unlabelled or ambiguous training trees are excluded. Model fitting and weighted standardisation use training rows only; test labels are not read for fitting. Both classes must occur in eligible training rows. Predictions are returned for test rows only; missing features are reported. For inner CV, invoke this function again on each inner split: do not fit or impute globally.

Run one existing C1 fold with validated C2 features:

```powershell
python scripts/06_run_baselines.py --features-dir <processed-dir> --tomography <tomography.csv> --splits <splits.json> --split-kind block5 --fold 0 --accept-quality <explicit-flag> --covariate dbh_cm --provenance synthetic --out <new-empty-output-dir>
```

Repeat `--covariate` and `--accept-quality` as needed. Quality flags must come from the actual data protocol; unknown, missing or ambiguous tomography is not interpreted as sound. This command refuses a nonempty output directory. It writes `baseline_predictions.csv` for held-out trees only and a manifest recording used and omitted trees, feature order, threshold, seed, accepted quality flags, provenance and input hashes. Synthetic outputs are stamped `SYNTHETIC DATA — NOT A SCIENTIFIC RESULT`. Real outputs are inspection prioritisation only, never a safety certification.

The fixed estimator defaults are not a fair model comparison on their own. Phase 4 must fit every transform within each nested training fold, specify equal search budgets, calibrate using appropriate held-out blocks, and perform held-out evaluation with the project metrics and sampling design. No real-data results, calibrated probabilities or quantum advantage are claimed here.
