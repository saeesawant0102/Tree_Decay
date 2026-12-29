# Tanish model development — synthetic only

The new code is a development starting point for K1, K3 and K5. It is not a completed
registered analysis, has not been evaluated on real trees, and has not passed the
integration gates. No real data or tree IDs belong in this repository.

* `Stage1Baseline` implements `B1cov`, `B1` and `B2` on the Step 0 fold interface.
  It uses the four approved covariates and, for B1/B2, medians of valid cue views.
  Numeric imputation, scaling and categorical encoding are fitted on the training fold;
  unseen categories are ignored. Estimator settings are fixed, not the final equal-budget
  nested search or calibration. `make_baseline_spec` accepts explicit candidate settings
  for Saee's nested runner; it does not choose an analysis grid or approve a budget. A
  training fold without both classes fails.
  Synthetic tests exercise each of B1cov, B1 and B2 through the nested runner with
  two explicit candidates; this does not validate the eventual choice of candidates.
* `fit_sound_detector` fits the existing three detector implementations and a percentile
  reference using disjoint sets of sound training trees. It is preparation for the gate,
  not an M1–M3 implementation; K4 depends on Saee's M0 interface. Its tree-level held-out
  calibration procedure is a development choice that must be checked against the agreed
  analysis plan before real use.
  `score_detector_views` scores only requested trees, marks incomplete cue vectors unusable,
  preserves NaN scores for those views, and rejects a cue order different from fitting.
  Synthetic tests exercise its output through
  the existing M1 gate; it is not an implementation of the missing M0 model.
* `grouped_shortcut_probe` produces group-held-out predictions of a supplied site or
  survey-period target from explicit `cue_*` or `emb_*` features. It does not choose a
  success threshold, solve class/group confounding, or authorize a real-data run.
  `scripts/28_shortcut_probe.py` aggregates valid views and writes aggregate-only reports;
  the input metadata must cover exactly the same trees as the usable image features.
* `scripts/27_stage1_plan_counts.py` can calculate P-G01 and parts of P-C01 from matching
  private v3 view, Step 0 and label-source tables. It validates the expected usable count
  and label agreement and outputs aggregates only. It does not calculate survey-period or
  sensitivity counts; a separate private audit is needed. Review disclosure risk of small
  categories before sharing. Never commit the private input files.
* `scripts/29_audit_flagged_slices.py` checks whether excluding thin/odd picture slices
  changes 30% labels, including possible rounding ambiguity. It prints aggregates, not IDs.
  Its output is not independent ground truth or a test of segmentation accuracy.

## Analysis-plan handoff

The private aggregate report contains populated-group, label-source, genus, leaf-type,
and sensitivity counts. The capture-month breakdown is only a proposed proxy for survey
period, and missing scan-height handling remains unresolved. The Drive aggregate JSON
predates the separate exact flagged-slice audit; consult the private report for that
audit rather than interpreting its conservative alternative as the planned rule.

The draft analysis plan's Word report-only sensitivity filter has been corrected from
`label_source == "report"` to `label_source == "protocol"`, matching the dataset
builder's `protocol_labels` for Word `.docx` reports (see `src/treescreen/data/protocols.py`).
On the v3 source table, the former filter would not select the intended records. This is
a source-name correction, not a change to the study rule; verify the input table before
running and have the team review the plan before registration.

The proposed bearing sensitivity also remains unapproved and blocked by the feature-table
contract, which currently rejects missing azimuths. Changing that contract or performing
the sensitivity run requires the team's agreed behavior and the corresponding integration.

### Tanish's proposed resolutions

* Use capture month from the selected RGB views as a documented survey-period proxy,
  without claiming it establishes an exact survey date. Keep the source and missingness
  visible, and do not supply this metadata as a decay-model feature.
* For the stated non-standard-height exclusion, remove records explicitly marked excluded,
  retain unknown height status without calling it standard, and separately report the
  known-standard-only subset as a sensitivity to the unknowns.
* Use the rule based on labels reliant on flagged slices; do not substitute the stricter
  rule that removes every tree with any flagged slice. The private report presents both.
* Run the global-shuffle dry run after registration and before the final real-label run.
  This conservative ordering avoids ambiguity with the preregistration gate; log the
  shuffled inputs and results, and retain all existing leakage checks.

These are Tanish's recommendations for team review, not evidence of the other members'
agreement, OSF registration, a completed checklist, or a real-data result. They do not
settle the feature contract, segmentation bar, season-probe action rule, or model design.

Remaining: share the privately checked aggregate counts through an authorized private channel;
resolve the exact survey-period definition and handling of missing scan heights; agree the
common model-selection budget and complete the full probe integration;
coordinate K4 with K2; complete the later I1/I2/I3 work only when dependencies and gates
are satisfied. The analysis plan still contains open decisions (including K5 handling),
and OSF registration must not be represented as complete.
