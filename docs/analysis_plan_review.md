# Analysis Plan Review & Registration Package (`docs/analysis_plan_review.md`)

> **Links:** [`docs/analysis_plan_v1.md`](analysis_plan_v1.md) (finalised plan draft) · [`docs/osf_registration_draft.md`](osf_registration_draft.md) (OSF field text) · [`IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) · [`MASTER_PROJECT.md`](../MASTER_PROJECT.md) §36.
>
> **Status:** **Two-day team review NOT STARTED. OSF registration DRAFT: NOT REGISTERED.** Review and OSF registration must complete **before any model is fitted on real labels (Gate 1)**.

---

## 1. Two-Day Team Review Process & Checklist

**Process:**
1. Saee shares [`docs/analysis_plan_v1.md`](analysis_plan_v1.md) and [`docs/osf_registration_draft.md`](osf_registration_draft.md) with Tanish, Avani, and Aashka.
2. Within **2 calendar days**, each member reviews the checklist below and comments on any open conflict or undecided item.
3. Saee updates the plan with agreed decisions, records the resulting DR entries in `MASTER_PROJECT.md` §36, and submits the OSF registration (the aggregate counts `P-G01`, `P-C01`, `P-S01` were supplied on 2026-12-30).

**Review checklist (all unchecked — review not started):**
- [ ] **Primary question & Known Conflicts (§1, §12.1):** Confirmed `M0 vs B1-cov` narrower wording, `M0` vs. `B3` roles, and binary `y_30` target.
- [ ] **Dataset flow & photo-selection bias (§3):** Verified against [`docs/datasets/stage1_counts.md`](datasets/stage1_counts.md) (`143/39` usable, `136/48` left out; `lanovy-park` largest gap among the two large sites; `Karlovy-Vary` opposite on small counts; April/July/September 2022 under-represented).
- [ ] **Primary endpoint & S4 defaults (§2, §6, §12.2):** Confirmed `recall@30%` ($\lceil 0.30 \times N \rceil$, expected tie recall), `PR-AUC`, `ROC-AUC`, 5-repeat pooled OOF averaging, **2,000 resamples drawing $G$ whole groups with replacement**, probability-only calibration, and `PR-AUC` inner selection.
- [ ] **Secondary quantum contrast (§1.2, §4.2):** Confirmed `M4 vs M2` non-inferiority on `ROC-AUC` (lower 95% bound $> -0.05$) and DR-31 status.
- [ ] **Bearing sensitivity (§8.1, `DR-73`):** Approved Saee's 2026-12-23 decision to remove only `azimuth_deg` for the 24 `azimuth_from_manual_ring0` views (keeping views/photos/trees/labels) and assigned the nullable-`azimuth_deg` sensitivity update in `store.py`/`formats.py` (Avani/Tanish).
- [ ] **Gate 2 & shortcut rules (§7, §12.3):** Settled segmentation bar under `CR-5`, K5 season-probe action rule, I2 shuffle tolerance band, and `P-I01` (ordering of I2 shuffle dry run vs. OSF registration).
- [ ] **DR-63 settled (§12.3):** $H_1$ directionality (one-sided vs. two-sided) and Holm family for secondary contrasts.
- [ ] **Usable-subset aggregate placeholders filled (§12.4):** `P-G01`, `P-C01`, `P-S01` supplied by Tanish on 2026-12-30 and entered in the plan and OSF draft; Tanish to confirm they were copied correctly (no per-tree values).
- [ ] **Prior knowledge statement verified (§10):** Confirmed no model has been run on real data and no real-data model results have been seen prior to registration.

### Reviewer Sign-Off (All Blank — Review Not Started)

| Member | Stream | Signature / Approval | Date | Notes |
|---|---|---|---|---|
| **Tanish** | Real data (`T1–T11`) | `____________________` | `____-__-__` | |
| **Avani** | Segmentation & cues (`V1–V7`) | `____________________` | `____-__-__` | |
| **Saee** | Splits, runner, evaluation (`S1–S8`) | `____________________` | `____-__-__` | |
| **Aashka** | Models, gate, quantum (`K1–K8`) | `____________________` | `____-__-__` | |

---

## 2. Decisions Needing Approval from All Four

Full details in [`docs/analysis_plan_v1.md` §12](analysis_plan_v1.md#12-open-items-conflicts-and-remaining-placeholders):
1. Known Conflicts 1–3 (`B1-cov` scope, `M0` vs. `B3` role, binary `y_30` vs. continuous %).
2. S4 proposed defaults (budget tie rule, repeat averaging, 2,000-resample group bootstrap, probability-only calibration, `PR-AUC` inner selection).
3. `DR-73` bearing sensitivity (Saee's 2026-12-23 decision — **not yet team-approved**) and the required nullable-`azimuth_deg` update in `store.py`/`formats.py`.
4. Gate 2 criteria (`CR-5` outline bar, K5 season-probe rule, I2 shuffle band) and `DR-63` ($H_1$ direction, Holm family).
5. `P-I01`: whether I2 real-data global-shuffle dry run happens before or after OSF registration.

---

## 3. OSF Preregistration Reference

The full field-by-field OSF registration text is in [`docs/osf_registration_draft.md`](osf_registration_draft.md) (**DRAFT: NOT REGISTERED**). Do not record any OSF URL or registration date until Saee submits the team-approved draft on OSF.

---

## 4. TRIPOD+AI & Reporting Reminder

When reporting the final study after I3, complete the **official TRIPOD+AI checklist** (do **not** rely on paraphrased summaries in this repository; verify every item wording against the published TRIPOD+AI statement before submission). Repository items that must be cross-checked against the official checklist:
- Title / abstract framing (inspection prioritisation, never safety certification, DR-13).
- Data source (`AiDecayData`), Czech park setting (no Mumbai claim), `stage1_dataset_v3` flow (`143` usable / `136` left out), photo-selection bias (`CR-4`), agent reference outlines (`CR-5`), and scan-derived `dbh_cm` provenance.
- Outcome definition (`y_30`, ArborSonic device estimate across three output routes) and banned-input exclusions.
- Validation design (`5 × 5 × 4` grouped nested CV, DR-17 equal tuning budgets, calibration checks, shortcut checks, bearing and other sensitivity runs).
- Open-science metadata: OSF URL/date, git tag of frozen plan, public repository without real data.
