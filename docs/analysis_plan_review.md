# Analysis Plan Review & Registration Package (`docs/analysis_plan_review.md`)

> **Links:** [`docs/analysis_plan_v1.md`](analysis_plan_v1.md) (full plan) · [`IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) · [`MASTER_PROJECT.md`](../MASTER_PROJECT.md) §36.
>
> **Status:** **DRAFT: NOT REGISTERED.** Review and OSF registration must complete **before any model is fitted on real labels (Gate 1)**.

---

## 1. Two-Day Team Review Checklist

Each team member reviews [`docs/analysis_plan_v1.md`](analysis_plan_v1.md), checks open decisions (§14 of the plan) and T9 placeholders (§10.2 of the plan), and signs off only after confirming agreement in the review PR / meeting.

- [ ] **Primary question & conflicts (§1, §14.1):** Confirmed `M0 vs B1-cov` wording (narrower claim without site/season in `B1-cov`), `M0` vs. `B3` roles, and binary `labels.csv` training target.
- [ ] **Primary endpoint & metrics (§2, §5, §14.2):** Confirmed `recall@30%` ($\lceil 0.30 \times N \rceil$, tie expected recall), `PR-AUC`, `ROC-AUC`, 5-repeat pooled OOF averaging, 2,000-group block bootstrap (95% percentile, skip-count rule), probability-only calibration, and `PR-AUC` inner selection metric.
- [ ] **Secondary quantum contrast (§1.2, §3.2):** Confirmed `M4 vs M2` non-inferiority on ROC-AUC (lower 95% bound $> -0.05$) and DR-31 status.
- [ ] **Gate 2 criteria & shortcut policy (§6, §7, §14.3):** Selected segmentation IoU threshold, season-probe action rule (K5), and I2 global-shuffle tolerance.
- [ ] **T9 counts filled (§10.2):** All `T9-C01`–`T9-C09` placeholders populated from Tanish's aggregate T9 report (no per-tree values) and reconciled openly against §10.1 provisional counts.
- [ ] **DR-63 settled (§14.3):** $H_1$ test directionality and secondary Holm family (if any) fixed before outer evaluation.

### Reviewer Sign-Off (All Unsigned — Stage A)

| Member | Stream | Status | Date | Notes |
|---|---|---|---|---|
| **Tanish** | Real data (`T1–T11`) | `[ ] Unsigned` | — | Confirm T9 aggregates, label sources, exclusion rules |
| **Avani** | Segmentation & cues (`V1–V7`) | `[ ] Unsigned` | — | Confirm Gate 2 IoU bar, `park_rgb_v1`, `B3` crops |
| **Saee** | Splits, runner, evaluation (`S1–S8`) | `[ ] Unsigned` | — | Confirm CV protocol, bootstrap, metrics, calibration |
| **Aashka** | Models, gate, quantum (`K1–K8`) | `[ ] Unsigned` | — | Confirm `B1-cov`/`M0`–`M4`, K5 season probe, DR-31 |

---

## 2. Open Decisions & Placeholders (Reference)

- **Decisions requiring agreement:** See [`docs/analysis_plan_v1.md` §12](analysis_plan_v1.md#12-decisions-requiring-team-agreement) (Known Conflicts 1–3, S4 proposed defaults, Gate 2 IoU bar, K5 season-probe rule, I2 shuffle band, DR-63, and open DRs).
- **T9 count placeholders:** See [`docs/analysis_plan_v1.md` §10.2](analysis_plan_v1.md#102-t9-confirmation-placeholders) (`T9-C01` through `T9-C09`).

---

## 3. OSF Preregistration Draft (`DRAFT: NOT REGISTERED`)

> **Status: DRAFT: NOT REGISTERED.** Do not treat as registered until a team-reviewed version with T9 counts is submitted on OSF and its public URL + timestamp are logged in Stage B.

| OSF Field | Mapped Content from `docs/analysis_plan_v1.md` |
|---|---|
| **Title** | Multi-View RGB Trunk Cues vs. Tree Covariates for Ranking Internal Decay Risk in Czech Park Trees (`Tree_Decay` Study v1) |
| **Authors / Contributors** | Tanish, Avani, Saee, Aashka *(confirm contributor order & Dr Hrdina credit per T10)* |
| **Study Information / Hypotheses** | §1.1–§1.2: Primary `M0 > B1-cov` on `recall@30%` (narrower claim: without site/season in `B1-cov`); Secondary `M4 vs M2` non-inferiority (`lower 95% CI > -0.05` ROC-AUC). |
| **Design Plan / Study Type** | Observational retrospective prediction study on existing `AiDecayData` dataset; nested grouped cross-validation (`5 repeats × 5 outer × 4 inner`, 33 spatial/temporal groups). |
| **Sampling Plan / Existing Data** | Registration prior to analysis of real labels (`Gate 1`: after T9 aggregate counts only, before any model is fitted on real labels). Sample counts: `T9-C01`–`T9-C09` (currently provisional in §10.1). |
| **Variables / Predictors & Outcome** | Predictors: `context.csv` (`genus`, `leaf_type`, `height_m`, `dbh_cm`), `park_rgb_v1` cues (`a`, `beta`, `lambda`, `omega`), frozen embeddings (`B3`). Outcome: `decayed = 1` if max ArborSonic defect area $\ge 30\%$ (§2.1). Banned inputs listed in §9. |
| **Analysis Plan / Statistical Models & Inference** | Models `B1-cov`, `B1`, `B2`, `B3`, `M0`–`M4` (§3.2). Metrics, 2,000-group block bootstrap, paired comparisons, calibration, shortcut checks (§5–§7), and sensitivity analyses (§8). |
| **Other / Ethics & Responsible Use** | Inspection prioritisation only; never certifies tree safety (DR-13). Raw dataset remains private per data-sharing agreement; derived summary tables and code only in public repository. |

---

## 4. Draft Decision Register Entry (`PENDING`)

> **Do NOT add to `MASTER_PROJECT.md` §36 until team review and OSF registration are completed in Stage B.**

| ID | Question | Proposed Decision | Resp. | Approval | Impacted | Status | Resolve by |
|---|---|---|---|---|---|---|---|
| **DR-73** *(proposed ID — verify next free ID in Stage B)* | Pre-specified real-data analysis plan (`docs/analysis_plan_v1.md`) including 30% budget, `park_rgb_v1`, `M0 vs B1-cov` scope, `M4 vs M2` $-0.05$ NI margin, S4 defaults, and OSF registration | Freeze `docs/analysis_plan_v1.md` after 2-day review and T9 fill; register on OSF prior to Gate 1 / any real-label model fit | Saee | All four (Tanish, Avani, Saee, Aashka) | evaluation, pipeline, all models | **PENDING** | Before Gate 1 / I3 |

---

## 5. TRIPOD+AI Reporting Reminder

When drafting the final manuscript/report after I3, complete the **TRIPOD+AI** checklist covering:
1. **Title & Abstract:** Identify study as development/internal validation of a clinical/arboricultural prioritisation model; report sample size, outcome, and key metrics (`recall@30%`, `PR-AUC`, `ROC-AUC`, calibration) honestly.
2. **Data Source & Participants:** Report `AiDecayData` provenance, Czech park setting, unknown tree-selection process, three ArborSonic label routes, exclusions (`T9-C02`), and explicit non-transferability to Mumbai street trees.
3. **Predictors & Missing Data:** Specify `context.csv`, `park_rgb_v1` cues, banned-input exclusions, and inside-fold imputation of missing `height_m` / `dbh_cm`.
4. **Model Development & Validation:** Document grouped 5×5 nested CV, equal tuning budgets (DR-17), probability calibration checks, shortcut probes (K5, within-site/within-season, shuffle checks), and sensitivity analyses (§8).
5. **Open Science & Limitations:** Link OSF preregistration URL/date, git tag of frozen plan, public code repo (without real data), and responsible-use warning (never certifies tree safety).
