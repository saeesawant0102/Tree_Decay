# Change Request CR-2: Restructure the plan from five phases to four

| Field | Value |
|---|---|
| Status | **APPROVED by the requesting team member (2026-12-11); project-lead countersignature pending** |
| Requested | 2026-12-11, during Phase 2 implementation |
| Related DR | DR-29 (branch model, amended) |
| Scope | Work-plan and workflow only. **No change** to the methodology (MASTER §7, DR-01…DR-18), schemas, interfaces, equations or deliverables |
| Approver required | Project lead |

## 1. Change

Phases 1 and 2 are unchanged. The old Phases 3, 4 and 5 become two phases:

| Old phase | New phase | Owner(s) | New branch |
|---|---|---|---|
| 3 — Classical anomaly detection + B1/B2 | **3 — Anomaly detection (classical + quantum), dynamic gating, tabular baselines** — classical track | Person 3 | `phase-3/anomaly-gating` |
| 4 — Quantum anomaly detection + dynamic gating | **3** — quantum and gating track | Person 4 | `phase-3/anomaly-gating` |
| 5 — Multi-view model, training, integration, evaluation | **4 — Multi-view model, training, integration, evaluation** | Person 5 | `phase-4/multiview-evaluation` |

Task IDs were renumbered (new Phase 3: P3-T01…P3-T17; new Phase 4: P4-T01…P4-T12). Each new task lists its former ID in MASTER §27.2.

## 2. Reason

* The old Phases 3 and 4 share one score interface (`docs/anomaly_interface.md`, Contract C3), one percentile scaler, one sensitivity audit, and the closed-form ↔ circuit unentangled equivalence test. As separate sequential phases, the interface had to be agreed across a phase boundary, and Person 4 waited for a full merge before starting any non-circuit work.
* Merging them lets both tracks work in parallel on one branch after agreeing the interface, so the DR-31 circuit approval is no longer on the critical path for the whole team.
* Fewer phase boundaries means fewer review/merge cycles (H8/H10) for a small team.

## 3. Impact

| Item | Impact |
|---|---|
| Code / tests | None (no Phase 3+ code exists yet). Script numbers `04_…12_` keep their names |
| Contracts | C1, C2, C5 unchanged; C3 becomes internal to Phase 3 and is also consumed by Phase 4; C4 is now Phase 3 → Phase 4. Signatures unchanged |
| DR-31 | Phase 3 may be handed off with the QAE circuit (P3-T10) still blocked, if recorded as a deferral under H1. Phase 4 then evaluates M0–M3 and adds M4 after approval |
| Effort split (estimate) | Phase 1 ≈ 15 %, Phase 2 ≈ 25 %, Phase 3 ≈ 35 % (two people), Phase 4 ≈ 25 % |
| Handoff checklist | Unchanged (H1–H10). Phase 3 needs sign-off from both track owners |
| Documents updated | `MASTER_PROJECT.md` (v0.2.0: §1 table, §12 diagrams, §14–§17, §22, §26, §27, §30, §31, §32.1, DR-29, Appendix B), `IMPLEMENTATION_STATUS.md`, `README.md` |

## 4. Alternatives considered

1. **Keep five phases** — rejected by the requester.
2. **Merge old Phases 4 + 5** (quantum + gate + model) — rejected: the DR-31 circuit block would then delay the multi-view model and the whole evaluation.
3. **Merge old Phases 2 + 3** — not applicable (Phase 2 is already implemented).

## 5. Amendment (2026-12-11): real dataset download in Phase 4

At the requester's direction a new first task was added to Phase 4: **P4-T01 Real dataset download and ingestion** (download to `$TREESCREEN_DATA_ROOT`, checksum check, `01`–`03` re-run on real data). The former P4-T01…P4-T11 became P4-T02…P4-T12. It is placed in Phase 4 because Phases 1–3 can be built and tested on synthetic data, while real-data training and held-out evaluation cannot. New open decision **DR-72** (data source and download method); planned script `scripts/13_download_dataset.py`.

## 6. Decision Register update

DR-29 amended in MASTER §36.2: one branch per phase, four phase branches. DR-72 added in MASTER §36.3.
