# PR Review Readiness Checklist (`docs/pr_review_checklist.md`)

> **Scope:** Adapted for Saee's S1 review of Tanish's incoming data pull request (`data/hrdina-ingest`, task **T1**) against `main` and Step 0 (`docs/interfaces.md`).
>
> **Note:** Saee also reviews Aashka's **DR-31** quantum circuit PR (**K6**) when opened. Do **not** review any PR that is not yet available or pushed.

---

## 1. Branch, Rebase, Tests, and Step 0 Format Checks

- [ ] **Rebased cleanly on current `main`:** `data/hrdina-ingest` includes Step 0 (`94ada91` / `5490f22` or latest `main`) with no unintended overwrites of `docs/interfaces.md`, `src/treescreen/interfaces/`, or `tests/fixtures/step0/`.
- [ ] **Clean test & lint pass (synthetic only):**
  ```powershell
  pytest -m "not real_data"
  ruff check src tests scripts
  black --check src tests scripts
  ```
- [ ] **Step 0 format compliance (`docs/interfaces.md`):**
  - `hrdina.py` / `scripts/15_ingest_hrdina.py` outputs (`context.csv`, `groups.csv`, `labels.csv`) pass `validate_context`, `validate_groups`, `validate_labels`.
  - `data_provenance` is `"real"` in real exports and `"synthetic"` in all fixtures/tests; `uncertain` trees have empty `decayed`.
  - No duplicate or missing `tree_id`s across `context.csv`, `groups.csv`, `labels.csv`.

---

## 2. Public-Repo Privacy & Real-Data Leak Audit (Diff AND Full Commit History)

Because the repository is public, inspect **both the PR diff (`main..HEAD`) and every commit in the PR's history** for leaked raw photos, scans, labels, Drive links, notebook outputs, or Czech tree IDs:

```powershell
# 1. List all changed files across commits in the PR branch
git log --stat main..HEAD

# 2. Check full commit patches for binary/forbidden file extensions or outputs
git log --name-only main..HEAD | Select-String -Pattern "\.(jpg|jpeg|png|tif|tiff|f3d|docx|xlsx|parquet)$|labels|hrdina_tree_labels"

# 3. Search diff AND full commit history for Drive/OneDrive URLs or local user paths
git log -p main..HEAD | Select-String -Pattern "drive\.google|1drv\.ms|onedrive\.live|sharepoint\.com|My Drive"

# 4. Search diff AND full commit history for Czech tree-ID patterns (6 digits + letter + 2-3 digits)
#    Check EVERY hit across code, tests, docs, fixtures, and notebooks!
git log -p main..HEAD | Select-String -Pattern "\b\d{6}[A-Za-z]\d{2,3}\b"

# 5. Check notebooks (if any) have cleared outputs and no embedded images/tables
git diff main..HEAD -- "*.ipynb"
```

- [ ] **Zero raw images (`.jpg`, `.png` outside synthetic fixtures), `.f3d` scans, `.docx` reports, `.xlsx` sheets, or `hrdina_tree_labels*.csv` files** in diff or commit history.
- [ ] **Zero Czech tree-ID strings (`\d{6}[A-Za-z]\d{2,3}`)** in code, tests, docs, fixtures, or notebooks (only synthetic IDs like `FAKE...` or `SYN...`).
- [ ] **Zero Drive/OneDrive sharing links** or private paths/coordinates anywhere in diff or commit history.
- [ ] **Zero per-tree labels or per-tree values** in docs (`docs/datasets/hrdina_aidecay.md`, `CR-3-real-data-rescope.md`) — aggregates only.
- [ ] **Commit author check:** Committed under Tanish's own GitHub account (per `IMPLEMENTATION_PLAN.md` §9).

---

## 3. Scientific & Security Rules Check

- [ ] **Banned inputs refused fail-closed:** `BANNED_INPUT_COLUMNS` (`severity`, `decay*`, `felled`, `tomograph_levels`, `label_source`, `compromised_pct`, `tof_*`, `stem_shape`, `survey_date`, `site_id`, `group_id`, etc.) are rejected; only `dbh_cm` from scan circumference is permitted in `context.csv`.
- [ ] **Site and survey date isolation:** `site_id`, `circuit`, and `survey_date` appear **only** in `groups.csv` (never in `context.csv` or model-input tables).
- [ ] **Pre-marking photos only:** Ingestion uses `Pred` photos only; `Po` (after chalk marking), `Okoli`, and `Koruna` photos are excluded.
- [ ] **Cue names & 30% rule consistency:** Active cue set is `park_rgb_v1` (`a`, `beta`, `lambda`, `omega`) with `tau` and `s` inactive (old code preserved); primary label rule is largest ArborSonic defect area across measured heights $\ge 30\%$ (stated as a device estimate).
- [ ] **CR-3 consistency:** Verify `docs/decisions/CR-3-real-data-rescope.md` matches `IMPLEMENTATION_PLAN.md` §6–§7 (note any divergences from background doc for Stage B reconciliation).

---

## 4. Merge Hygiene (`IMPLEMENTATION_STATUS.md` & `IMPLEMENTATION_PLAN.md`)

- [ ] **`IMPLEMENTATION_STATUS.md` conflict resolution:** Resolve edits at the top of `IMPLEMENTATION_STATUS.md` carefully without deleting or overwriting Aashka's 2026-12-14/15 entries, Avani's 2026-12-17 Step 0 entry, or Saee's checkpoint.
- [ ] **`IMPLEMENTATION_PLAN.md` edits:** Confirm Tanish only modified Tanish's own rows (§1, §4.1, §7, §10) and did not overwrite other members' rows.
- [ ] **Never approve or merge** until every checklist box above passes cleanly.
