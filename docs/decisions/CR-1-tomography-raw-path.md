# Change Request CR-1: Reserve `raw_tomography_path` Column (DRAFT — NOT APPROVED)

| Field | Value |
|---|---|
| Status | **DRAFT — NOT APPROVED** |
| Author | Person 1 |
| Date | 2026-12-07 |
| Related DR | DR-34 (tomography device, output format, label schema), DR-36 |
| Approver required | Project Lead |

## 1. Reason
The real tomography output format is not yet confirmed (DR-34). It may arrive as raw tomography images/files stored under `$TREESCREEN_DATA_ROOT/raw/tomography/`, numeric summary tables, or both. Phase 1 currently creates `raw/tomography/` solely as an empty reserved directory outside schema `0.1.0-provisional`. If raw tomography files are later ingested, `tomography.csv` may need a nullable path column (e.g., `raw_tomography_path`) so files are tracked and validated like RGB and thermal images.

## 2. Impact on Modules and Tests
- `src/treescreen/data/schema.py`: would add nullable `raw_tomography_path: string` to `TOMOGRAPHY_SCHEMA` and bump `schema_version` (e.g., `0.2.0-provisional` or `1.0.0`).
- `src/treescreen/data/validate.py`: would check path containment inside `data_root` and file existence when `raw_tomography_path` is non-null.
- `docs/dataset_schema.md`: document `raw/tomography/` layout and column nullability.
- `tests/data/`: add validation tests for valid, missing, and escaping `raw_tomography_path`.

## 3. Alternatives Considered
1. Keep `raw/tomography/` outside the schema indefinitely (status quo; risks untracked raw files if tomography arrives as images).
2. Add `raw_tomography_path` immediately to `0.1.0-provisional` (rejected: violates rule against extending §11.3 before DR-34 is confirmed).

## 4. Decision Register Update (upon approval)
Update DR-34 and DR-36 in `MASTER_PROJECT.md` §36.3 once the real tomography format is confirmed and this CR is approved by the Project Lead.
