# Feature specification — Phase 2 (feature schema `0.1.0-provisional`)

> **Status:** IMPLEMENTED and SYNTHETIC-VERIFIED. Not run on real images. Column names are proposed for freezing at the Phase 2 handoff (Contract C2, MASTER §30.2). Every numeric default is a tunable design proposal in `configs/features.yaml`, **not** a research fact.

## 1. Outputs (Contract C2)

Written by `scripts/03_extract_features.py` to `<data_root>/processed/` (or `--out-dir`):

| File | Content |
|---|---|
| `features_views.parquet` | One row per **tree × view slot** for the primary session. All `V_MAX` slots are present, including masked ones. |
| `features_trees.parquet` | One row per tree: lean fit and pass-through covariates. |
| `feature_manifest.json` | Schema versions, units, segmentation backend, calibration status, provenance, config + hash, data fingerprint, git commit, open decisions. |

Load with `treescreen.features.store.load_feature_tables(path) -> FeatureTables(views, trees, manifest)`.
`FeatureTables.view_matrix(tree_ids=None, v_max=6) -> ViewArrays` gives dense arrays:

| Array | dtype / shape | Notes |
|---|---|---|
| `X` | float32 `(N, V, 4)` | cues in `CUE_ORDER = (a, s, lambda, tau)`; NaN where invalid |
| `mask` | bool `(N, V)` | view usable for geometric/visual cues |
| `Q` | float32 `(N, V, 4)` | quality, 0 where the cue is invalid |
| `azimuth` | float32 `(N, V)` | degrees |
| `t` | float32 `(N, 2)` | `(lean_tx, lean_ty)`; NaN if lean invalid |
| `tree_ids` | list[str] | row order of all arrays |

View order is ascending `view_slot` (= ascending azimuth for the nominal convention), so slot 5 is adjacent to slot 0 for circular convolution.

## 2. `features_views.parquet`

| Column | dtype | Unit / range | Missing rule |
|---|---|---|---|
| `tree_id`, `view_id` | string | | never null. `view_id` follows `<tree_id>_<session_id>_s<slot>` (`nosession` if the tree has no primary session) |
| `session_id` *(extra)* | string | | null only when the tree has no primary session |
| `view_slot` | int8 | 0…V_MAX−1 | never null |
| `azimuth_deg` | float32 | [0, 360), north = 0, clockwise | never null (nominal slot azimuth if the slot row is missing) |
| `mask` | bool | True = usable view | see §4 |
| `mask_reason` *(extra)* | string | `ok`, `view_unavailable[:reason]`, `rgb_unreadable:<err>`, `segmentation_failed:<note>`, `slot_missing_in_views_csv`, `no_primary_session` | never null |
| `cue_a` | float32 | [0, 1] | NaN if mask False |
| `cue_s` | float32 | [0, 1] | NaN if mask False or the annulus is empty |
| `cue_lambda` | float32 | degrees, signed, (−90, 90) | NaN if mask False or tree lean invalid |
| `cue_tau` | float32 | K if `tau_is_calibrated`, else **relative raw units** | NaN if mask False or `thermal_valid` False |
| `q_a`, `q_s`, `q_lambda`, `q_tau` | float32 | [0, 1], 1 = best | 0 wherever the matching cue is NaN |
| `tau_is_calibrated` | bool | | False unless both frames give calibrated temperatures |
| `thermal_valid` | bool | | False if frames missing, too few trunk pixels, registration failed, or τ excluded |
| `kappa_deg` | float32 | degrees, + = trunk top toward image right | NaN if mask False |
| `lean_fit_residual_deg` | float32 | κ_v − fitted view lean | NaN if mask False or lean invalid |
| `trunk_bbox_x0, y0, x1, y1` | float32 | pixels, loaded EXIF-corrected RGB frame, half-open `[x0,x1)×[y0,y1)` | NaN if mask False (for B3, DR-46) |
| `s_method` *(extra)* | string | `ground_plane` or `image_ellipse` | null if mask False |
| `data_provenance` | string | `real` / `synthetic` | never null |

*(extra)* = documented addition to MASTER §30.2; every contract column is present.

## 3. `features_trees.parquet`

`tree_id`, `lean_tx`, `lean_ty` (Eq. A tangent components), `lean_lambda_deg`, `lean_fit_rmse` (deg), `lean_n_views` (int8), `lean_valid` (bool), `lean_reason` *(extra)*, `n_usable_views` (int8), pass-through covariates `species_group`, `dbh_cm`, `height_m`, `crown_size_m`, `pit_length_m`, `pit_width_m`, `excavation_history`, `pruning_history`, `wind_exposure`, `site_type`, `street_block_id`, `ward_id`, `severe_visible_defect_flag` (needed for the DR-13 arborist override), `data_provenance`.

Every tree in `trees.csv` gets a row — labelled and unlabelled. Unlabelled trees get features but never labels or sound status (DR-28 is enforced downstream).

## 4. View mask and validity rules (DR-44 proposal)

`mask = True` ⇔ a primary-session row exists for the slot **and** `view_available` **and** the RGB image loads **and** the trunk is segmented with area ≥ `min_trunk_area_px`.

* `mask = False` ⇒ every `cue_*` and `trunk_bbox_*` is NaN and every `q_*` = 0.
* Any NaN cue ⇒ its q = 0. A view can be usable (`mask = True`) yet have some NaN cues (e.g. τ without thermal frames, λ when the tree's lean fit is invalid).
* **Downstream convention (MASTER §30.2):** a detector/model uses rows with `mask == True` **and** every cue it needs finite.
* A view joins the lean fit only if `mask`, κ is finite, the trunk elongation ≥ `min_trunk_elongation`, and < 50 % of trunk rows touch the left/right image border.

## 5. Descriptor definitions

| Cue | Definition (implementation) | Module |
|---|---|---|
| `a_v` | visible decay-cue pixels / trunk pixels. **A visible surface ratio, not internal decay.** | `descriptors.compute_a` |
| `κ_v` | weighted least-squares fit of per-row trunk centre column `u_c(v) = a + b·v`; `κ = atan(−b)` (robust to taper, flare and filled cue holes) | `descriptors.trunk_kappa_deg` |
| `s_v` | ground-plane-weighted sealed area / annulus area (§6) | `ground_plane` |
| Eq. A | `t̂ = argmin Σ m_v (tan κ_v − (−t_x sin θ_v + t_y cos θ_v))²`, `λ = atan‖t̂‖` | `lean.fit_lean` |
| `λ_v` | `degrees(atan(−t_x sin θ_v + t_y cos θ_v))` (DR-43 proposal) | `lean.view_lean_deg` |
| `τ_v` | `(T_trunk − T_ref)_pm − (T_trunk − T_ref)_am`, see `docs/thermal_calibration.md` | `thermal.compute_tau` |

**Lean validity (DR-43 proposal):** ≥ 2 usable views and `cond(AᵀA) ≤ 50` with rows `A_v = [−sin θ_v, cos θ_v]`. Opposite views (θ, θ+180°) give cond = ∞ and are rejected; 0° and 170° give cond ≈ 130 and are rejected.

**Geographic meaning of `t`:** with azimuth = camera bearing from the tree and κ > 0 = top toward image right, the lean per unit height is `t_east = −t_y`, `t_north = −t_x` (checked by the simulated pinhole test). Downstream code should use `t` in the Eq. A frame as-is.

## 6. Root-zone annulus and ground-plane correction (DR-42 proposal)

Pixel centres sit at `(c + 0.5, r + 0.5)`. Level pinhole camera, horizon row `v_h = horizon_row_fraction × H` (default image centre), principal column `c_x`.

1. Scale from metadata only: `f = trunk_width_px × D / DBH`, where `D = capture_distance_m` (camera to trunk axis), DBH from `trees.csv`, and trunk width = median width of the lowest 15 % of trunk rows.
2. `f·h = (v_base − v_h)(D − R)`, `R = DBH/2`, `v_base = base_row + 1.0` (the expected position of the front ground contact).
3. Each ground pixel → `Z = f h / (v − v_h)`, `X = (u − c_x) Z / f`. Annulus = `R ≤ ρ ≤ annulus_outer_radius_m` around the trunk axis, minus trunk pixels, **front half only** (`Z ≤ D`), because the trunk hides the near-trunk ground behind it and would bias `s` toward the outer ring.
4. Weight each pixel by its ground area `∝ Z³` (Jacobian `Z³/(f²h)`); `s = Σ w·sealed / Σ w·annulus`.

**Fallback `image_ellipse`:** if DBH or distance is missing (or the base is not below the horizon), an image-space elliptical ring is used with uniform weights. It is flagged in `s_method` and `q_s` is halved.

Known error sources: root flare widens the base and inflates `f`; camera pitch breaks the horizon assumption; uneven ground breaks the plane assumption. All are untested on real data.

## 7. Quality scores (DR-43 proposal; q ∈ [0, 1], 1 = best)

```
q_a      = min(1, trunk_area / good_trunk_area) × (1 − side_border_fraction)
q_s      = min(1, annulus_area / good_annulus_area) × [0.5 if image_ellipse]
q_lambda = exp(−rmse_deg / 2.0) × min(1, (n_lean_views − 1) / 2)        # 2-view fits halved
q_tau    = min(1, n_trunk_thermal_px / (4 × min_trunk_thermal_px)) × [uncalibrated factor] × [registration factor]
all q    × image_quality_flag penalty (blur 0.5, glare 0.5, partial_occlusion 0.7)
```

## 8. Synthetic verification (software check only — NOT a scientific result)

`treescreen.features.synthetic_scenes` renders leaning cylindrical trunks, a dark cue patch, a soil pit inside grey paving and AM/PM 16-bit thermal frames through a level pinhole camera (240×400 px, f = 220 px, camera height 1.5 m, D = 6 m). Results observed on 2026-12-11 (`pytest`, colour-threshold backend):

| Quantity | Observed error vs ground truth |
|---|---|
| `a_v` | < 1e-6 (exact) |
| `κ_v` | ≤ 0.12° (perspective effect; the PDF reports < 0.2° for its own simulation) |
| `t_x`, `t_y` | ≤ 0.005 |
| `τ_v` | ≤ 5 % (relative units) |
| `s_v` | mean ≈ 0.017, max ≈ 0.04 at 240×400; at 480×800, mean −0.001, max 0.019 → error is pixel discretisation, not bias |
| colour segmentation | IoU > 0.99 trunk / sealed, > 0.95 cue on rendered scenes (matched palette; meaningless for real photos) |

## 9. Open decisions touched

DR-32, DR-33 (thermal), DR-41 (segmentation model), DR-42 (ground-plane correction), DR-43 (λ_v, q, lean thresholds), DR-44 (mask/NaN rules), DR-45 (manual annotation layout), DR-46 (bbox export), DR-65 / DR-71 (pilot). All remain **OPEN — proposals implemented, lead approval pending**.

## 10. Cue set `park_rgb_v1` (V3, real-data study; CR-3 §4.3)

Config: `configs/features_park.yaml` (`cue_set: park_rgb_v1`; τ and s are not computed). Code: `src/treescreen/features/park.py`. Output: the Step 0 feature tables (`docs/interfaces.md` §2.6), written by `scripts/03_extract_features.py --config configs/features_park.yaml` from the trunk masks made by `scripts/19_segment_trunks.py`.

| Cue | Definition (implemented) | Notes |
|---|---|---|
| scale | **one metres-per-pixel scale per tree**: `S = DBH / mean_v w_v(base_v − 1.3/S)` (fixed point). For a convex trunk the mean width over all directions equals circumference/π = DBH (Cauchy) | A per-view scale (DBH ÷ that view's width) would force all breast-height widths to equal DBH and erase the shape ω measures. Assumes a similar camera distance in all views of a tree |
| `w_v(row)` | pixels per row of the filled trunk mask, median over ±2 % of the trunk height | heights: `row = base − h/S`, base = lowest trunk pixel |
| `a` | defect pixels ÷ trunk pixels in the 0–2 m band | **NaN when the mask source does not look for defects** (SAM, mask files without `_cue.png`): unknown, not zero |
| `β` | `w_v(0.3 m)/w_v(1.3 m) − 1` | see bias below |
| `λ` | Eq. A, unchanged (§5) | |
| `ω` | `|w_v(1.0 m) − ŵ_v|/ŵ_v`, ŵ_v from an ellipse `(w/2)² = c0 + c1 cos2θ + c2 sin2θ` fitted to the **other** views (leave-one-out) | needs ≥ 4 usable views and three distinct 2θ directions among the others; views 180° apart add the same row |
| `q` | `q_a = q_β` = trunk-area factor × (1 − side-border share); `q_λ` as §7; `q_ω` = area factor × min(1, (n_views − 3)/3) | × image-quality penalty |

**Synthetic verification (2026-12-17; software check, not a research result):**
- **Scale:** within 2–3 % of the true pinhole scale.
- **λ:** within 0.04° of Eq. A truth.
- **ω:** < 1e-9 on an exact ellipse, and < 0.05 on rendered elliptical trunks (k = 1.3, views differ by 25 % in width).
- **β:** exactly 0 without flare, and rises with flare. It **over-states** the true flare ratio (0.22 vs 0.14 for flare 0.4 at 6 m), because the camera looks down at the trunk foot. The lowest visible pixel is the front of the base, and wider rings below 0.3 m appear in the same image rows. Correcting this needs camera height and distance, which the Hrdina photos lack, so β is a relative flare measure. The bias grows at closer range, so keep the photographer distance similar across trees.
- **Resolution:** β is coarse at test resolution (1 px of width ≈ 0.05 in β at 240 × 400 px). Real photos are 3024 × 4032 px.

Repeatability across photo rings (label-free validity): `src/treescreen/features/cue_repeatability.py`, `scripts/21_cue_repeatability.py` (ICC(1,1), within/between SD per cue; draws from `scripts/15_ingest_hrdina.py --ring k`).
