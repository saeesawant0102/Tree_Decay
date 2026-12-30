# Segmentation model card — Phase 2 (DR-41 OPEN)

> **Segmentation finds visible regions only. It does not identify biological decay.** A visible cavity, wound or dark patch on the bark is a *surface cue*; whether the trunk is internally decayed is only measured by tomography.

## Masks produced per view

| Mask | Meaning | Source |
|---|---|---|
| `trunk` | visible trunk silhouette, holes filled | backend |
| `cue` | visible decay-cue candidate pixels inside the trunk | backend (forced ⊆ trunk) |
| `sealed_surface` | sealed ground (paving, concrete) anywhere in the frame | backend (forced ∩ trunk = ∅) |
| `annulus` | root-zone ring on the ground | **geometric**, from the trunk base (`ground_plane.py`), not segmented |
| sealed-in-annulus | `sealed_surface ∧ annulus` | derived |

## Backends

| Backend | Status | Weights / licence | Intended use | Limitations |
|---|---|---|---|---|
| `color_threshold` | IMPLEMENTED, SYNTHETIC-VERIFIED | none (OpenCV HSV rules in `configs/features.yaml`), project code | runs and tests the full pipeline on synthetic scenes | thresholds match the synthetic palette (brown bark, near-black cue, grey paving). **Not validated on real photographs and expected to fail on them** (shadows, lichen, painted trunks, wet bark, varied paving). Must not be reported as a segmentation method. |
| `manual` | IMPLEMENTED, SYNTHETIC-VERIFIED | n/a — hand-drawn masks | reference masks for overlap checks (P2-T10) and feature extraction from annotated views | needs annotation effort; layout is the DR-45 proposal |
| `sam` (Segment Anything [11]) via segmentation v2 | **IMPLEMENTED (V1), tested with a stand-in model only; NOT yet run with the real weights or on real photos** | Apache-2.0 weights, `vit_b` by default; path in `configs/features_park.yaml → segmentation.sam.checkpoint` (Drive/Colab, never Git); needs `pip install segment-anything` (+ torchvision, present on Colab) | trunk masks for the real photos: `segment_trunk()` / `scripts/19_segment_trunks.py` | prompts assume the trunk is near the image centre (the backpack view picker centres it); finds the trunk only, not defects (`cue_measured = False`, so `a` is NaN); quality to be measured at I1 with `scripts/20_score_segmentation.py` against Tanish's 120 outlines |
| `mask2former` [10] | **PLANNED — not implemented** | depends on checkpoint | candidate for real images (semantic classes tree/road/sidewalk) | needs a model trained with trunk / paving classes, or fine-tuning on annotated pilot images |

Selecting `sam` or `mask2former` in the config raises a clear `ConfigError` instead of silently using another backend.

## Segmentation v2 (task V1, `features/segmentation/v2.py`)

`segment_trunk(rgb, predictor=None, classical=None)` returns one `TrunkMask` (bool mask, method `sam`/`classical`/`none`, score, notes) per photo:

1. **Prompts:** 4 positive points on the central column at 40/55/70/85 % of the height, or on the centre line of the classical mask when it spans ≥ 25 % of the height. Plus 2 negative points near the left and right borders, and a central box (or the classical box + 10 %).
2. **Choice among SAM's candidates:** `predicted IoU × share of positive points covered × min(1, height span / 0.6) × width penalty`. The penalty applies to masks wider than 60 % of the frame (ground/background). Candidates spanning < 25 % of the height, or covering < half the positive points, score 0.
3. **Cleaning:** keep the connected component(s) under the positive points, fill holes.
4. **Fallbacks:** no usable candidate → the classical mask (note `fallback_classical`); nothing → empty mask (`mask = False` downstream).

All thresholds are design proposals in `V2Config`. Run order at I1 (Tanish): `19_segment_trunks.py --views outlined` → `20_score_segmentation.py` → tune if needed (V7) → `19` on all views → `03` (park) and `22` (embeddings).

## Manual annotation layout (DR-45 proposal)

```text
<data_root>/annotations/masks/<tree_id>/<view_id>_trunk.png    # required
<data_root>/annotations/masks/<tree_id>/<view_id>_cue.png      # optional (empty if absent)
<data_root>/annotations/masks/<tree_id>/<view_id>_sealed.png   # optional (empty if absent)
```

Single-channel PNG, any non-zero pixel = foreground, same H × W as the EXIF-corrected RGB returned by `TreeDataset.load_rgb`. Number of annotated views needed for validation is still undefined (DR-45).

## Acceptance before real use

1. Choose and document a learned backend (DR-41), including its weights, licence, prompts and post-processing.
2. Annotate pilot views (DR-45) and report IoU / Dice per mask with `scripts/11_pilot_repeatability.py`.
3. The lead fixes an acceptable overlap threshold **before** viewing results.
4. Record the result in `IMPLEMENTATION_STATUS.md` as `REAL-IMAGE-VERIFIED` only after outputs on real images have been inspected.
