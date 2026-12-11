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
| `sam` (Segment Anything [11]) | **PLANNED — not implemented** | Apache-2.0 model weights; checkpoint to be chosen | candidate for real images (point/box prompts from a trunk detector or a click) | needs prompting strategy, weights download and CPU runtime check; not available in the build environment |
| `mask2former` [10] | **PLANNED — not implemented** | depends on checkpoint | candidate for real images (semantic classes tree/road/sidewalk) | needs a model trained with trunk / paving classes, or fine-tuning on annotated pilot images |

Selecting `sam` or `mask2former` in the config raises a clear `ConfigError` instead of silently using another backend.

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
