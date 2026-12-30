# Segmentation recovery: development only

This branch recovers the segmentation and feature implementation from Avani's commit
`b6e0d245691e7cbc029cf48a431342f9ee6310f5`, applied on top of current main. The
subsequent branch tip `446bc0b` has the same tree as its main parent `e5f0f04`: its
merge removed the segmentation files rather than retaining the described V6 work.
The claimed I1 runbook, DR-73 null-bearing implementation and V6 follow-up are not
in that tip. This recovery is not a substitute for those missing changes.

## Integration blocker

The SAM adapter returns trunk masks with `cue_measured=False` and does not measure
the visible-defect cue `a`; the park feature pipeline therefore emits missing `cue_a`.
The merged multi-view model requires all four cues to mark a view usable. Consequently,
the current SAM-only path cannot supply usable four-cue views to that model. Do not
fill the missing cue with zero or interpret an unmeasured defect as absent. An agreed,
validated way to measure the cue or to handle its missingness is needed.

## Exploratory real-photo check

On 2026-12-30, an exploratory, label-blind Colab CPU pilot ran SAM ViT-B on three
real photos, one view from each of three trees, sampled with seed 42. It used centre
prompts with no classical fallback; this is not the full default configuration.
It returned three masks with no processing failures. Mean IoU was 0.7631 and mean
Dice was 0.8648 against the project's agent-drawn trunk outlines. The sample is too
small for an acceptance decision, and these outlines are not independent human ground
truth. The SAM checkpoint SHA-256 was
`ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`; the
tested code was `fd06bf230b87c8659317f39b77116d75454fde8d`. The aggregate-only
pilot report is in the private Stage 1 Drive folder; no labels were used in this pilot.

All 116 indexed agent trunk reference masks exist, but none of the 116 matching
`_cue.png` files exists at the expected mask locations. This check is limited to those
locations and does not prove that no cue annotations exist elsewhere. The DINOv2
integration remains tested only with a stand-in. Segmentation quality, reference-outline
limitations and the feature integration need further checking before an I1 run. The
analysis plan remains unregistered; no real-label model result is established here.
