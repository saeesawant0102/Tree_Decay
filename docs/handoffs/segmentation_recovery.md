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

The SAM and DINOv2 integrations were tested with stand-ins, not real weights or real
photographs. Segmentation quality, reference-outline limitations, real-image licensing
and data paths must be checked before an I1 run. The analysis plan remains unregistered;
no real-label model experiment or research claim is established by this branch.
