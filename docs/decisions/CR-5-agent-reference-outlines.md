# CR-5: Trunk reference outlines made without a human annotator

Status: ACCEPTED, 2026-12-23, by Tanish (real-data stream owner; the team has no lead).
Changes: `docs/annotation_guide.md` (T11) for Stage 1 only.

## Context

The annotation guide asks a person to draw 120 trunk outlines (40 trees × views 0/2/4)
in LabelMe, within 2–3 px of the bark edge, as the reference for scoring automatic trunk
segmentation (IoU by site and view). No team member can draw them.

## Decision

1. The 120 Stage 1 reference outlines are made by an AI agent working for Tanish:
   - a proposal from CLIPSeg (text prompt "tree trunk bark") seeding OpenCV GrabCut at
     512 px on the long side, keeping the region under the image centre;
   - every proposal checked by eye against the guide's rules (main stem only, ground and
     other stems excluded, stop at the first major fork). Bad proposals are re-run with
     seeds set by eye (stem centre line, top and ground line) or left out;
   - converted to LabelMe polygons at full resolution and to masks with
     `scripts/17_outlines_to_masks.py --annotator agent_claude`, so `masks.csv` reads
     `source = manual:agent_claude`. The name says who drew them; no person did.
2. SAM is not used anywhere in this pipeline, so the reference stays independent of the
   segmenter it is meant to score.
3. Precision is lower than the guide's 2–3 px: the proposals are made at about a quarter
   of the photo width, so edges are good to roughly 5–10 px at full resolution, and
   occluders (tags, ropes) are not drawn separately.

## Result (2026-12-23)

- 120 proposals checked by eye: 110 accepted as proposed, 4 cut at the first major fork,
  6 re-run with seeds set by eye; of those 6, 2 became clean and 4 still showed a fence,
  a platform beam, a second stem or ground, and were **left out**. 116 outlines were
  converted (`stage1_dataset_v3/masks.csv`, 116 rows, `manual:agent_claude`, 0 failed);
  the log is `outlines_agent_log.csv` in the private Drive folder.
- Repeatability: 10 views redrawn with shifted seed thresholds, IoU median 0.953,
  minimum 0.899 (`outlines_agent_repeat_iou.csv`). This measures the pipeline's stability,
  not its accuracy against a person.
- The dataset still validates (VALID) with the masks index.

## Consequences

- Use these outlines to find gross segmentation failures (wrong stem, ground or crown
  included, IoU far below 0.8), not to set a fine quality bar. Any IoU reported against
  them must say "agent reference outlines (CR-5)".
- The repeatability check in guide §7 is replaced by a re-run with shifted seeds on 10
  views; its IoU is reported with the outlines.
- If a person becomes available, human outlines replace these (`manual:<name>`), and
  results are re-scored.
