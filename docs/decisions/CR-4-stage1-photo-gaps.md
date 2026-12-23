# CR-4: Stage 1 photo gaps that the data owner cannot resolve

Status: ACCEPTED, 2026-12-23, by Tanish (real-data stream owner; the team has no lead).
Scope: which Hrdina trees get RGB views in Stage 1, and how the gaps are reported. Labels,
tomography and the split rules are unchanged.

## Context

The Stage 1 build (`scripts/15_ingest_hrdina.py`, current output `stage1_dataset_v2` in
the private Drive folder) orients photos with the black backpack that lies north of each
tree. Three gaps remain, and Dr Hrdina cannot be contacted to resolve them:

1. **Five pairs of trees share one photo folder** (the same files under two tree IDs).
   Which tree the photos show is unknown.
2. **57 trees show the bag in fewer than 5 photos** (22 in none). In the two checked by
   eye the bag is not in the photos at all, so no person can find north for them.
3. **78 trees show the bag sometimes but got no automatic ring.** Their north passes can
   be marked by hand on contact sheets (`scripts/20_photo_review_sheets.py anchors`).

## Decision

1. The 10 trees of the shared folders get **no views in Stage 1**
   (`unusable_reason = photos_shared_with_another_tree`). Guessing an owner would put
   identical images under two IDs, which can leak across splits. They stay in the tree
   and tomography tables.
2. The 57 trees without a usable bag get **no views in Stage 1**. Views with an unknown
   absolute bearing are not mixed into the main set. A later experiment may add them with
   relative bearings, but only under a new CR, reported as a separate sensitivity run.
3. The 78 trees are **reviewed by hand** (north frames in `manual_anchors.csv`, with the
   reviewer named). Their views carry `azimuth_from_manual_ring0`, so every analysis can be
   rerun without them. First pass (2026-12-23, agent for Tanish): looser pass settings gave
   a candidate turn for 14 trees; only the 4 whose north frames are passes seen in the
   photos (bag at the bottom centre) were accepted. For the other 74, a scan of every
   photo for a dark object at the bottom centre found the bag in front of the camera in
   only 1 of the first 8 trees checked by eye, so north cannot be found for them without a
   person. No person is available (2026-12-23), so these 74 trees also get **no views in
   Stage 1**, like the 57 above. Their contact sheets stay in Drive (`anchor_review`) if a
   reviewer becomes available.
4. The selection effect is **reported, not hidden**: `scripts/22_dataset_counts.py` gives
   the labelled trees left out and their decay share per site, and the month coverage is
   in `docs/datasets/hrdina_aidecay.md`.

## Consequences

- Stage 1 covers fewer trees from April, July and September 2022. Results must say so.
- T10 (questions to Dr Hrdina) is closed: no further answers are expected.
- Any change to these rules needs a new CR.
