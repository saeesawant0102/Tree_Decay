# Trunk outline guide (Step 0.3)

> **For:** Tanish (T11: 40 trees × 3 views = 120 outlines) and anyone who draws check outlines later.
> **Purpose:** the outlines are the reference for scoring automatic trunk segmentation (IoU by site and view, V2/I1). Everyone must draw the same thing, so the rules below are strict.
> **Privacy:** the photos never leave Drive or the annotator's computer. The tool runs offline. Outlines and masks stay in Drive and are never committed to Git.

## 1. Tool

**LabelMe** (free, open source, runs offline, saves one JSON file per photo).

```powershell
pip install labelme
labelme <folder with the photos> --output <outlines folder>\<tree_id> --nodata --autosave --labels trunk,occluder,defect
```

* `--nodata` keeps the photo out of the JSON (smaller files, no copy of the image).
* Use **Create Polygons** only (no rectangles, circles or brushes).
* Open the photos from the **dataset copy** (`raw/rgb/...` made by `scripts/15_ingest_hrdina.py`), not from the original phone folders, so the image size matches the masks.

## 2. Which views

* 40 trees spread over sites, months and leaf types (Tanish picks them; record the list in the Drive run log).
* For each tree: view slots **0, 2 and 4** (0°, 120°, 240°).
* If one of these views is missing or unusable, use the next slot (1, 3 or 5) and note it.
* **Do not look at labels, tomograms, severity or notes while drawing.** The outline must not depend on whether the tree is decayed.

## 3. What counts as trunk (label `trunk`)

Draw one polygon around the **visible bark of the main stem**:

| Include | Exclude |
|---|---|
| The main stem from where it meets the ground (leaf litter, soil, wood chips) | Ground, roots lying flat on the ground beyond the visible flare |
| Root flare and buttresses that rise above the ground (needed for β) | Other trees, including stems behind or beside the main one |
| Bark, cracks, wounds, cavity openings, fungal fruiting bodies attached to the stem | Ropes, nets, platforms, fences, tags, signs, sensors, people, the backpack |
| Moss, lichen and thin ivy stems lying flat on the bark | Leaves and twigs standing off the bark; climbing-plant foliage |
| Up to the **first major fork** (a branch thicker than ⅓ of the stem), or to the image edge if no fork is visible | Branches and anything above the first major fork |

* **Multi-stemmed trees:** outline only the stem that was scanned (the one in the middle of the photo, where the photographer walked around).
* **Edges:** follow the bark edge closely (within about 2–3 px at full resolution). Zoom in. Where the edge is blurred, draw through the middle of the blur.
* **Image border:** if the trunk leaves the frame, run the polygon along the image edge.

## 4. Things in front of the trunk (label `occluder`)

If something crosses in front of the trunk (rope, branch, person, sign), draw the trunk polygon **as if it were not there**. Then add a separate `occluder` polygon around the covering object, limited to where it overlaps the trunk. The converter subtracts occluders from the trunk. Do not draw occluders that do not touch the trunk.

## 5. Visible defects (label `defect`, optional)

Optional for T11 (needed later for cue `a`, DR-45): polygons around cavity openings, fungal fruiting bodies, open wounds and dead bark without bark cover. Draw only what is clearly visible. Defects outside the trunk polygon are ignored.

## 6. File names and folders

```text
<outlines>/<tree_id>/<view_id>.json          LabelMe output, one file per view (name = view_id)
```

Convert to masks (in Drive, inside the dataset root):

```powershell
python scripts/17_outlines_to_masks.py --outlines <outlines> --root <dataset root> --annotator tanish
```

This writes `annotations/masks/<tree_id>/<view_id>_trunk.png` (and `_cue.png` when defects exist) and updates `masks.csv` with `source = manual:tanish`. It refuses files whose name does not start with the tree ID, or whose size differs from the dataset photo. It exits with code 1 and lists every failed file, and never writes a mask for a failed file.

## 7. Checks before handing over

1. Open 5 random masks over their photos (the Phase 2 QC overlay in `treescreen.features.viz` works) and check edges and occluders.
2. **Repeat 10 outlines a week later**, without looking at the first ones, and report the IoU between the two drawings (`treescreen.features.repeatability.iou`). This shows how exact a human outline is, which is useful when the analysis plan sets the segmentation quality bar (V7, Gate 2).
3. Share only counts and IoU summaries outside Drive.

## 8. Time

About 2–4 minutes per view with zooming: roughly 5–8 hours for 120 views. Split it over sessions; tiredness makes edges sloppy.
