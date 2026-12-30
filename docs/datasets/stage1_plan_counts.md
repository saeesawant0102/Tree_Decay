# Counts for the analysis plan (P-G01, P-C01, P-S01)

Aggregates of the 143 usable trees of build `stage1_dataset_v3` (39 decayed at the 30 % threshold), calculated by Tanish from the private tables and sent to Saee on 30 December 2026. This page only records them; it was not recalculated from the data. Each entry is **trees / decayed trees**.

Because this repository is public, groups of fewer than five trees are pooled, so that no row shows the label of a single tree. The full breakdown stays in the private counts report.

## P-G01: validation groups

31 of the 33 groups contain usable trees. Group size: minimum 1, median 3, maximum 22. The Mašťov groups are survey dates used as a stand-in for location; they have not been checked spatially.

## P-C01: breakdown

| Leaf type | Trees / decayed |
|---|---|
| Broadleaved | 92 / 29 |
| Coniferous | 51 / 10 |

| Label source | Trees / decayed |
|---|---|
| Word report (`protocol`) | 82 / 14 |
| Exported 3D picture | 53 / 21 |
| Stored 2D image | 8 / 4 |

| Genus | Trees / decayed |
|---|---|
| Picea | 50 / 10 |
| Acer | 27 / 7 |
| Fagus | 18 / 2 |
| Fraxinus | 15 / 6 |
| Quercus | 11 / 2 |
| Alnus | 7 / 6 |
| Tilia | 7 / 2 |
| Other (four genera, each under five trees) | 8 / 4 |

| Photo month, 2022 | Trees / decayed |
|---|---|
| April and May | 70 / 11 |
| June | 19 / 7 |
| July | 12 / 5 |
| September | 10 / 4 |
| October | 32 / 12 |

The month comes from the timestamps of the selected photos. Using it as the "survey period" is a proposal the team still has to accept.

## P-S01: sensitivity sets

| Set | Trees / decayed |
|---|---|
| Label threshold 20 % | 143 / 48 |
| Label threshold 40 % | 143 / 22 |
| Word-report labels only | 82 / 14 |
| Labels that depend on a thin or odd picture slice removed (**plan rule**) | 143 / 39 (no label changes) |
| Every tree with any such slice removed (stricter, not the plan rule) | 132 / 34 |
| Known non-standard scan heights removed, two unknown trees kept | 141 / 39 |
| Known non-standard and unknown scan heights removed | 139 / 39 |

## Checks made here

Leaf type, label source, genus and month each add up to 143 trees and 39 decayed trees, before and after pooling.
