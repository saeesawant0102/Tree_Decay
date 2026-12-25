# Stage 1 data counts (for the analysis plan, T9)

Aggregates only, from `scripts/22_dataset_counts.py` on the private build
`stage1_dataset_v3` (2026-12-23, VALID). No tree IDs. Label: `y_30`.

| | Trees | Decayed |
|---|---|---|
| In the workbook | 280 | |
| With a label | 279 | |
| **Usable: 6 oriented views and a label** | **143** | **39** |
| Labelled but left out (no oriented views) | 136 | 48 |

Usable trees by site: Hory 2 (0 decayed), Karlovy-Vary 7 (4), Mastov 74 (26),
lanovy-park 60 (9). Left out by site: Hory 1 (0), Karlovy-Vary 3 (0), Mastov 98 (39),
lanovy-park 34 (9).

- Views: 858, all with an azimuth; 834 from the automatic bag passes, 24 from north
  frames checked by hand (`azimuth_from_manual_ring0`, can be dropped in a sensitivity run).
- Decay is more common among the left-out trees (35 % vs 27 %), mostly in lanovy-park,
  and April, July and September 2022 are under-represented (`docs/datasets/hrdina_aidecay.md`).
  Why trees are left out: `docs/decisions/CR-4-stage1-photo-gaps.md`.
- Trunk reference outlines: 116 views of 40 trees, drawn by an agent
  (`docs/decisions/CR-5-agent-reference-outlines.md`); use them for gross failures only.
