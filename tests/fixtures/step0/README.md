# Step 0 fake files — SYNTHETIC, NOT REAL DATA

Made by `scripts/18_make_fake_files.py` (`treescreen.interfaces.fake`). Every value is
invented, tree IDs included. Formats: `docs/interfaces.md`. A weak signal is injected on
purpose so models can be smoke-tested; it says nothing about real trees.

24 trees (FAKE001–FAKE024), 2 sites, 8 groups of 3; FAKE024 is `uncertain` and therefore
not in `folds.csv`; FAKE007 has no DBH; FAKE005 has an invalid lean fit. Folds: 2 repeats ×
4 outer folds × 2 inner folds (the real plan uses 5 × 5 × 4).
