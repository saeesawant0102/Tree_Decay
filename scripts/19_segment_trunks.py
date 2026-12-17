"""CLI (V1, run by Tanish at I1): write one trunk mask per view with segmentation v2.

Usage (Colab or a local machine with the SAM weights):
    python scripts/19_segment_trunks.py --root <dataset root> --config configs/features_park.yaml
        [--views all|outlined] [--limit-trees N] [--overwrite]

Writes ``interim/masks/<backend>/<tree_id>/<view_id>_trunk.png`` and adds rows with
``source = auto:<backend>`` to ``<root>/masks.csv``; a per-view log (method, score, notes)
goes to ``interim/masks/<backend>/segmentation_log.csv`` (keep it in Drive).
Views that already have a mask are skipped unless --overwrite (so a Colab run can resume).
Exit 0 ok; 1 some views failed or no trunk found in some views; 2 configuration error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from treescreen.common.config import ConfigError
from treescreen.data.loaders import TreeDataset
from treescreen.features.config import load_feature_config
from treescreen.features.segmentation import build_segmenter
from treescreen.interfaces import formats as F
from treescreen.interfaces.masks import auto_mask_relpath, read_mask, write_mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Segment trunks (V1) for every view.")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--config", default="configs/features_park.yaml")
    ap.add_argument(
        "--views",
        choices=("all", "outlined"),
        default="all",
        help="'outlined' = only views with a manual outline in masks.csv",
    )
    ap.add_argument("--limit-trees", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--provenance", default=None, help="default: from the dataset")
    args = ap.parse_args(argv)
    try:
        cfg = load_feature_config(args.config)
        seg = build_segmenter(cfg, args.root)
    except (ConfigError, FileNotFoundError, ImportError) as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        return 2
    backend = cfg.segmentation.backend
    ds = TreeDataset.from_root(args.root)
    prov = args.provenance or str(ds.trees["data_provenance"].iloc[0])
    views = ds.views[
        ds.views["view_available"].astype(bool) & ds.views["is_primary_session"].astype(bool)
    ]
    idx_path = args.root / F.MASKS.file
    index = (
        F.read_csv(idx_path, F.MASKS)
        if idx_path.exists()
        else pd.DataFrame(columns=F.MASKS.column_names())
    )
    if args.views == "outlined":
        outlined = set(index.loc[index["source"].astype(str).str.startswith("manual:"), "view_id"])
        views = views[views["view_id"].astype(str).isin(outlined)]
    if args.limit_trees:
        keep = sorted(views["tree_id"].astype(str).unique())[: args.limit_trees]
        views = views[views["tree_id"].astype(str).isin(keep)]

    source = f"auto:{backend}"
    new_rows, log_rows, failures = [], [], 0
    for r in views.sort_values(["tree_id", "view_slot"]).itertuples(index=False):
        tid, vid = str(r.tree_id), str(r.view_id)
        rel = auto_mask_relpath(backend, tid, vid)
        if (args.root / rel).exists() and not args.overwrite:
            m = read_mask(args.root / rel)
            new_rows.append(
                {
                    "tree_id": tid,
                    "view_id": vid,
                    "source": source,
                    "mask_path": rel,
                    "height": m.shape[0],
                    "width": m.shape[1],
                    "data_provenance": prov,
                }
            )
            continue
        try:
            rgb = ds.load_rgb(vid)
            masks = seg.segment(rgb, tree_id=tid, view_id=vid)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            failures += 1
            log_rows.append({"tree_id": tid, "view_id": vid, "ok": False, "notes": f"error:{exc}"})
            continue
        ok = bool(masks.trunk.any())
        log_rows.append({"tree_id": tid, "view_id": vid, "ok": ok, "notes": ";".join(masks.notes)})
        if not ok:
            failures += 1
            continue
        write_mask(args.root / rel, masks.trunk)
        new_rows.append(
            {
                "tree_id": tid,
                "view_id": vid,
                "source": source,
                "mask_path": rel,
                "height": masks.trunk.shape[0],
                "width": masks.trunk.shape[1],
                "data_provenance": prov,
            }
        )

    new = pd.DataFrame(new_rows, columns=F.MASKS.column_names())
    if not index.empty:
        stale = index.set_index(["view_id", "source"]).index.isin(
            new.set_index(["view_id", "source"]).index
        )
        new = pd.concat([index[~stale], new], ignore_index=True)
    new = new.sort_values(["tree_id", "view_id", "source"]).reset_index(drop=True)
    errs = F.validate_masks_index(new, root=args.root)
    if errs:
        print("masks.csv would be invalid:\n  " + "\n  ".join(errs[:10]), file=sys.stderr)
        return 1
    F.write_csv(new, idx_path)
    if log_rows:
        log_path = args.root / "interim" / "masks" / backend / "segmentation_log.csv"
        F.write_csv(pd.DataFrame(log_rows), log_path)
    done = int((new["source"] == source).sum())
    print(f"{done} view(s) have {source} masks; {failures} view(s) failed or had no trunk.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
