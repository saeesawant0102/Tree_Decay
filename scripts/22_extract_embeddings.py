"""CLI (V5, run on Colab/Tanish's machine at I1): DINOv2 embeddings of masked trunk crops.

Usage:
    python scripts/22_extract_embeddings.py --root <dataset root> --masks-dir interim/masks/sam
        --out <bundle>/embeddings [--model dinov2_vits14] [--device cuda] [--batch-size 32]
        [--cache-dir <Drive folder>]

Uses primary-session views that have a trunk mask in --masks-dir. Writes embeddings.parquet
and embedding_manifest.json (Step 0 format); the cache lets an interrupted run resume.
Exit 0 ok; 1 no view had a mask; 2 bad input or the model could not be loaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from treescreen.data.loaders import TreeDataset
from treescreen.features.embeddings import (
    EmbeddingExtractor,
    TorchHubDinoV2,
    ViewItem,
    write_embeddings,
)
from treescreen.interfaces.masks import read_mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract trunk-crop embeddings (V5).")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--masks-dir", default="interim/masks/sam")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cache-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    try:
        backbone = TorchHubDinoV2(args.model, args.device)
    except (ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"ERROR: could not load {args.model}: {exc}", file=sys.stderr)
        return 2
    return run(
        args.root,
        args.masks_dir,
        args.out,
        backbone,
        args.batch_size,
        args.cache_dir,
        weights=f"torch.hub facebookresearch/dinov2:{args.model}",
    )


def run(
    root: Path,
    masks_dir: str,
    out: Path,
    backbone,
    batch_size: int,
    cache_dir: Path | None,
    *,
    weights: str,
) -> int:
    ds = TreeDataset.from_root(root)
    prov = str(ds.trees["data_provenance"].iloc[0])
    views = ds.views[
        ds.views["view_available"].astype(bool) & ds.views["is_primary_session"].astype(bool)
    ]
    items = []
    for r in views.sort_values(["tree_id", "view_slot"]).itertuples(index=False):
        mpath = root / masks_dir / str(r.tree_id) / f"{r.view_id}_trunk.png"
        if not mpath.exists():
            continue
        items.append(
            ViewItem(
                str(r.tree_id),
                str(r.view_id),
                int(r.view_slot),
                lambda v=str(r.view_id), m=mpath: (ds.load_rgb(v), read_mask(m)),
            )
        )
    if not items:
        print(f"No view has a trunk mask in {root / masks_dir}.", file=sys.stderr)
        return 1
    ex = EmbeddingExtractor(backbone, cache_dir=cache_dir, batch_size=batch_size)
    df = ex.extract(items, prov)
    try:
        write_embeddings(out, df, ex.manifest(prov, weights))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    s = ex.stats
    print(
        f"{len(df)} embeddings ({backbone.name}, dim {backbone.dim}) -> {out} | "
        f"computed {s.computed}, "
        f"from cache {s.cached}, empty masks skipped {s.skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
