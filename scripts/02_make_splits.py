"""CLI wrapper to generate deterministic outer CV splits (block5 + lowo)."""

from __future__ import annotations

import argparse
import sys

from treescreen.common.config import ConfigError, load_config
from treescreen.common.manifest import compute_data_root_fingerprint
from treescreen.data.loaders import TreeDataset
from treescreen.data.splits import make_outer_splits, save_splits_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic grouped CV splits.")
    parser.add_argument(
        "--config",
        default="configs/paths.yaml",
        help="Path to paths.yaml configuration file (default: configs/paths.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Base random seed for deterministic split generation (default: 12345).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config, require_data_root_exists=True)
    except ConfigError as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        return 2

    ds = TreeDataset.from_config(cfg)
    try:
        block5 = make_outer_splits(ds.trees, ds.labels, kind="block5", seed=args.seed)
        lowo = make_outer_splits(ds.trees, ds.labels, kind="lowo", seed=args.seed)
    except ValueError as exc:
        print(f"SPLIT GENERATION FAILED: {exc}", file=sys.stderr)
        return 1

    fingerprint = compute_data_root_fingerprint(cfg.data_root)
    out_file = cfg.data_root / "splits" / f"splits_{cfg.dataset.schema_version}_{args.seed}.json"
    save_splits_json(out_file, block5=block5, lowo=lowo, data_root_fingerprint=fingerprint)

    print(f"Wrote splits to: {out_file}")
    print(
        f"Eligible supervised: {len(block5.eligible_supervised)} | "
        f"Unlabelled: {len(block5.unlabelled_tree_ids)} | "
        f"Ineligible: {len(block5.ineligible_tree_ids)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
