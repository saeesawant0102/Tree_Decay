"""CLI wrapper to validate a dataset root against schema 0.1.0-provisional."""

from __future__ import annotations

import argparse
import sys

from treescreen.common.config import ConfigError, load_config
from treescreen.data.validate import validate_dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Urban Tree Decay dataset root.")
    parser.add_argument(
        "--config",
        default="configs/paths.yaml",
        help="Path to paths.yaml configuration file (default: configs/paths.yaml).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config, require_data_root_exists=True)
    except ConfigError as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        return 2

    report = validate_dataset(cfg.data_root, cfg.dataset)
    print(f"Validation status: {report.status}")
    print(f"Summary: {report.summary}")

    if report.warnings:
        print(f"Warnings ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"  [WARN] {w}")

    if report.errors:
        print(f"Errors ({len(report.errors)}):", file=sys.stderr)
        for e in report.errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
