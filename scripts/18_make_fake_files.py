"""CLI: write the Step 0 fake files (every format, synthetic only).

Usage:
    python scripts/18_make_fake_files.py --out tests/fixtures/step0
The output folder must be empty or absent (the script never deletes files).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from treescreen.interfaces.fake import write_fake_bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write Step 0 fake files.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        print(f"ERROR: {args.out} is not empty; choose an empty folder.", file=sys.stderr)
        return 2
    root = write_fake_bundle(args.out, seed=args.seed)
    print(f"*** SYNTHETIC DATA — NOT REAL ***  Fake files written to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
