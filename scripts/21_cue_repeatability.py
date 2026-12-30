"""CLI (V4): repeatability of each cue across 6-view draws (e.g. photo rings 0, 1, 2).

Make one feature folder per draw first (scripts/15_ingest_hrdina.py --ring k, then 19 and 03), then:
    python scripts/21_cue_repeatability.py --draw ring0=<features dir> --draw ring1=<dir>
        --out <report.csv>

The report holds only per-cue aggregates (ICC, SDs, counts); it is safe to share.
Exit 0 ok; 2 bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from treescreen.features.cue_repeatability import cue_repeatability
from treescreen.interfaces import formats as F


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cue repeatability across view draws.")
    ap.add_argument("--draw", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    draws, cue_set = {}, None
    for item in args.draw:
        if "=" not in item:
            print(f"ERROR: --draw must be NAME=DIR, got {item!r}", file=sys.stderr)
            return 2
        name, d = item.split("=", 1)
        d = Path(d)
        try:
            man = F.read_json(d / "feature_manifest.json")
            fv = pd.read_parquet(d / "features_views.parquet")
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        errs = F.validate_feature_views(fv, man)
        if errs:
            print(f"ERROR: draw {name} invalid:\n  " + "\n  ".join(errs[:5]), file=sys.stderr)
            return 2
        if cue_set not in (None, man["cue_set"]):
            print("ERROR: all draws must use the same cue set", file=sys.stderr)
            return 2
        cue_set = man["cue_set"]
        draws[name] = fv
    if len(draws) < 2:
        print("ERROR: give at least two --draw folders", file=sys.stderr)
        return 2
    report = cue_repeatability(draws, F.CUE_SETS[cue_set])
    F.write_csv(report, args.out)
    print(report.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
