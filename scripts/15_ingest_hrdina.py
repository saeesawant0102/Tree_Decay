"""Convert Dr Hrdina's AiDecayData into a project dataset root (P4-T01, real data).

    python scripts/15_ingest_hrdina.py --src <AiDecayData copy> --labels hrdina_tree_labels.csv \
        --detections backpack_detections.csv [--manual-anchors manual_anchors.csv] \
        --out <new empty data root>
    python scripts/01_validate_dataset.py   # with TREESCREEN_DATA_ROOT=<data root>

Exit codes: 0 ok, 1 output written but some trees had problems (see report), 2 config error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from treescreen.data.hrdina import build_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--detections", type=Path)
    ap.add_argument(
        "--manual-anchors",
        type=Path,
        help="reviewed north anchors (scripts/20_photo_review_sheets.py writes the template)",
    )
    ap.add_argument(
        "--exclude-photos",
        type=Path,
        help="CSV tree_id,photo[,reason]: photos never to use as views (e.g. the ID sheet)",
    )
    ap.add_argument("--ring", type=int, default=0, help="which photo ring to take views from")
    ap.add_argument("--label-aggregation", choices=["max", "near_1.3m"], default="max")
    ap.add_argument("--link-images", action="store_true", help="symlink instead of copying")
    args = ap.parse_args(argv)
    for p in (args.src, args.labels, *([args.manual_anchors] if args.manual_anchors else [])):
        if not p.exists():
            print(f"not found: {p}", file=sys.stderr)
            return 2
    try:
        rep = build_dataset(
            args.src,
            args.labels,
            args.out,
            detections_csv=args.detections,
            manual_anchors_csv=args.manual_anchors,
            exclude_photos_csv=args.exclude_photos,
            ring_index=args.ring,
            label_aggregation=args.label_aggregation,
            copy_images=not args.link_images,
        )
    except (FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    views = pd.read_csv(args.out / "metadata" / "views.csv", dtype=str)
    by_source = views["image_quality_flag"].fillna("unavailable").value_counts().to_dict()
    summary = {
        "trees": rep.trees,
        "tomographed": rep.tomographed,
        "trees_with_views": rep.trees_with_views,
        "views_available": rep.views_available,
        "labels_without_tree_record": rep.skipped_labels,
        "trees_with_notes": len(rep.tree_notes),
        "views_by_azimuth_source": {k: int(v) for k, v in sorted(by_source.items())},
    }
    print(json.dumps(summary, indent=2))
    (args.out / "ingest_report.json").write_text(
        json.dumps({**summary, "tree_notes": rep.tree_notes}, indent=2), encoding="utf-8"
    )
    return 1 if rep.tree_notes else 0


if __name__ == "__main__":
    raise SystemExit(main())
