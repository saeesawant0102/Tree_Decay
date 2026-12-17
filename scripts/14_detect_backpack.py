"""Find the north-marker backpack in Dr Hrdina's 'before marking' photos (P4-T01 helper).

Writes a CSV (tree_id, photo, offset, confidence, image_width) used by
``scripts/15_ingest_hrdina.py`` to give each photo a camera bearing. ``offset`` is the
backpack centre minus the image centre (the photos are framed on the trunk), as a fraction
of image width; empty when no backpack is detected.

Needs the optional package ``ultralytics`` (COCO-pretrained YOLO; COCO class 24 =
"backpack"). Run it where the photos are (e.g. Colab with the copied Drive folder):

    pip install ultralytics
    python scripts/14_detect_backpack.py --src /content/drive/MyDrive/.../hrdina_AiDecayData \
        --out backpack_detections.csv

Exit codes: 0 ok, 2 configuration error.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

BACKPACK_CLASS = 24  # COCO


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, type=Path, help="copied AiDecayData folder")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    ap.add_argument("--model", default="yolo11n.pt", help="ultralytics COCO model")
    ap.add_argument("--conf", type=float, default=0.15, help="minimum detection confidence")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--trees", nargs="*", help="only these tree IDs")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed: pip install ultralytics", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from treescreen.data.hrdina import PHOTO_DIR, _safe_tree_id, before_marking_photos

    photo_root = args.src / PHOTO_DIR
    if not photo_root.is_dir():
        print(f"not found: {photo_root}", file=sys.stderr)
        return 2
    trees = (
        [_safe_tree_id(t) for t in args.trees]
        if args.trees
        else sorted(p.name for p in photo_root.iterdir() if p.is_dir())
    )
    model = YOLO(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_photos = n_found = 0
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tree_id", "photo", "offset", "confidence", "image_width"])
        for tid in trees:
            photos = before_marking_photos(args.src, tid)
            for i in range(0, len(photos), 16):
                batch = photos[i : i + 16]
                results = model.predict(
                    [str(p) for p in batch],
                    classes=[BACKPACK_CLASS],
                    conf=args.conf,
                    imgsz=args.imgsz,
                    verbose=False,
                )
                for p, res in zip(batch, results, strict=True):
                    width = res.orig_shape[1]
                    offset = conf = ""
                    if res.boxes is not None and len(res.boxes):
                        j = int(res.boxes.conf.argmax())
                        x0, _, x1, _ = res.boxes.xyxy[j].tolist()
                        offset = f"{((x0 + x1) / 2) / width - 0.5:.4f}"
                        conf = f"{float(res.boxes.conf[j]):.3f}"
                        n_found += 1
                    w.writerow([tid, p.name, offset, conf, width])
                    n_photos += 1
            print(f"{tid}: {len(photos)} photos", flush=True)
    print(f"done: {n_photos} photos, backpack found in {n_found}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
