"""Find the north-marker backpack in Dr Hrdina's 'before marking' photos (P4-T01 helper).

Writes a CSV (tree_id, photo, offset, confidence, image_width, box_y, box_h, box_w) used
by ``scripts/15_ingest_hrdina.py`` to give each photo a camera bearing. ``offset`` is the
backpack centre minus the image centre (the photos are framed on the trunk), as a fraction
of image width; ``box_y`` is the box centre height (0 top, 1 bottom) and ``box_h``/``box_w``
its size, as fractions of the image. A bag with ``box_y`` near 1 lies in front of the
camera. All empty when no backpack is detected.

Needs the optional package ``ultralytics`` (COCO-pretrained YOLO; COCO class 24 =
"backpack"). Run it where the photos are (e.g. Colab with the copied Drive folder), on a
GPU runtime: the default model is the large one, because the nano model missed the bag in
most frames of the 30-tree pilot (18 Dec 2026).

    pip install ultralytics
    python scripts/14_detect_backpack.py --src /content/drive/MyDrive/.../hrdina_AiDecayData \
        --out backpack_detections.csv --resume

Rows are written one whole tree at a time, so an interrupted run never leaves half a tree
in the file; with ``--resume`` the trees already in ``--out`` are skipped.

Exit codes: 0 ok, 2 configuration error.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKPACK_CLASS = 24  # COCO
COLUMNS = ["tree_id", "photo", "offset", "confidence", "image_width", "box_y", "box_h", "box_w"]


def done_trees(path: Path) -> set[str]:
    """Tree IDs already present in an existing output CSV (empty set if none)."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(fh)
        if rows.fieldnames != COLUMNS:
            raise ValueError(f"{path} has columns {rows.fieldnames}, expected {COLUMNS}")
        return {r["tree_id"] for r in rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, type=Path, help="copied AiDecayData folder")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    ap.add_argument("--model", default="yolo11x.pt", help="ultralytics COCO model")
    ap.add_argument("--conf", type=float, default=0.10, help="minimum detection confidence")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU, cpu")
    ap.add_argument(
        "--workers", type=int, default=8, help="threads reading photos (slow network drives)"
    )
    ap.add_argument("--trees", nargs="*", help="only these tree IDs")
    ap.add_argument("--resume", action="store_true", help="skip trees already in --out")
    args = ap.parse_args(argv)

    try:
        import cv2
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
    if args.out.exists() and not args.resume:
        print(f"{args.out} exists: pass --resume to continue it", file=sys.stderr)
        return 2
    try:
        skip = done_trees(args.out) if args.resume else set()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    trees = (
        [_safe_tree_id(t) for t in args.trees]
        if args.trees
        else sorted(p.name.lower() for p in photo_root.iterdir() if p.is_dir())
    )
    model = YOLO(args.model)
    reader = ThreadPoolExecutor(max_workers=max(1, args.workers))
    prefetch = ThreadPoolExecutor(max_workers=1)

    def load(batch: list[Path]) -> list:
        return list(reader.map(lambda p: cv2.imread(str(p)), batch))  # BGR, EXIF-rotated

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists() or args.out.stat().st_size == 0
    n_photos = n_found = 0
    with args.out.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(COLUMNS)
        for tid in trees:
            if tid in skip:
                continue
            photos = before_marking_photos(args.src, tid)
            rows = []
            batches = [photos[i : i + args.batch] for i in range(0, len(photos), args.batch)]
            pending = prefetch.submit(load, batches[0]) if batches else None
            for k, batch in enumerate(batches):
                images = pending.result()
                if k + 1 < len(batches):
                    pending = prefetch.submit(load, batches[k + 1])
                ok = [j for j, im in enumerate(images) if im is not None]
                results = iter(
                    model.predict(
                        [images[j] for j in ok],
                        classes=[BACKPACK_CLASS],
                        conf=args.conf,
                        imgsz=args.imgsz,
                        device=args.device,
                        verbose=False,
                    )
                    if ok
                    else []
                )
                for j, p in enumerate(batch):
                    if j not in ok:
                        rows.append([tid, p.name, "", "", "", "", "", ""])
                        continue
                    res = next(results)
                    height, width = res.orig_shape[:2]
                    offset = conf = box_y = box_h = box_w = ""
                    if res.boxes is not None and len(res.boxes):
                        best = int(res.boxes.conf.argmax())
                        x0, y0, x1, y1 = res.boxes.xyxy[best].tolist()
                        offset = f"{((x0 + x1) / 2) / width - 0.5:.4f}"
                        conf = f"{float(res.boxes.conf[best]):.3f}"
                        box_y = f"{((y0 + y1) / 2) / height:.4f}"
                        box_h = f"{(y1 - y0) / height:.4f}"
                        box_w = f"{(x1 - x0) / width:.4f}"
                        n_found += 1
                    rows.append([tid, p.name, offset, conf, width, box_y, box_h, box_w])
            w.writerows(rows)
            fh.flush()
            n_photos += len(rows)
            print(
                f"{tid}: {len(photos)} photos, {sum(1 for r in rows if r[2])} with a bag",
                flush=True,
            )
    print(f"done: {n_photos} photos, backpack found in {n_found}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
