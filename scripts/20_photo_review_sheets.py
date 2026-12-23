"""Contact sheets for the photo checks (T3/T4): anchor review and selected-view QC.

Mode ``anchors`` (before the dataset build): one sheet per tree with every before-marking
photo in capture order, its frame number, and the detected backpack position (red tick =
bag in front of the camera, blue tick = bag behind or beside the trunk; red frame = a
detected anchor). Trees whose detections give no complete ring are listed in
``manual_anchors_template.csv``; a reviewer fills in the frames where the bag lies right in
front of the camera at the bottom centre (camera due north) and the walking direction, and
passes the file to ``scripts/15_ingest_hrdina.py --manual-anchors``.

    python scripts/20_photo_review_sheets.py anchors --src <AiDecayData> \
        --detections backpack_detections.csv --out <review folder>

Mode ``views`` (after the build): one sheet per tree with the six chosen views, slot and
bearing, for the 30-tree visual check.

    python scripts/20_photo_review_sheets.py views --root <dataset root> --out <folder> \
        --sample 30 --seed 20261218

Sheets contain photos of the real trees: write them only to the private Drive folder.
Exit codes: 0 ok, 2 configuration error.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from treescreen.data.hrdina import (  # noqa: E402
    NEAR_BAG_MIN_Y,
    PHOTO_DIR,
    assign_azimuths,
    before_marking_photos,
)

THUMB_W = 180
LABEL_H = 18
TEMPLATE_COLUMNS = [
    "tree_id",
    "north_frames",
    "direction",
    "reviewer",
    "note",
    "detected_anchors",
    "n_photos",
]


def thumbnail(path: Path, width: int = THUMB_W) -> Image.Image:
    """EXIF-corrected thumbnail; decodes JPEGs at reduced size for speed."""
    with Image.open(path) as im:
        im.draft("RGB", (max(1, im.width // 8), max(1, im.height // 8)))
        im = ImageOps.exif_transpose(im).convert("RGB")
        h = max(1, round(width * im.height / im.width))
        return im.resize((width, h), Image.BILINEAR)


def tree_sheet(
    photos: list[Path],
    offsets: np.ndarray,
    anchors: list[int],
    near: np.ndarray | None = None,
    cols: int = 10,
    kinds: list[str] | None = None,
) -> Image.Image:
    """Grid of all frames with frame numbers and backpack marks.

    Red tick = bag in front of the camera, blue = bag behind or beside the trunk. Framed
    cells are detected passes: N = camera due north, S = due south.
    """
    kind_of = dict(zip(anchors, kinds or ["?"] * len(anchors), strict=False))
    with ThreadPoolExecutor(max_workers=8) as pool:  # network drives are slow per file
        thumbs = list(pool.map(thumbnail, photos))
    cell_h = max(t.height for t in thumbs) + LABEL_H
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * THUMB_W, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(thumbs):
        x, y = (i % cols) * THUMB_W, (i // cols) * cell_h
        sheet.paste(t, (x, y + LABEL_H))
        off = offsets[i] if i < len(offsets) else np.nan
        is_near = bool(near[i]) if near is not None and i < len(near) else False
        label = f"{i}"
        if np.isfinite(off):
            label += f"  {'front' if is_near else 'back'} {off:+.2f}"
            bx = x + int((0.5 + off) * THUMB_W)
            colour = "red" if is_near else "blue"
            draw.line([(bx, y + LABEL_H), (bx, y + LABEL_H + 14)], fill=colour, width=3)
        if i in kind_of:
            draw.rectangle(
                [x, y + LABEL_H, x + THUMB_W - 1, y + cell_h - 1], outline="red", width=4
            )
            label += f"  {kind_of[i]}-PASS"
        draw.text((x + 3, y + 3), label, fill="black")
    return sheet


def run_anchors(args: argparse.Namespace) -> int:
    if not (args.src / PHOTO_DIR).is_dir():
        print(f"not found: {args.src / PHOTO_DIR}", file=sys.stderr)
        return 2
    dets = pd.read_csv(args.detections, dtype={"tree_id": str, "photo": str})
    dets["tree_id"] = dets["tree_id"].str.lower()
    trees = args.trees or sorted(dets["tree_id"].unique())
    args.out.mkdir(parents=True, exist_ok=True)
    template = []
    for tid in trees:
        photos = before_marking_photos(args.src, tid)
        if not photos:
            continue
        d = dets[dets.tree_id == tid].set_index("photo")
        off = np.array(
            [pd.to_numeric(d["offset"].get(p.name, np.nan), errors="coerce") for p in photos],
            dtype=float,
        )
        near = np.zeros(len(photos), dtype=bool)
        if "box_y" in d.columns:
            by = np.array(
                [pd.to_numeric(d["box_y"].get(p.name, np.nan), errors="coerce") for p in photos],
                dtype=float,
            )
            near = np.isfinite(by) & (by >= NEAR_BAG_MIN_Y)
        ra = assign_azimuths(off, near=near)
        resolved = bool((ra.ring == 0).any())
        if resolved and not args.all:
            continue
        n_bags = int(np.isfinite(off).sum())
        drawn = n_bags >= args.min_detections
        if drawn:  # a sheet costs a read of every photo: skip trees where the bag is not seen
            sheet = tree_sheet(photos, off, ra.anchors, near, kinds=ra.anchor_kinds)
            sheet.save(args.out / f"{tid}_frames.jpg", quality=85)
        if not resolved:
            notes = list(ra.notes)
            if not drawn:
                notes.append(f"bag detected in only {n_bags} photos: no sheet drawn")
            template.append(
                {
                    "tree_id": tid,
                    "north_frames": "",
                    "direction": "",
                    "reviewer": "",
                    "note": "; ".join(notes),
                    "detected_anchors": ";".join(
                        f"{k}{a}" for a, k in zip(ra.anchors, ra.anchor_kinds, strict=False)
                    ),
                    "n_photos": len(photos),
                }
            )
        print(f"{tid}: {'ring found' if resolved else 'needs review'}", flush=True)
    with (args.out / "manual_anchors_template.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TEMPLATE_COLUMNS)
        w.writeheader()
        w.writerows(template)
    (args.out / "HOW_TO_REVIEW.txt").write_text(
        "For each tree in manual_anchors_template.csv open <tree_id>_frames.jpg.\n"
        "north_frames: frame numbers where the black backpack lies right in front of the\n"
        "  camera at the bottom centre of the photo (the camera is then due north), separated\n"
        "  by ';', e.g. 0;50 (one per loop round the tree). At least two are needed for a\n"
        "  ring; write 'none' if you cannot find two.\n"
        "direction: +1 if, in the frames just after a north frame, the bag moves to the RIGHT;\n"
        "  -1 if it moves to the LEFT; leave 0 to read it from the detections.\n"
        "Save as manual_anchors.csv and pass it to scripts/15_ingest_hrdina.py --manual-anchors.\n",
        encoding="utf-8",
    )
    print(f"{len(template)} trees need a manual check: {args.out / 'manual_anchors_template.csv'}")
    return 0


def run_views(args: argparse.Namespace) -> int:
    views_csv = args.root / "metadata" / "views.csv"
    if not views_csv.exists():
        print(f"not found: {views_csv}", file=sys.stderr)
        return 2
    views = pd.read_csv(views_csv, dtype={"tree_id": str})
    avail = views[views.view_available.astype(str).str.lower() == "true"]
    trees = sorted(avail.tree_id.unique())
    if args.trees:
        trees = [t for t in trees if t in set(args.trees)]
    elif args.sample and args.sample < len(trees):
        trees = sorted(random.Random(args.seed).sample(trees, args.sample))
    args.out.mkdir(parents=True, exist_ok=True)
    for tid in trees:
        rows = views[views.tree_id == tid].sort_values("view_slot")
        cells = []
        for _, r in rows.iterrows():
            if str(r.view_available).lower() == "true":
                t = thumbnail(args.root / r.rgb_path, 300)
                cap = f"slot {r.view_slot}  az {float(r.azimuth_deg):.0f}"
            else:
                t = Image.new("RGB", (300, 400), "lightgrey")
                cap = f"slot {r.view_slot}  missing"
            cells.append((t, cap))
        h = max(t.height for t, _ in cells) + LABEL_H
        sheet = Image.new("RGB", (300 * len(cells), h), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (t, cap) in enumerate(cells):
            sheet.paste(t, (300 * k, LABEL_H))
            draw.text((300 * k + 3, 3), cap, fill="black")
        sheet.save(args.out / f"{tid}_views.jpg", quality=85)
    with (args.out / "view_check_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tree_id", "views_ok", "problem", "reviewer"])
        w.writerows([[t, "", "", ""] for t in trees])
    print(f"{len(trees)} view sheets written to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("anchors")
    a.add_argument("--src", required=True, type=Path)
    a.add_argument("--detections", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--trees", nargs="*")
    a.add_argument("--all", action="store_true", help="also draw trees that already have a ring")
    a.add_argument(
        "--min-detections",
        type=int,
        default=0,
        help="draw a sheet only when the bag was detected in at least this many photos "
        "(the tree is still listed in the template)",
    )
    v = sub.add_parser("views")
    v.add_argument("--root", required=True, type=Path)
    v.add_argument("--out", required=True, type=Path)
    v.add_argument("--trees", nargs="*")
    v.add_argument("--sample", type=int, default=30)
    v.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args(argv)
    return run_anchors(args) if args.mode == "anchors" else run_views(args)


if __name__ == "__main__":
    raise SystemExit(main())
