"""Measure the defect area from ArborSonic 3D pictures (one picture per tree, all scan heights).

Why: Dr Hrdina's ``SharedWithCustomer/Pictures-Tomograms`` folder holds one exported 3D picture
for each Mašťov tree (``NNN.png``, NNN = the sheet's "No."). Most of these trees have no report,
so until now their labels were estimated from raw sound times. Measuring the pictures gives the
device's own tomogram for every one of them.

Method:

* The tomogram colours form one hue ramp, from sound to cavity: green (hue 120°), yellow (60°),
  red (0°/360°), magenta (300°), blue (240°), light blue (180°). No tomogram pixel has a hue
  between 120° and 180°. The ramp position is ``t = (120 - hue) mod 360`` (0 = green ... 300).
* A slice is a connected region of saturated pixels (grid lines, text and background are grey,
  black or white). Slices are ordered bottom first, which is lowest scan height first.
  When two neighbouring slices touch in the picture, the tallest region is cut at its narrowest
  row, but only where that row is clearly narrower than both parts (``split`` flag); a single
  slice is never cut. The lower slice can be partly hidden behind the upper one.
* Defect % of a slice = share of its coloured pixels with ``t >= 60`` (yellow or worse). Checked
  on the 25 Mašťov trees with a report (leave one tree out, the cut-off was always 60): mean
  absolute error 1.5 points per height, 24/25 trees on the same side of 30 %.
* Slices seen almost edge-on (width > 6 x height, usually the top one) get the ``thin`` flag:
  few pixels, so less reliable. Slices whose outline is far from convex (area / convex-hull
  area < 0.9) get ``odd_shape``: in the pictures checked these were sensor positions that put
  one sensor far away, giving a distorted tomogram. If a tree's decision at 30 % would change
  without its thin and odd slices, the picture does not label it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

YELLOW_OR_WORSE = 60.0
THIN_ASPECT = 6.0
ODD_SOLIDITY = 0.9
_SAT, _VAL = 0.25, 0.20


@dataclass(frozen=True)
class PictureSlice:
    pct: float
    area: int
    bbox: tuple[int, int, int, int]  # x, y, width, height
    split: bool
    thin: bool
    solidity: float  # area / convex-hull area of the slice outline; trunk slices are near 1

    @property
    def odd_shape(self) -> bool:
        return self.solidity < ODD_SOLIDITY

    @property
    def doubtful(self) -> bool:
        return self.thin or self.odd_shape


def ramp_position(hue_deg: np.ndarray) -> np.ndarray:
    """0 = green (sound) ... 60 yellow ... 120 red ... 240 blue ... 300 light blue."""
    return np.mod(120.0 - np.asarray(hue_deg, dtype=np.float64), 360.0)


def _hsv(rgb: np.ndarray):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2HSV_FULL)
    hsv = hsv.astype(np.float32)
    return hsv[..., 0] * 360.0 / 256.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0


def _components(mask: np.ndarray, min_frac: float) -> list[np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if not len(areas):
        return []
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_frac * areas.sum()]
    return [lab == i for i in keep]


def _solidity(comp: np.ndarray) -> float:
    cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(cnt))
    return float(cv2.contourArea(cnt) / hull) if hull > 0 else 0.0


def _tallness(comp: np.ndarray) -> float:
    ys, xs = np.nonzero(comp)
    return (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)


def _split_at_waist(comp: np.ndarray, margin: float = 0.15, max_waist: float = 0.85):
    rows = comp.sum(axis=1).astype(float)
    ys = np.nonzero(rows)[0]
    y0, y1 = ys[0], ys[-1]
    lo, hi = int(y0 + margin * (y1 - y0)), int(y1 - margin * (y1 - y0))
    if hi <= lo:
        return None
    smooth = np.convolve(rows, np.ones(5) / 5, mode="same")
    cut = lo + int(np.argmin(smooth[lo:hi]))
    # a real junction is narrower than both slices; one slice alone has no such waist
    if not lo < cut < hi - 1:
        return None
    if smooth[cut] > max_waist * min(smooth[y0:cut].max(), smooth[cut : y1 + 1].max()):
        return None
    top, bottom = comp.copy(), comp.copy()
    top[cut:] = False
    bottom[:cut] = False
    if not top.any() or not bottom.any():
        return None
    return top, bottom


def measure(
    rgb: np.ndarray, expected: int, min_frac: float = 0.03, cut_off: float = YELLOW_OR_WORSE
) -> list[PictureSlice]:
    """Slices of one picture, bottom (lowest height) first. May return fewer than expected."""
    hue, sat, val = _hsv(rgb)
    coloured = (sat > _SAT) & (val > _VAL)
    closed = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    comps = _components(closed.astype(bool), min_frac)
    split = False
    while 0 < len(comps) < expected:
        i = max(range(len(comps)), key=lambda j: _tallness(comps[j]))
        parts = _split_at_waist(comps[i])
        if parts is None:
            break
        comps = comps[:i] + list(parts) + comps[i + 1 :]
        split = True
    out = []
    for comp in comps:
        px = comp & coloured
        if not px.any():
            continue
        ys, xs = np.nonzero(px)
        w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        t = ramp_position(hue[px])
        out.append(
            (
                ys.mean(),
                PictureSlice(
                    pct=float((t >= cut_off).mean() * 100.0),
                    area=int(px.sum()),
                    bbox=(int(xs.min()), int(ys.min()), w, h),
                    split=split,
                    thin=w > THIN_ASPECT * h,
                    solidity=_solidity(comp),
                ),
            )
        )
    out.sort(key=lambda p: -p[0])
    return [s for _, s in out]


def read_rgb(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def picture_labels(
    pictures: Path | str,
    numbers: dict[str, int],
    heights: dict[str, list[float | None]],
    threshold_pct: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Labels from pictures named by the sheet number (``042.png``).

    ``numbers``: tree_id -> sheet "No."; ``heights``: tree_id -> scan heights (cm) from its
    ``.f3d``. A tree is labelled when the number of slices equals its number of heights, or
    when fewer slices are drawn (no cut made) and those alone reach the threshold
    (``missing_slices``; their heights are then unknown).
    Returns (labels in the labels-table columns, one row per slice, problems).
    """
    folder = Path(pictures)
    labels, slices, problems = [], [], []
    for tid, no in sorted(numbers.items()):
        f = folder / f"{int(no):03d}.png"
        if not f.exists():
            continue
        hs = heights.get(tid) or []
        if not hs:
            problems.append(f"{tid}: picture {f.name} but no scan heights")
            continue
        found = measure(read_rgb(f), expected=len(hs))
        missing = len(found) < len(hs) and found and not any(s.split for s in found)
        if missing and max(s.pct for s in found) >= threshold_pct:
            # some heights were drawn without a tomogram (outline only); the slices shown
            # already reach the threshold, so the tree is decayed whatever the others hold
            order: list[float | None] = [None] * len(found)
        elif len(found) != len(hs):
            problems.append(f"{tid}: {len(found)} slices in {f.name}, {len(hs)} heights in .f3d")
            continue
        else:
            known = [h for h in hs if h is not None]
            order = sorted(known) if len(known) == len(hs) else hs
        top = max(s.pct for s in found)
        clean = [s.pct for s in found if not s.doubtful]
        if clean and (max(clean) >= threshold_pct) != (top >= threshold_pct):
            problems.append(f"{tid}: decision at {threshold_pct:g} % rests on a thin or odd slice")
            continue
        for h, s in zip(order, found, strict=True):
            slices.append(
                {"tree_id": tid, "picture": f.name, "height_cm": h, "pct": round(s.pct, 1),
                 "area_px": s.area, "split": s.split, "thin": s.thin,
                 "solidity": round(s.solidity, 3), "odd_shape": s.odd_shape}  # fmt: skip
            )
        flags = {"split" for s in found if s.split} | {"thin" for s in found if s.thin}
        flags |= {"odd_shape" for s in found if s.odd_shape}
        flags = sorted(flags | ({"missing_slices"} if missing else set()))
        labels.append(
            {
                "tree_id": tid,
                "label_source": "picture",
                "defect_max_pct": round(top, 1),
                "y30": float(top >= threshold_pct),
                "layers_height_m_pct": " ".join(
                    f"{'?' if h is None else f'{h / 100:g}'}m:{s.pct:.1f}"
                    for h, s in zip(order, found, strict=True)
                ),
                "picture_flags": ";".join(flags),
            }
        )
    lab_cols = ["tree_id", "label_source", "defect_max_pct", "y30", "layers_height_m_pct"]
    slice_cols = ["tree_id", "picture", "height_cm", "pct", "area_px", "split", "thin"]
    slice_cols += ["solidity", "odd_shape"]
    return (
        pd.DataFrame(labels, columns=lab_cols + ["picture_flags"]),
        pd.DataFrame(slices, columns=slice_cols),
        problems,
    )
