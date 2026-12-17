"""Read ArborSonic 3D (.f3d) projects and turn raw time-of-flight data into features.

Why: for 145 Mašťov trees the projects hold raw measurements but no stored tomogram
images or protocol, so no defect-area % existed. These features let a model trained on
trees with known defect % estimate it for the rest (`scripts/16_tof_labels.py`).

What a project contains (observed on the Hrdina AiDecayData files, ArborSonic 5.x):
* ``project.f3d`` inside a zip: XML. Per scan layer: plane height ``Plane_Center/Z`` (cm),
  ``SensorPos_PositionScheme`` (``Irregular`` or ``Circle``), ``SensorPos_SensorCount``,
  ``SensorPos_RawData`` and ``TimeRows`` (one row per tap: travel time in µs to every
  sensor, 0 at the tapped sensor; usually 3 taps per sensor). Layers are delimited by
  ``LayerContent<k>`` names. ``MinT0`` / ``MaxT0`` give the instrument delay range.
* ``Irregular`` raw data for n sensors: distances (cm) from sensor 1 to sensors 2..n, then
  from sensor m+1 (m = n // 2, the opposite one) to all others except 1 and m+1, then
  two settings (2.5, 1.5) that are not distances. ``Circle``: circumference (cm) first.

The tomographic step is a simple straight-ray SIRT on a 32 × 32 grid. It is NOT the
ArborSonic algorithm; its outputs are features for a calibrated model, not a tomogram.
This module mirrors the JavaScript used on 14 Dec 2026 to extract features in the browser;
`analysis/parity_check.py` (outside the repo) compared both on a real tree.
"""

from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALPHAS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
GRID = 32
RAY_SAMPLES = 80
SIRT_ITERS = 60
SIRT_RELAX = 0.8

_LAYER_SPLIT = re.compile(r'<Name t="s" v="LayerContent\d+" />')
_PLANE_CENTER = re.compile(r"<Plane_Center>([\s\S]*?)</Plane_Center>")
_Z_VAL = re.compile(r'<Z t="d" v="([^"]*)"')
_SCHEME = re.compile(r'<SensorPos_PositionScheme t="s" v="([^"]*)"')
_COUNT = re.compile(r'<SensorPos_SensorCount t="i" v="(\d+)"')
_RAW = re.compile(r"<SensorPos_RawData[^>]*>([\s\S]*?)</SensorPos_RawData>")
_ROWS = re.compile(r'<TimeRows t="a">([\s\S]*?)</TimeRows>')
_ROW = re.compile(r'<a t="v">([\s\S]*?)</a>')
_NUM = re.compile(r'v="([-\d.]+)"')


@dataclass
class Layer:
    height_cm: float | None
    scheme: str | None
    n: int
    raw: list[float]
    rows: list[list[int]]


@dataclass
class Project:
    t0_us: float
    layers: list[Layer]


def parse_project_xml(xml: str) -> Project:
    """Parse the XML of ``project.f3d`` into layers (last match in each layer segment)."""
    lo = re.search(r'<MinT0 t="i" v="(\d+)"', xml)
    hi = re.search(r'<MaxT0 t="i" v="(\d+)"', xml)
    t0 = ((int(lo.group(1)) if lo else 0) + (int(hi.group(1)) if hi else 0)) / 2
    layers = []
    for seg in _LAYER_SPLIT.split(xml)[:-1]:
        pcs = _PLANE_CENTER.findall(seg)
        z = [m.group(1) for pc in pcs if (m := _Z_VAL.search(pc))]
        sch = _SCHEME.findall(seg)
        cnt = _COUNT.findall(seg)
        raw = _RAW.findall(seg)
        tr = _ROWS.findall(seg)
        layers.append(
            Layer(
                height_cm=float(z[-1]) if z else None,
                scheme=sch[-1] if sch else None,
                n=int(cnt[-1]) if cnt else 0,
                raw=[float(v) for v in _NUM.findall(raw[-1])] if raw else [],
                rows=(
                    [[int(v) for v in _NUM.findall(r)] for r in _ROW.findall(tr[-1])] if tr else []
                ),
            )
        )
    return Project(t0_us=t0, layers=layers)


def read_f3d(path: Path | str) -> Project:
    """Read an ArborSonic ``.f3d`` file (a zip with ``project.f3d``)."""
    with zipfile.ZipFile(path) as z:
        return parse_project_xml(z.read("project.f3d").decode("utf-8"))


def sensor_positions(scheme: str | None, raw: list[float], n: int) -> np.ndarray | None:
    """Sensor coordinates (cm), shape (n, 2), or None if the scheme is not understood."""
    if scheme == "Irregular" and n >= 4 and len(raw) >= 2 * n - 3:
        m = n // 2
        d1 = raw[: n - 1]
        big_d = d1[m - 1]
        d2 = raw[n - 1 : 2 * n - 3]
        pts = [(0.0, 0.0)]
        j = 0
        for k in range(1, n):
            if k == m:
                pts.append((big_d, 0.0))
                continue
            r1, r2 = d1[k - 1], d2[j]
            j += 1
            x = (r1 * r1 - r2 * r2 + big_d * big_d) / (2 * big_d)
            y = math.sqrt(max(0.0, r1 * r1 - x * x))
            pts.append((x, y if k < m else -y))
        return np.array(pts, dtype=float)
    if scheme == "Circle" and n >= 3 and raw and raw[0] > 0:
        r = raw[0] / (2 * math.pi)
        k = np.arange(n)
        return np.column_stack([r * np.cos(2 * np.pi * k / n), r * np.sin(2 * np.pi * k / n)])
    return None


def _upper_median(values: list[int]) -> float:
    if not values:
        return math.nan
    b = sorted(values)
    return float(b[len(b) >> 1])


def _inside(x: float, y: float, poly: np.ndarray) -> bool:
    c = False
    n = len(poly)
    b = n - 1
    for a in range(n):
        xa, ya = poly[a]
        xb, yb = poly[b]
        if (ya > y) != (yb > y) and x < (xb - xa) * (y - ya) / (yb - ya) + xa:
            c = not c
        b = a
    return c


def layer_features(pos: np.ndarray, rows: list[list[int]], t0: float) -> dict | None:
    """Ray statistics and SIRT low-velocity area fractions for one scan layer."""
    n = len(pos)
    taps: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n)]
    for r in rows:
        if len(r) != n:
            continue
        zeros = [i for i, v in enumerate(r) if v == 0]
        if len(zeros) != 1:
            continue
        s = zeros[0]
        for i, v in enumerate(r):
            if i != s and v > 0:
                taps[s][i].append(v)
    rays = []
    for i in range(n):
        for k in range(i + 1, n):
            t = _upper_median(taps[i][k] + taps[k][i])
            d = math.hypot(*(pos[i] - pos[k]))
            if math.isfinite(t) and t > t0 + 5 and d > 1:
                rays.append((i, k, d, d / (t - t0) * 1e4))
    if len(rays) < n:
        return None
    vs = sorted(r[3] for r in rays)

    def q(p: float) -> float:
        return vs[min(len(vs) - 1, math.floor(p * (len(vs) - 1)))]

    vmax = q(0.95)

    def sep(i: int, k: int) -> int:
        return min(k - i, n - (k - i))

    long_v = [r[3] for r in rays if sep(r[0], r[1]) >= n // 2 - 1]
    short_v = [r[3] for r in rays if sep(r[0], r[1]) == 1]

    # straight-ray SIRT on slowness
    x0, y0 = pos.min(axis=0)
    x1, y1 = pos.max(axis=0)
    cw, ch = (x1 - x0) / GRID, (y1 - y0) / GRID
    mask = np.zeros(GRID * GRID, dtype=bool)
    for gy in range(GRID):
        for gx in range(GRID):
            mask[gy * GRID + gx] = _inside(x0 + (gx + 0.5) * cw, y0 + (gy + 0.5) * ch, pos)
    lengths = []
    for i, k, d, _ in rays:
        cells: dict[int, float] = {}
        dl = d / RAY_SAMPLES
        for s in range(RAY_SAMPLES):
            f = (s + 0.5) / RAY_SAMPLES
            x = pos[i, 0] + f * (pos[k, 0] - pos[i, 0])
            y = pos[i, 1] + f * (pos[k, 1] - pos[i, 1])
            gx = min(GRID - 1, max(0, math.floor((x - x0) / cw)))
            gy = min(GRID - 1, max(0, math.floor((y - y0) / ch)))
            c = gy * GRID + gx
            cells[c] = cells.get(c, 0.0) + dl
        lengths.append(cells)
    slow = np.full(GRID * GRID, 1 / q(0.5))
    times = [d / v for _, _, d, v in rays]
    floor_slow = 1 / (vmax * 1.2)
    for _ in range(SIRT_ITERS):
        num = np.zeros(GRID * GRID)
        den = np.zeros(GRID * GRID)
        for cells, tt in zip(lengths, times, strict=True):
            pred = sum(length * slow[c] for c, length in cells.items())
            total = sum(cells.values())
            res = (tt - pred) / total
            for c, length in cells.items():
                num[c] += length * res
                den[c] += length
        upd = den > 0
        slow[upd] = np.maximum(floor_slow, slow[upd] + SIRT_RELAX * num[upd] / den[upd])
    cell_v = 1 / slow[mask]
    vref = np.sort(cell_v)[math.floor(0.95 * (len(cell_v) - 1))]
    fractions = [float(np.mean(cell_v < a * vref)) for a in ALPHAS]
    return {
        "n": n,
        "dmax": max(r[2] for r in rays),
        "vmax": vmax,
        "q10": q(0.1) / vmax,
        "q25": q(0.25) / vmax,
        "q50": q(0.5) / vmax,
        "fr07": sum(v < 0.7 * vmax for v in vs) / len(vs),
        "longr": float(np.mean(long_v)) / vmax,
        "shortr": float(np.mean(short_v)) / vmax,
        **{f"fr{round(a * 100)}": fr for a, fr in zip(ALPHAS, fractions, strict=True)},
    }


def project_features(project: Project) -> list[dict]:
    """One feature dict per layer that can be read (height in cm, scheme, perimeter)."""
    out = []
    for layer in project.layers:
        pos = sensor_positions(layer.scheme, layer.raw, layer.n)
        if pos is None:
            continue
        ft = layer_features(pos, layer.rows, project.t0_us)
        if ft is None:
            continue
        perimeter = float(np.sum(np.hypot(*(pos - np.roll(pos, -1, axis=0)).T)))
        out.append(
            {"height_cm": layer.height_cm, "scheme": layer.scheme, "perimeter_cm": perimeter, **ft}
        )
    return out
