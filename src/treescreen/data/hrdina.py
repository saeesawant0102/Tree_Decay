"""Ingest Dr Hrdina's AiDecayData (CZU Prague) into the project dataset layout.

Source: Hrdina & Surový (2023), Remote Sensing 15(24), 5712; data shared by the author
on request (2026-12-14). Park trees in Czechia: RGB photogrammetry rings (iPhone 12 Pro),
ArborSonic 3D acoustic tomography, no thermal images.

What this module decides, and why (all PROVISIONAL, see docs/datasets/hrdina_aidecay.md):

* View azimuth = camera bearing from the tree (Phase 2 convention). The README of the
  source says a black backpack always lies NORTH of the tree. Where the bag is centred
  right in front of the camera (bottom of the photo) the camera is due NORTH; where it is
  centred behind the trunk the camera is due SOUTH. These passes ("anchors", often seen
  only as the bag crossing from one side to the other) split the photo spiral into turns;
  bearings are interpolated between consecutive anchors, so changes of walking speed
  between anchors are followed. North passes are more precise (the bag moves fast across
  the photo there); south passes are slower and less precise.
* Walking direction (clockwise = bearing increasing): the bag in front crosses from LEFT
  to RIGHT at north, the bag behind the trunk crosses from RIGHT to LEFT at south.
* Labels: ``compromised_pct`` = ArborSonic defect area (%). Source per tree is either an
  official ArborSonic protocol or our calibrated colour measurement of the stored
  tomogram images (``label_source`` column of the labels table). Default aggregation
  across scan heights is the maximum.
* Spatial groups: ``ward_id`` = locality; ``street_block_id`` = rope-park circuit (from the
  tomography folder) where available, otherwise locality + measurement date.
* Sampling: the sampling design is not documented by the source. ``sampling_probability``
  is set to 1.0 with stratum ``design_unknown_assumed_census``. This is an assumption.

Nothing here claims thermal data or calibrated temperatures; thermal columns stay null.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import yaml

from treescreen.data.arborsonic import parse_project_xml, sensor_positions
from treescreen.data.schema import (
    SCHEMA_VERSION,
    TOMOGRAPHY_SCHEMA,
    TREES_SCHEMA,
    VIEWS_SCHEMA,
    column_names,
    derive_all_labels,
    format_view_id,
)

PHOTO_DIR = "01-Photo-iPhone12Pro"
TOMO_DIR = "02-Tomography/01-Improved"
BEFORE_MARKING_SUFFIX = "_Pred"
SOUTH_DEG = 180.0
NORTH_DEG = 0.0
# A bag whose box centre lies in the bottom 15 % of the photo is on the ground in front of
# the camera (camera on the bag's side of the tree, i.e. north); one higher up is behind
# or beside the trunk. Measured on the real photos (18-22 Dec 2026): near boxes 0.91-0.97,
# far boxes 0.56-0.79.
NEAR_BAG_MIN_Y = 0.85
_PHOTO_TIME = re.compile(r"IMG_(\d{4})_(\d{2})_(\d{2})-(\d{2})_(\d{2})_(\d{2})_(\d{4})_")
_TREE_ID = re.compile(r"^\d{6}a\d{3}$")


# ---------------------------------------------------------------------------------------
# Photo order and azimuth assignment
# ---------------------------------------------------------------------------------------


def photo_timestamp(name: str) -> datetime | None:
    """Parse the capture time encoded in an iPhone file name, or None."""
    m = _PHOTO_TIME.search(name)
    if not m:
        return None
    y, mo, d, h, mi, s, frac = (int(g) for g in m.groups())
    return datetime(y, mo, d, h, mi, s, frac * 100)


@dataclass
class RingAssignment:
    """Azimuth (camera bearing, degrees) and ring index per photo, in capture order."""

    azimuth_deg: np.ndarray  # NaN where not assignable
    ring: np.ndarray  # -1 where not inside a complete ring
    anchors: list[int]
    direction: int  # +1 bearing increases (clockwise), -1 decreases, 0 unknown
    notes: list[str] = field(default_factory=list)
    method: str = "backpack"  # "backpack" (detected north and south passes) or "manual"
    anchor_kinds: list[str] = field(default_factory=list)  # "N" / "S" per anchor


@dataclass
class ManualAnchors:
    """North anchors marked by a person on a tree's contact sheet (T4 manual fix).

    ``north_frames``: 0-based positions in capture order (file-name order of the
    before-marking photos) where the backpack lies right in front of the camera, at the
    bottom centre of the photo (camera due north of the tree).
    ``direction``: +1 / -1 as in :class:`RingAssignment`, 0 = read it from the detections.
    An empty ``north_frames`` means the reviewer found no reliable ring.
    """

    north_frames: list[int]
    direction: int = 0
    note: str = ""


def read_manual_anchors(path: Path | str) -> dict[str, ManualAnchors]:
    """Read ``manual_anchors.csv`` (tree_id, north_frames, direction[, reviewer, note]).

    ``north_frames`` holds frame numbers separated by ';' (e.g. ``0;50``). Rows with an
    empty ``north_frames`` and an empty ``direction`` are treated as not yet reviewed and
    skipped; write ``none`` in ``north_frames`` to record that no ring could be found.
    Raises ``ValueError`` on malformed rows, naming the row.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"tree_id", "north_frames", "direction"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    out: dict[str, ManualAnchors] = {}
    for i, r in df.iterrows():
        tid = r["tree_id"].strip().lower()
        frames_txt = r["north_frames"].strip().lower()
        dir_txt = r["direction"].strip()
        if not frames_txt and not dir_txt:
            continue
        if not _TREE_ID.match(tid):
            raise ValueError(f"{path} row {i + 2}: bad tree_id {r['tree_id']!r}")
        if tid in out:
            raise ValueError(f"{path} row {i + 2}: {tid} listed twice")
        frames: list[int] = []
        if frames_txt not in ("", "none"):
            try:
                frames = sorted({int(x) for x in frames_txt.split(";") if x.strip()})
            except ValueError as exc:
                raise ValueError(f"{path} row {i + 2}: north_frames must be integers") from exc
            if any(f < 0 for f in frames):
                raise ValueError(f"{path} row {i + 2}: negative frame number")
        if dir_txt not in ("", "0", "1", "+1", "-1"):
            raise ValueError(f"{path} row {i + 2}: direction must be +1, -1 or 0")
        out[tid] = ManualAnchors(frames, int(dir_txt or 0), str(r.get("note", "")).strip())
    return out


def find_anchors(
    offset: np.ndarray, *, center_tol: float = 0.08, min_separation: int = 10
) -> list[int]:
    """Indices where the backpack is centred behind the trunk (camera due south).

    ``offset`` = (backpack centre x - trunk centre x) / image width; NaN = not detected.
    Consecutive centred frames are merged; the most centred frame of a run is kept.
    Runs closer than ``min_separation`` frames are merged (the same pass behind the bag).
    """
    off = np.asarray(offset, dtype=float)
    cand = [i for i, v in enumerate(off) if np.isfinite(v) and abs(v) <= center_tol]
    runs: list[list[int]] = []
    for i in cand:
        if runs and i - runs[-1][-1] < min_separation:
            runs[-1].append(i)
        else:
            runs.append([i])
    return [min(r, key=lambda k: abs(off[k])) for r in runs]


def walking_direction(offset: np.ndarray, anchors: list[int], *, window: int = 4) -> int:
    """+1 if the camera bearing increases after each anchor, -1 if it decreases, 0 if unclear.

    After an anchor, a backpack drifting left (negative offset) means increasing bearing;
    before an anchor the drift sign is reversed. Votes are summed over all anchors.
    """
    off = np.asarray(offset, dtype=float)
    vote = 0.0
    for a in anchors:
        ref = off[a] if 0 <= a < off.size and np.isfinite(off[a]) else 0.0  # hidden: ~centred
        after = off[a + 1 : a + 1 + window]
        before = off[max(0, a - window) : a]
        after = after[np.isfinite(after)]
        before = before[np.isfinite(before)]
        if after.size:
            vote += -np.sign(np.mean(after - ref))
        if before.size:
            vote += np.sign(np.mean(before - ref))
    return int(np.sign(vote))


def thin_anchors(anchors: list[int], offset: np.ndarray, min_ring_frames: int) -> list[int]:
    """Drop anchors that would close a ring after fewer than ``min_ring_frames`` photos.

    Of two anchors that are too close, the one with the more centred backpack is kept.
    A walk around a park tree takes at least about a minute (25 photos at the observed
    2.3 s cadence), so a shorter "ring" is a false or repeated detection.
    """
    off = np.asarray(offset, dtype=float)
    kept: list[int] = []
    for a in sorted(anchors):
        if kept and a - kept[-1] < min_ring_frames:
            prev = kept[-1]
            if np.isfinite(off[a]) and (not np.isfinite(off[prev]) or abs(off[a]) < abs(off[prev])):
                kept[-1] = a
            continue
        kept.append(a)
    return kept


@dataclass
class PassAnchor:
    """A frame (fractional for a crossing) where the camera passed due north or south."""

    frame: float
    kind: str  # "N": bag in front of the camera centred; "S": bag behind the trunk centred
    sense: int  # +1 offset rises through zero (- to +), -1 falls, 0 only a centred point
    quality: float  # lower is better: crossings (gap/100) beat centred points (1 + |offset|)


def pass_candidates(
    offset: np.ndarray,
    *,
    kind: str,
    center_tol: float,
    max_gap: int,
    cross_max: float = 0.45,
    min_separation: int = 10,
) -> list[PassAnchor]:
    """North or south passes in one track of bag offsets (NaN = no detection in that track).

    A pass is either a centred detection (``|offset| <= center_tol``) or a zero crossing
    between two detections at most ``max_gap`` frames apart (the bag is often hidden right
    at the pass: below the frame at north, behind the trunk at south); the crossing frame is
    interpolated. Candidates closer than ``min_separation`` frames are one pass; the best is
    kept. A pass whose crossings disagree in sense (jitter around zero) gets sense 0.
    """
    off = np.asarray(offset, dtype=float)
    idx = np.flatnonzero(np.isfinite(off))
    cands = [
        PassAnchor(float(i), kind, 0, 1.0 + abs(off[i])) for i in idx if abs(off[i]) <= center_tol
    ]
    for i, j in zip(idx[:-1], idx[1:], strict=True):
        a, b = off[i], off[j]
        if j - i <= max_gap and a * b < 0 and max(abs(a), abs(b)) <= cross_max:
            frame = i + (j - i) * abs(a) / (abs(a) + abs(b))
            cands.append(PassAnchor(float(frame), kind, int(np.sign(b - a)), (j - i) / 100.0))
    cands.sort(key=lambda c: c.frame)
    groups: list[list[PassAnchor]] = []
    for c in cands:
        if groups and c.frame - groups[-1][-1].frame < min_separation:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        best = min(g, key=lambda c: c.quality)
        senses = {c.sense for c in g if c.sense}
        if len(senses) > 1:
            best = PassAnchor(best.frame, best.kind, 0, best.quality)
        out.append(best)
    return out


def _expected_sense(kind: str, direction: int) -> int:
    # clockwise (+1): the bag in front crosses from left to right at north (rising offset),
    # the bag behind the trunk crosses from right to left at south (falling offset)
    return direction if kind == "N" else -direction


def _drop_close(anchors: list[PassAnchor], min_ring_frames: int, min_half_frames: int):
    """Of two passes too close to be real (same kind < a turn, other kind < half a turn),
    drop the weaker one; repeat until none are left."""
    out = sorted(anchors, key=lambda a: a.frame)
    changed = True
    while changed:
        changed = False
        for k in range(len(out) - 1):
            a, b = out[k], out[k + 1]
            limit = min_ring_frames if a.kind == b.kind else min_half_frames
            if b.frame - a.frame < limit:
                out.pop(k + 1 if b.quality >= a.quality else k)
                changed = True
                break
    return out


def assign_azimuths(
    offset: np.ndarray,
    *,
    near: np.ndarray | None = None,
    manual: ManualAnchors | None = None,
    min_ring_frames: int = 20,
    near_tol: float = 0.15,
    min_half_frames: int = 8,
    max_half_frames: int = 60,
    near_gap: int = 8,
    far_gap: int = 10,
    **kwargs,
) -> RingAssignment:
    """Give each photo a camera bearing from backpack offsets (see module docstring).

    ``near``: per photo, True when the detected bag lies in front of the camera (box centre
    in the bottom of the photo, see ``NEAR_BAG_MIN_Y``). Its centred passes are NORTH
    passes; centred passes of the other (far) detections are SOUTH passes, where the bag
    sits behind the trunk. Both kinds are anchors: bearings are interpolated between
    consecutive anchors (180 deg between a north and a south pass, 360 deg between two of
    the same kind, whose opposite pass was not seen), so changes in walking speed are
    followed. A ring is one full turn from the first anchor of an unbroken chain.
    ``manual``: north anchors marked by a reviewer replace the detected ones ("manual").

    Defaults were set on the first 111 trees (2026-12-22): the shortest real turns take
    about 24 photos, so a "turn" under 20 photos is treated as a false pass.
    Safeguards: passes too close together are thinned (detected) or skipped (manual);
    a crossing whose sense contradicts the walking direction is ignored; a gap longer than
    ``max_half_frames`` photos per half turn breaks the chain.
    """
    off = np.asarray(offset, dtype=float)
    n = off.size
    az = np.full(n, np.nan)
    ring = np.full(n, -1, dtype=int)
    notes: list[str] = []
    window = kwargs.get("window", 4)
    near_mask = np.zeros(n, dtype=bool) if near is None else np.asarray(near, dtype=bool)
    near_off = np.where(near_mask, off, np.nan)
    far_off = np.where(near_mask, np.nan, off)
    min_sep = kwargs.get("min_separation", 10)

    if manual is not None:
        method = "manual"
        frames = sorted(a for a in manual.north_frames if a < n)
        if len(frames) < len(manual.north_frames):
            notes.append("manual anchor beyond the last photo ignored")
        if not manual.north_frames:
            notes.append("manual review: no reliable ring")
        anchors = [PassAnchor(float(a), "N", 0, 0.0) for a in frames]
    else:
        method = "backpack"
        anchors = pass_candidates(
            near_off, kind="N", center_tol=near_tol, max_gap=near_gap, min_separation=min_sep
        ) + pass_candidates(
            far_off,
            kind="S",
            center_tol=kwargs.get("center_tol", 0.08),
            max_gap=far_gap,
            min_separation=min_sep,
        )
        anchors = sorted(anchors, key=lambda a: a.frame)

    def result(direction: int, used: list[PassAnchor]) -> RingAssignment:
        return RingAssignment(
            az,
            ring,
            [int(round(a.frame)) for a in used],
            direction,
            notes,
            method,
            [a.kind for a in used],
        )

    if len(anchors) < 2:
        notes.append(f"only {len(anchors)} anchor(s): no complete ring")
        return result(0, anchors)

    # walking direction: crossings vote twice, drift after/before a centred pass once
    vote = 0.0
    for a in anchors:
        if a.sense:
            vote += 2 * (a.sense if a.kind == "N" else -a.sense)
        else:
            f = int(round(a.frame))
            if a.kind == "N":
                vote -= walking_direction(near_off, [f], window=window)
            else:
                vote += walking_direction(far_off, [f], window=window)
    direction = manual.direction if manual is not None and manual.direction else int(np.sign(vote))
    if direction == 0:
        notes.append("walking direction unclear")
        return result(0, anchors)

    bad = [a for a in anchors if a.sense and a.sense != _expected_sense(a.kind, direction)]
    if bad:
        notes.append(
            "ignored passes against the walking direction at frame(s) "
            + ", ".join(str(int(round(a.frame))) for a in bad)
        )
        anchors = [a for a in anchors if a not in bad]
    if manual is None:
        anchors = _drop_close(anchors, min_ring_frames, min_half_frames)
    if len(anchors) < 2:
        notes.append(f"only {len(anchors)} anchor(s): no complete ring")
        return result(direction, anchors)

    # split into chains of plausible consecutive steps, then cut each chain into full turns
    chains: list[list[tuple[PassAnchor, float]]] = [[(anchors[0], 0.0)]]
    for a, b in zip(anchors[:-1], anchors[1:], strict=True):
        step = 360.0 if a.kind == b.kind else 180.0
        frames = b.frame - a.frame
        short = frames < (min_ring_frames if a.kind == b.kind else min_half_frames)
        long = frames > max_half_frames * step / 180.0
        if short or long:
            ia, ib = int(round(a.frame)), int(round(b.frame))
            notes.append(
                f"ring {ia}-{ib} shorter than {min_ring_frames} photos skipped"
                if short
                else f"gap {ia}-{ib} too long for one turn: chain broken"
            )
            chains.append([(b, 0.0)])
        else:
            chains[-1].append((b, chains[-1][-1][1] + step))
    k = 0
    idx_all = np.arange(n, dtype=float)
    for chain in chains:
        if len(chain) < 2:
            continue
        frames = np.array([a.frame for a, _ in chain])
        turns = np.array([u for _, u in chain])
        full = int(turns[-1] // 360.0)
        if full == 0:
            continue
        inside = (idx_all >= frames[0]) & (idx_all <= frames[-1])
        u = np.interp(idx_all[inside], frames, turns)
        keep = u < 360.0 * full
        sel = np.flatnonzero(inside)[keep]
        start = NORTH_DEG if chain[0][0].kind == "N" else SOUTH_DEG
        az[sel] = (start + direction * u[keep]) % 360.0
        ring[sel] = k + (u[keep] // 360.0).astype(int)
        k += full
    if k == 0:
        notes.append("anchors cover less than one full turn: no complete ring")
    return result(direction, anchors)


def select_views(
    azimuth_deg: np.ndarray,
    ring: np.ndarray,
    *,
    ring_index: int = 0,
    slots_deg: tuple[float, ...] = (0, 60, 120, 180, 240, 300),
    tolerance_deg: float = 15.0,
    exclude: set[int] | None = None,
) -> list[int | None]:
    """For each nominal slot, the photo index in ``ring_index`` closest in bearing, or None.

    ``exclude``: photo indices that must not be used as views (e.g. the ID-sheet photo).
    """
    az = np.asarray(azimuth_deg, dtype=float)
    members = np.flatnonzero(np.asarray(ring) == ring_index)
    if exclude:
        members = np.array([m for m in members if int(m) not in exclude], dtype=int)
    out: list[int | None] = []
    for s in slots_deg:
        if members.size == 0:
            out.append(None)
            continue
        diff = np.abs((az[members] - s + 180.0) % 360.0 - 180.0)
        j = int(np.argmin(diff))
        out.append(int(members[j]) if diff[j] <= tolerance_deg else None)
    return out


# ---------------------------------------------------------------------------------------
# Source readers
# ---------------------------------------------------------------------------------------


def read_xlsx_sheet(path: Path | str, sheet: str = "Data") -> pd.DataFrame:
    """Minimal .xlsx reader (no openpyxl dependency): first row = header, values as text."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")) for si in root]
        wb = ElementTree.fromstring(z.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        sheet_el = next((s for s in wb.iter(f"{{{ns['m']}}}sheet") if s.get("name") == sheet), None)
        if sheet_el is None:
            raise ValueError(f"sheet {sheet!r} not found in {path}")
        target = targets[sheet_el.get(rel_ns)].lstrip("/")
        target = target if target.startswith("xl/") else f"xl/{target}"
        ws = ElementTree.fromstring(z.read(target))
    rows: list[dict[int, str]] = []
    for r in ws.iter(f"{{{ns['m']}}}row"):
        row: dict[int, str] = {}
        for c in r.iter(f"{{{ns['m']}}}c"):
            ref = re.sub(r"\d", "", c.get("r", ""))
            col = 0
            for ch in ref:
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            is_ = c.find("m:is", ns)
            val = v.text if v is not None else ("".join(is_.itertext()) if is_ is not None else "")
            if c.get("t") == "s" and val:
                val = shared[int(val)]
            row[col - 1] = val or ""
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    width = max(max(r) for r in rows if r) + 1
    table = [[r.get(i, "") for i in range(width)] for r in rows]
    header = [h.strip() for h in table[0]]
    df = pd.DataFrame(table[1:], columns=header)
    return df.loc[df.apply(lambda r: any(str(x).strip() for x in r), axis=1)].reset_index(drop=True)


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def _safe_tree_id(tree_id: str) -> str:
    """Validate that tree_id is a single safe path segment without traversal."""
    tid = str(tree_id).strip()
    if not tid or ".." in Path(tid).parts or "/" in tid or "\\" in tid or not _SAFE_ID.match(tid):
        raise ValueError(f"Unsafe or invalid tree_id: {tree_id!r}")
    return tid


def tomography_groups(src_root: Path) -> dict[str, str]:
    """tree_id -> tomography sub-folder name (rope-park circuit etc.), from .f3d locations."""
    groups: dict[str, str] = {}
    base = src_root / TOMO_DIR
    if not base.exists():
        return groups
    for f in base.rglob("*.f3d"):
        if "SharedWithCustomer" in f.parts:
            continue
        tid = f.stem.lower()
        if _TREE_ID.match(tid):
            groups.setdefault(tid, f.parent.name)
    return groups


def _iter_improved_f3d_xml(tomo_source: Path):
    """Yield (tree_id, folder_name, project_xml) from an 01-Improved folder or .zip."""
    if tomo_source.is_file() and tomo_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(tomo_source) as outer:
            names = sorted(outer.namelist())
            has_improved = any("01-Improved" in n for n in names)
            for name in names:
                if not name.lower().endswith(".f3d"):
                    continue
                if "SharedWithCustomer" in Path(name).parts:
                    continue
                if has_improved and "01-Improved" not in Path(name).parts:
                    continue
                p = Path(name)
                tid = p.stem.lower()
                if not _TREE_ID.match(tid):
                    continue
                with outer.open(name) as fh, zipfile.ZipFile(fh) as inner:
                    yield tid, p.parent.name, inner.read("project.f3d").decode("utf-8", "replace")
        return

    base = tomo_source / TOMO_DIR if (tomo_source / TOMO_DIR).is_dir() else tomo_source
    if not base.is_dir():
        return
    for f in sorted(base.rglob("*.f3d")):
        if "SharedWithCustomer" in f.parts:
            continue
        tid = f.stem.lower()
        if not _TREE_ID.match(tid):
            continue
        try:
            with zipfile.ZipFile(f) as inner:
                if "project.f3d" not in inner.namelist():
                    continue
                yield tid, f.parent.name, inner.read("project.f3d").decode("utf-8", "replace")
        except (zipfile.BadZipFile, OSError):
            continue


def extract_scan_dbh(
    tomo_source: Path | str, *, target_height_cm: float = 130.0
) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, str]]:
    """Extract scan-derived DBH (circumference / pi) and folder groups from .f3d files.

    Note: DBH is tomography-derived from the scan layer closest to ``target_height_cm``
    (using ``Circle`` circumference when available, else the sensor polygon perimeter).
    """
    dbh_map: dict[str, float] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    groups: dict[str, str] = {}
    for tid, folder, xml in _iter_improved_f3d_xml(Path(tomo_source)):
        groups.setdefault(tid, folder)
        proj = parse_project_xml(xml)
        candidates: list[tuple[float | None, str | None, float]] = []
        for la in proj.layers:
            if la.scheme == "Circle" and la.raw and la.raw[0] > 0:
                circ = float(la.raw[0])
            else:
                pos = sensor_positions(la.scheme, la.raw, la.n)
                if pos is None:
                    continue
                circ = float(np.sum(np.hypot(*(pos - np.roll(pos, -1, axis=0)).T)))
            if circ > 0:
                candidates.append((la.height_cm, la.scheme, circ))
        if not candidates:
            continue
        with_h = [c for c in candidates if c[0] is not None]
        chosen = (
            min(with_h, key=lambda c: (abs(c[0] - target_height_cm), c[0]))
            if with_h
            else candidates[0]
        )
        h_cm, scheme, circ_cm = chosen
        dbh_map[tid] = round(circ_cm / math.pi, 2)
        meta_map[tid] = {
            "scan_height_cm": h_cm,
            "scheme": scheme,
            "circumference_cm": round(circ_cm, 2),
            "source_folder": folder,
        }
    return dbh_map, meta_map, groups


def before_marking_photos(src_root: Path, tree_id: str) -> list[Path]:
    """Sorted 'before sensor marking' photos of a tree (capture order)."""
    tid = _safe_tree_id(tree_id)
    photo_base = (Path(src_root) / PHOTO_DIR).resolve()
    if not photo_base.is_dir():
        return []

    def find_directory(parent: Path, name: str) -> Path | None:
        matches = [
            p for p in parent.iterdir() if p.is_dir() and p.name.casefold() == name.casefold()
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous photo directories differing only by case: {name!r}")
        if not matches:
            return None
        resolved = matches[0].resolve()
        try:
            resolved.relative_to(photo_base)
        except ValueError as exc:
            raise ValueError(f"Photo path escapes {PHOTO_DIR}: {tree_id!r}") from exc
        return resolved

    tree_dir = find_directory(photo_base, tid)
    if tree_dir is None:
        return []
    d = find_directory(tree_dir, f"{tid}{BEFORE_MARKING_SUFFIX}")
    if d is None:
        return []
    try:
        d.relative_to(photo_base)
    except ValueError as exc:
        raise ValueError(f"Photo path escapes {PHOTO_DIR}: {tree_id!r}") from exc
    if not d.is_dir():
        return []
    files = [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")]
    return sorted(files, key=lambda p: (photo_timestamp(p.name) or datetime.max, p.name))


def _date_from_id(tree_id: str) -> str:
    """'010122a001' -> '2022-01-01' (ddmmyy prefix of the source IDs)."""
    return datetime.strptime(tree_id[:6], "%d%m%y").strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------------------


@dataclass
class IngestReport:
    trees: int = 0
    tomographed: int = 0
    trees_with_views: int = 0
    views_available: int = 0
    skipped_labels: list[str] = field(default_factory=list)
    tree_notes: dict[str, list[str]] = field(default_factory=dict)


def build_dataset(
    src_root: Path | str,
    labels_csv: Path | str,
    out_root: Path | str,
    *,
    detections_csv: Path | str | None = None,
    manual_anchors_csv: Path | str | None = None,
    exclude_photos_csv: Path | str | None = None,
    ring_index: int = 0,
    label_aggregation: str = "max",
    copy_images: bool = True,
    slots_deg: tuple[float, ...] = (0, 60, 120, 180, 240, 300),
    tolerance_deg: float = 15.0,
) -> IngestReport:
    """Write manifest.yaml and metadata/{trees,views,tomography}.csv (+ selected images).

    ``detections_csv`` columns: tree_id, photo (file name), offset (backpack centre minus
    trunk centre, as a fraction of image width; empty if no backpack found). Without it,
    no azimuths can be assigned and every view is written as unavailable.
    ``manual_anchors_csv`` (see :func:`read_manual_anchors`) overrides the detected
    anchors for the trees it lists; their views are flagged ``azimuth_from_manual_...``.
    ``exclude_photos_csv`` (columns tree_id, photo[, reason]): photos found unusable by eye
    (e.g. the ID sheet held in front of the camera); they are never picked as views.
    Trees whose before-marking photos are exactly the same files as another tree's get
    no views (``photos_shared_with_another_tree``): which tree the photos show is unknown,
    and identical images under two IDs would leak across splits.
    """
    src = Path(src_root)
    out = Path(out_root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output folder must be empty: {out}")
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    report = IngestReport()

    info = read_xlsx_sheet(src / "Trees-info.xlsx", "Data")
    info["tree_id"] = info["TreeID"].str.strip().str.lower()
    labels = pd.read_csv(labels_csv, dtype={"tree_id": str})
    labels["tree_id"] = labels["tree_id"].str.lower()
    groups = tomography_groups(src)
    dbh_map, _, tomo_grp = extract_scan_dbh(src)
    if not groups and tomo_grp:
        groups = tomo_grp
    dets = (
        pd.read_csv(detections_csv, dtype={"tree_id": str, "photo": str})
        if detections_csv
        else None
    )
    manual = read_manual_anchors(manual_anchors_csv) if manual_anchors_csv else {}
    excluded: dict[str, set[str]] = {}
    if exclude_photos_csv:
        ex = pd.read_csv(exclude_photos_csv, dtype=str)
        missing = {"tree_id", "photo"} - set(ex.columns)
        if missing:
            raise ValueError(f"{exclude_photos_csv}: missing columns {sorted(missing)}")
        for t, ph in zip(ex.tree_id.str.strip().str.lower(), ex.photo.str.strip(), strict=True):
            excluded.setdefault(t, set()).add(ph)
    photo_sets: dict[str, tuple[str, ...]] = {}
    for t in info["tree_id"]:
        if _TREE_ID.match(t):
            names = tuple(p.name for p in before_marking_photos(src, t))
            if names:
                photo_sets[t] = names
    set_count: dict[tuple[str, ...], int] = {}
    for names in photo_sets.values():
        set_count[names] = set_count.get(names, 0) + 1
    shared_ids = {t for t, names in photo_sets.items() if set_count[names] > 1}

    trees_rows, views_rows, tomo_rows = [], [], []
    for _, r in info.iterrows():
        tid = r["tree_id"]
        if not _TREE_ID.match(tid):
            continue
        locality = r.get("Locality", "") or "unknown"
        circuit = groups.get(tid)
        block = (
            f"{locality}:{circuit}"
            if circuit and circuit not in ("Tomograf-Mastov",)
            else f"{locality}:{tid[:6]}"
        )
        height = pd.to_numeric(str(r.get("Height", "")).replace(",", "."), errors="coerce")
        trees_rows.append(
            {
                "tree_id": tid,
                "species": f"{r.get('Genus', '')} {r.get('Species', '')}".strip() or None,
                "species_group": r.get("TreeType") or None,
                "dbh_cm": dbh_map.get(tid),
                "height_m": height,
                "site_type": "park",
                "street_block_id": block,
                "ward_id": locality,
                "data_provenance": "real",
                "schema_version": SCHEMA_VERSION,
            }
        )
        session = _date_from_id(tid)
        notes: list[str] = []
        method = "backpack"
        photos = before_marking_photos(src, tid)
        picks: list[int | None] = [None] * len(slots_deg)
        az = np.array([])
        unusable = None
        if not photos:
            notes.append("no before-marking photos")
        elif tid in shared_ids:
            notes.append("before-marking photos identical to another tree's: no views")
            unusable = "photos_shared_with_another_tree"
        elif dets is None and tid not in manual:
            notes.append("no backpack detections supplied")
        else:
            offsets = np.full(len(photos), np.nan)
            near = np.zeros(len(photos), dtype=bool)
            if dets is not None:
                d = dets[dets.tree_id.str.lower() == tid].set_index("photo")
                offsets = np.array(
                    [
                        pd.to_numeric(d["offset"].get(p.name, np.nan), errors="coerce")
                        for p in photos
                    ],
                    dtype=float,
                )
                if "box_y" in d.columns:
                    by = np.array(
                        [
                            pd.to_numeric(d["box_y"].get(p.name, np.nan), errors="coerce")
                            for p in photos
                        ],
                        dtype=float,
                    )
                    near = np.isfinite(by) & (by >= NEAR_BAG_MIN_Y)
            ra = assign_azimuths(offsets, near=near, manual=manual.get(tid))
            method = ra.method
            notes += ra.notes
            az = ra.azimuth_deg
            skip = {i for i, p in enumerate(photos) if p.name in excluded.get(tid, set())}
            if skip:
                notes.append(f"{len(skip)} photo(s) excluded by the reviewer")
            picks = select_views(
                az,
                ra.ring,
                ring_index=ring_index,
                slots_deg=slots_deg,
                tolerance_deg=tolerance_deg,
                exclude=skip,
            )
            if ra.ring.max() < ring_index:
                notes.append(f"ring {ring_index} not available")
        n_avail = 0
        for slot, (nominal, idx) in enumerate(zip(slots_deg, picks, strict=True)):
            vid = format_view_id(tid, session, slot)
            row = {
                "tree_id": tid,
                "session_id": session,
                "is_primary_session": True,
                "view_slot": slot,
                "view_id": vid,
                "azimuth_deg": float(nominal),
                "camera_model_rgb": "iPhone 12 Pro",
                "view_available": False,
                "unusable_reason": None,
                "image_quality_flag": None,
                "data_provenance": "real",
                "schema_version": SCHEMA_VERSION,
            }
            if idx is None:
                row["unusable_reason"] = unusable or (
                    "no_photo_within_tolerance" if photos else "no_photos"
                )
            else:
                photo = photos[idx]
                rel = Path("raw/rgb") / tid / session / f"{vid}{photo.suffix.lower()}"
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if copy_images:
                    shutil.copy2(photo, dest)
                else:
                    dest.symlink_to(photo.resolve())
                ts = photo_timestamp(photo.name)
                row.update(
                    {
                        "azimuth_deg": round(float(az[idx]), 1),
                        "rgb_path": rel.as_posix(),
                        "capture_timestamp_rgb": ts.isoformat() if ts else None,
                        "view_available": True,
                        "image_quality_flag": f"azimuth_from_{method}_ring{ring_index}",
                    }
                )
                n_avail += 1
            views_rows.append(row)
        report.views_available += n_avail
        report.trees_with_views += int(n_avail > 0)
        if notes:
            report.tree_notes[tid] = notes

        lab = labels[labels.tree_id == tid]
        if len(lab) and str(lab.iloc[0]["label_source"]) not in ("none", "uncertain"):
            pct = _aggregate_label(lab.iloc[0], label_aggregation)
            if pct is not None:
                tomo_rows.append(
                    {
                        "tree_id": tid,
                        "tomography_date": session,
                        "compromised_pct": round(pct, 1),
                        **derive_all_labels(pct),
                        "tomography_device": "ArborSonic 3D (Fakopp)",
                        "tomography_method": f"defect_area_{label_aggregation}_over_heights",
                        "quality_flag": str(lab.iloc[0]["label_source"]),
                        "ambiguous_flag": False,
                        "sampling_probability": 1.0,
                        "sampling_stratum": "design_unknown_assumed_census",
                        "notes": "label source: " + str(lab.iloc[0]["label_source"]),
                        "data_provenance": "real",
                        "schema_version": SCHEMA_VERSION,
                    }
                )
    known = {row["tree_id"] for row in trees_rows}
    report.skipped_labels = sorted(
        set(labels.loc[~labels.label_source.isin(["none", "uncertain"]), "tree_id"]) - known
    )

    trees = pd.DataFrame(trees_rows).reindex(columns=column_names(TREES_SCHEMA))
    views = pd.DataFrame(views_rows).reindex(columns=column_names(VIEWS_SCHEMA))
    tomo = pd.DataFrame(tomo_rows).reindex(columns=column_names(TOMOGRAPHY_SCHEMA))
    meta = out / "metadata"
    for name, df in (("trees", trees), ("views", views), ("tomography", tomo)):
        df.to_csv(meta / f"{name}.csv", index=False, lineterminator="\n")
    lines = [
        f"{hashlib.sha256((meta / f'{n}.csv').read_bytes()).hexdigest()}  metadata/{n}.csv"
        for n in ("trees", "views", "tomography")
    ]
    (meta / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "dataset_version": f"hrdina-aidecay-{datetime.now():%Y%m%d}",
        "schema_version": SCHEMA_VERSION,
        "dataset_status": "REAL_PILOT",
        "data_provenance": "real",
        "checksum_file": "metadata/checksums.sha256",
        "source": "Hrdina & Surovy (2023) Remote Sensing 15(24) 5712; shared by the author",
        "notes": (
            "Park trees, Czechia. No thermal images. Labels = ArborSonic defect area "
            f"({label_aggregation} over scan heights). sampling_probability=1.0 is an "
            "assumption (design not documented). Azimuths derived from the north backpack "
            "(detected, or marked by a reviewer where views are flagged azimuth_from_manual)."
        ),
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), "utf-8")
    report.trees = len(trees)
    report.tomographed = len(tomo)
    return report


def _aggregate_label(row: pd.Series, how: str) -> float | None:
    """Defect % for one tree: 'max' over heights, or 'near_1.3m' (closest scan to DBH)."""
    if how == "max":
        v = pd.to_numeric(row.get("defect_max_pct"), errors="coerce")
        return None if pd.isna(v) else float(v)
    if how == "near_1.3m":
        best = None
        for part in str(row.get("layers_height_m_pct", "")).split():
            h, _, p = part.partition("m:")
            try:
                h_f, p_f = float(h), float(p)
            except ValueError:
                continue
            if best is None or abs(h_f - 1.3) < abs(best[0] - 1.3):
                best = (h_f, p_f)
        return None if best is None else best[1]
    raise ValueError("label_aggregation must be 'max' or 'near_1.3m'")


_LEAF_TYPE_MAP = {
    "broadleaved": "broadleaf",
    "broadleaf": "broadleaf",
    "coniferous": "conifer",
    "conifer": "conifer",
}


def build_step0_tables(
    trees_info_xlsx: Path | str,
    labels_csv: Path | str,
    *,
    tomo_source: Path | str | None = None,
    photos_per_tree_csv: Path | str | None = None,
    exclude_no_photos: bool = False,
    exclude_stem_excluded: bool = False,
    threshold_pct: float = 30.0,
    provenance: str = "real",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build and validate Step 0 context.csv, groups.csv, and labels.csv (T7/T8).

    Returns ``(context_df, groups_df, labels_df, aggregate_summary)``.
    ``dbh_cm`` is scan-derived (circumference / pi from the layer closest to 130 cm).
    Raises ValueError if required group mappings are missing/unresolved or validation fails.
    """
    from treescreen.interfaces import formats as F

    info = read_xlsx_sheet(trees_info_xlsx, "Data")
    info["tree_id"] = info["TreeID"].astype(str).str.strip().str.lower()
    labels_raw = pd.read_csv(labels_csv, dtype={"tree_id": str})
    labels_raw["tree_id"] = labels_raw["tree_id"].astype(str).str.strip().str.lower()
    labels_sha256 = hashlib.sha256(Path(labels_csv).read_bytes()).hexdigest()

    if info["tree_id"].duplicated().any():
        raise ValueError("Trees-info.xlsx contains duplicate tree_id values")
    if labels_raw["tree_id"].duplicated().any():
        raise ValueError("labels_csv contains duplicate tree_id values")

    dbh_map: dict[str, float] = {}
    dbh_meta: dict[str, dict[str, Any]] = {}
    tomo_folders: dict[str, str] = {}
    if tomo_source is not None:
        dbh_map, dbh_meta, tomo_folders = extract_scan_dbh(tomo_source)

    pred_counts: dict[str, int] = {}
    if photos_per_tree_csv is not None:
        ppt = pd.read_csv(photos_per_tree_csv, dtype={"tree_id": str})
        ppt["tree_id"] = ppt["tree_id"].astype(str).str.strip().str.lower()
        pred_counts = {
            str(r["tree_id"]): int(pd.to_numeric(r["n_pred"], errors="coerce") or 0)
            for _, r in ppt.iterrows()
        }

    lab_by_id = labels_raw.set_index("tree_id")
    sheet_ids = set(info["tree_id"])
    non_sheet_labels = sorted(set(lab_by_id.index) - sheet_ids)
    missing_labels = sorted(sheet_ids - set(lab_by_id.index))
    if missing_labels:
        raise ValueError(f"{len(missing_labels)} sheet tree(s) have no row in labels_csv")

    ctx_rows, grp_rows, lab_rows = [], [], []
    excluded_counts = {
        "no_pred_photos": 0,
        "stem_shape_excluded": 0,
        "tomo_levels_excluded": 0,
        "non_sheet_label_rows_ignored": len(non_sheet_labels),
    }
    unresolved_groups = 0
    scheme_counts: dict[str, int] = {}
    scan_height_counts: dict[str, int] = {}

    for _, r in info.iterrows():
        tid = _safe_tree_id(r["tree_id"])
        tl_flag = str(r.get("TomographLevels", "")).strip().lower() == "excluded"
        ss_flag = str(r.get("StemShape", "")).strip().lower() == "excluded"
        no_pred = photos_per_tree_csv is not None and pred_counts.get(tid, 0) <= 0
        if tl_flag:
            excluded_counts["tomo_levels_excluded"] += 1
        if ss_flag:
            excluded_counts["stem_shape_excluded"] += 1
        if no_pred:
            excluded_counts["no_pred_photos"] += 1

        if exclude_no_photos and no_pred:
            continue
        if exclude_stem_excluded and ss_flag:
            continue

        genus = str(r.get("Genus", "")).strip()
        raw_type = str(r.get("TreeType", "")).strip().lower()
        if raw_type not in _LEAF_TYPE_MAP:
            raise ValueError(f"Unknown TreeType {r.get('TreeType')!r}")
        leaf_type = _LEAF_TYPE_MAP[raw_type]
        height_m = pd.to_numeric(str(r.get("Height", "")).replace(",", "."), errors="coerce")
        dbh_cm = dbh_map.get(tid, np.nan)
        if tid in dbh_meta:
            sch = str(dbh_meta[tid]["scheme"])
            scheme_counts[sch] = scheme_counts.get(sch, 0) + 1
            hk = str(dbh_meta[tid]["scan_height_cm"])
            scan_height_counts[hk] = scan_height_counts.get(hk, 0) + 1

        site_id = str(r.get("Locality", "")).strip()
        folder = tomo_folders.get(tid)
        if site_id == "lanovy-park":
            if not folder or folder in (
                "Tomograf-Mastov",
                "Tomograf-Hory",
                "Tomograf-Karlovy-Vary",
            ):
                unresolved_groups += 1
                continue
            group_id = f"{site_id}_{folder}"
        elif site_id == "Mastov":
            group_id = f"{site_id}_{tid[:6]}"
        elif site_id:
            group_id = site_id
        else:
            unresolved_groups += 1
            continue

        lrow = lab_by_id.loc[tid]
        src_name = str(lrow.get("label_source", "")).strip().lower()
        pct = pd.to_numeric(lrow.get("defect_max_pct"), errors="coerce")
        if src_name in ("uncertain", "none", "") or pd.isna(pct):
            status = "uncertain"
            decayed = pd.NA
        else:
            status = "labelled"
            decayed = int(float(pct) >= float(threshold_pct))

        ctx_rows.append(
            {
                "tree_id": tid,
                "genus": genus,
                "leaf_type": leaf_type,
                "height_m": np.nan if pd.isna(height_m) else float(height_m),
                "dbh_cm": np.nan if pd.isna(dbh_cm) else float(dbh_cm),
                "data_provenance": provenance,
            }
        )
        grp_rows.append(
            {
                "tree_id": tid,
                "group_id": group_id,
                "site_id": site_id,
                "data_provenance": provenance,
            }
        )
        lab_rows.append(
            {
                "tree_id": tid,
                "label_status": status,
                "decayed": decayed,
                "threshold_pct": float(threshold_pct),
                "data_provenance": provenance,
            }
        )

    if unresolved_groups:
        raise ValueError(f"{unresolved_groups} tree(s) have unresolved group_id mappings")

    context_df = pd.DataFrame(ctx_rows, columns=F.CONTEXT.column_names())
    groups_df = pd.DataFrame(grp_rows, columns=F.GROUPS.column_names())
    labels_df = pd.DataFrame(lab_rows, columns=F.LABELS.column_names())
    labels_df["decayed"] = labels_df["decayed"].astype("Int64")

    errs: list[str] = []
    errs += F.validate_context(context_df)
    errs += F.validate_groups(groups_df)
    errs += F.validate_labels(labels_df)
    F.check_no_banned_inputs(context_df, "context")
    if set(context_df["tree_id"]) != set(groups_df["tree_id"]) or set(context_df["tree_id"]) != set(
        labels_df["tree_id"]
    ):
        errs.append("context, groups, and labels tree_id sets do not match")
    if set(context_df.columns) & set(groups_df.columns) - {"tree_id", "data_provenance"}:
        errs.append("context and groups share non-key columns")
    if errs:
        raise ValueError("Step 0 table validation failed:\n  " + "\n  ".join(errs))

    summary: dict[str, Any] = {
        "labels_csv_sha256": labels_sha256,
        "provenance": provenance,
        "threshold_pct": float(threshold_pct),
        "n_sheet_trees": int(len(info)),
        "n_output_trees": int(len(context_df)),
        "n_labelled": int((labels_df["label_status"] == "labelled").sum()),
        "n_uncertain": int((labels_df["label_status"] == "uncertain").sum()),
        "n_decayed": int((labels_df["decayed"] == 1).sum()),
        "n_groups": int(groups_df["group_id"].nunique()),
        "groups_by_site": groups_df.groupby("site_id")["group_id"].nunique().to_dict(),
        "trees_by_site": groups_df["site_id"].value_counts().to_dict(),
        "missingness_context": {
            c: int(context_df[c].isna().sum()) for c in F.CONTEXT.column_names()
        },
        "dbh_source": (
            "scan_derived_circumference_div_pi_from_01_improved"
            if tomo_source is not None
            else "unavailable"
        ),
        "dbh_schemes": scheme_counts,
        "dbh_scan_heights_cm": scan_height_counts,
        "excluded_counts": excluded_counts,
        "exclude_no_photos_applied": exclude_no_photos,
        "exclude_stem_excluded_applied": exclude_stem_excluded,
        "group_limitation": (
            "Mastov groups use survey date (ddmmyy) as a spatial proxy along the walking route, "
            "not GPS-verified independent spatial blocks; Karlovy-Vary and Hory are single "
            "site groups."
        ),
    }
    return context_df, groups_df, labels_df, summary
