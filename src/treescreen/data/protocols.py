"""Read ArborSonic 3D measurement reports (Word .docx, Czech) and turn them into labels.

Why: the defect-area % in these reports is the author's own device output, so it is the
best label we have. An earlier reading took the scan height from the layer NAME (free text
such as "1,5 m", "0,5" or "1  m") and missed layers whose name had no "m", so some maxima were
too low. This reader takes the height from the report's "Výška" column.

Report layout (one or many reports per file; circuit summaries hold many):

* a report starts with the paragraph "Protokol z měření přístrojem ArborSonic 3D";
* the tree ID is in the table row "Tree identifier" (e.g. "010122A002, DO1"); 21 reports
  leave it empty and carry the ID only in the paragraph under the title;
* the layer table has the header "Název vrstvy | Výška | Plocha defektu | ...", then one row
  per layer, e.g. "0,5 | 50 cm | 56 % | |";
* per-layer details follow, with rows "Výška | 150 cm" and "Schéma | Kruh" (circle).

All checked 2022 reports use the circle layout ("Kruh"), also where the 01-Improved .f3d files
now hold measured (irregular) sensor positions, and one report keeps a height (770 cm) that
the improved file corrects (70 cm). So the report % is the device value from 2022 with
circle geometry. Heights are kept exactly as reported; nothing is corrected here.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
REPORT_START = "Protokol z měření"
_TREE_ID = re.compile(r"(\d{6}[aA]\d{3})")
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")
SCHEMES = {"kruh": "Circle"}


@dataclass(frozen=True)
class ProtocolLayer:
    name: str
    height_cm: float | None
    defect_pct: float | None


@dataclass
class ProtocolReport:
    source: str
    index_in_file: int
    tree_id: str | None = None
    id_from: str = "none"  # "identifier", "header" or "none"
    identifier_text: str = ""
    species: str = ""
    generated: str = ""
    layers: list[ProtocolLayer] = field(default_factory=list)
    schemes: dict[float, str] = field(default_factory=dict)  # height_cm -> scheme


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _number(s: str) -> float | None:
    m = _NUMBER.search(s or "")
    return float(m.group(0).replace(",", ".")) if m else None


def _text(el) -> str:
    return _nfc("".join(t.text or "" for t in el.iter(W + "t"))).strip()


def _items(path: Path):
    """Body paragraphs and table rows of a .docx, in document order."""
    with zipfile.ZipFile(path) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    for el in body if body is not None else []:
        if el.tag == W + "p":
            s = _text(el)
            if s:
                yield "P", [s]
        elif el.tag == W + "tbl":
            for tr in el.iter(W + "tr"):
                yield "T", [_text(tc) for tc in tr.findall(W + "tc")]


def read_reports(path: Path | str) -> list[ProtocolReport]:
    """All reports in one .docx file (see module docstring for the layout)."""
    path = Path(path)
    reports: list[ProtocolReport] = []
    cur: ProtocolReport | None = None
    mode = "head"
    detail_height: float | None = None
    for kind, cells in _items(path):
        first = cells[0] if cells else ""
        if kind == "P" and first.startswith(REPORT_START):
            cur = ProtocolReport(source=str(path), index_in_file=len(reports))
            reports.append(cur)
            mode, detail_height = "head", None
            continue
        if cur is None:
            continue
        if mode == "head" and kind == "P":
            m = _TREE_ID.search(first)
            if m and cur.id_from == "none":
                cur.tree_id, cur.id_from = m.group(1).lower(), "header"
            elif first.startswith("Druh stromu"):
                cur.species = first.split(":", 1)[-1].strip()
            elif re.match(r"\d{2}\.\d{2}\.\d{4}", first) and not cur.generated:
                cur.generated = first
        if kind == "T" and first == "Tree identifier" and len(cells) > 1:
            cur.identifier_text = cells[1]
            m = _TREE_ID.search(cells[1])
            if m:
                cur.tree_id, cur.id_from = m.group(1).lower(), "identifier"
            continue
        if kind == "T" and len(cells) >= 3 and cells[2].startswith("Plocha defektu"):
            mode = "layers"
            continue
        if mode == "layers":
            if kind == "T" and len(cells) >= 3 and _number(cells[1]) is not None:
                cur.layers.append(ProtocolLayer(cells[0], _number(cells[1]), _number(cells[2])))
                continue
            mode = "detail"
        if mode == "detail" and kind == "T" and len(cells) > 1:
            if first == "Výška":
                detail_height = _number(cells[1])
            elif first == "Schéma" and detail_height is not None:
                cur.schemes[detail_height] = SCHEMES.get(cells[1].lower(), cells[1])
    return reports


def _is_summary(path: str) -> bool:
    return Path(path).name.lower().lstrip("0").startswith("stromy")


def _layer_key(rep: ProtocolReport) -> tuple:
    return tuple(sorted((la.height_cm or -1.0, la.defect_pct or -1.0) for la in rep.layers))


def collect_reports(folder: Path | str) -> tuple[pd.DataFrame, list[str]]:
    """One row per tree from every report under ``folder``; plus a list of problems.

    The same tree can appear in its own file and in circuit summaries. A single-tree file is
    preferred. If two copies disagree on the layer values, the tree is left out and listed.
    Reports without a tree ID (the playground scans) are listed and left out.
    """
    by_tree: dict[str, list[ProtocolReport]] = {}
    problems: list[str] = []
    for f in sorted(Path(folder).rglob("*.docx")):
        if f.name.startswith("~$"):
            continue
        try:
            reps = read_reports(f)
        except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
            problems.append(f"unreadable: {f} ({exc})")
            continue
        for r in reps:
            if not r.tree_id:
                problems.append(f"no tree ID: {f.name} report {r.index_in_file}")
            elif not r.layers:
                problems.append(f"no layer table: {r.tree_id} in {f.name}")
            else:
                by_tree.setdefault(r.tree_id, []).append(r)
    rows = []
    for tid, reps in sorted(by_tree.items()):
        if len({_layer_key(r) for r in reps}) > 1:
            problems.append(f"copies disagree, left out: {tid}")
            continue
        best = sorted(reps, key=lambda r: (_is_summary(r.source), r.source))[0]
        rows.append(
            {
                "tree_id": tid,
                "file": best.source,
                "id_from": best.id_from,
                "identifier_text": best.identifier_text,
                "species": best.species,
                "generated": best.generated,
                "n_copies": len(reps),
                "layers": [(la.name, la.height_cm, la.defect_pct) for la in best.layers],
                "schemes": sorted(set(best.schemes.values())),
            }
        )
    cols = ["tree_id", "file", "id_from", "identifier_text", "species", "generated"]
    return pd.DataFrame(rows, columns=cols + ["n_copies", "layers", "schemes"]), problems


def _fmt_height(h: float | None) -> str:
    return "?" if h is None else f"{h / 100:g}"


def protocol_labels(reports: pd.DataFrame, threshold_pct: float = 30.0) -> pd.DataFrame:
    """Label rows (same columns as the labels table) from ``collect_reports`` output."""
    rows = []
    for _, r in reports.iterrows():
        vals = [(h, p) for _, h, p in r.layers if p is not None]
        if not vals:
            continue
        top = max(p for _, p in vals)
        rows.append(
            {
                "tree_id": r.tree_id,
                "label_source": "protocol",
                "defect_max_pct": top,
                "y30": float(top >= threshold_pct),
                "layers_height_m_pct": " ".join(f"{_fmt_height(h)}m:{p:.1f}" for h, p in vals),
            }
        )
    return pd.DataFrame(
        rows, columns=["tree_id", "label_source", "defect_max_pct", "y30", "layers_height_m_pct"]
    )


def apply_protocols(labels: pd.DataFrame, protocols: pd.DataFrame):
    """Replace labels of trees that have a report. Returns (new labels, table of changes)."""
    out = labels.copy()
    out["tree_id"] = out["tree_id"].astype(str).str.lower()
    out = out.set_index("tree_id")
    cols = ["label_source", "defect_max_pct", "y30", "layers_height_m_pct"]
    changes = []
    for _, p in protocols.iterrows():
        old = out.loc[p.tree_id, cols] if p.tree_id in out.index else None
        if old is None:
            before = {"label_source": "absent", "defect_max_pct": None, "y30": None, "layers": ""}
        else:
            before = {
                "label_source": old.label_source,
                "defect_max_pct": pd.to_numeric(old.defect_max_pct, errors="coerce"),
                "y30": pd.to_numeric(old.y30, errors="coerce"),
                "layers": "" if pd.isna(old.layers_height_m_pct) else old.layers_height_m_pct,
            }
        same = before["label_source"] == "protocol" and _layer_set(before["layers"]) == _layer_set(
            p.layers_height_m_pct
        )
        for c in cols:
            out.loc[p.tree_id, c] = p[c]
        if not same:
            changes.append(
                {
                    "tree_id": p.tree_id,
                    "source_before": before["label_source"],
                    "max_before": before["defect_max_pct"],
                    "max_after": p.defect_max_pct,
                    "y30_before": before["y30"],
                    "y30_after": p.y30,
                    "layers_before": before["layers"],
                    "layers_after": p.layers_height_m_pct,
                }
            )
    change_cols = [
        "tree_id", "source_before", "max_before", "max_after",
        "y30_before", "y30_after", "layers_before", "layers_after",
    ]  # fmt: skip
    return out.reset_index(), pd.DataFrame(changes, columns=change_cols)


def _layer_set(s: str) -> set[tuple[str, float]]:
    out = set()
    for part in str(s or "").split():
        h, _, v = part.partition("m:")
        try:
            out.add((f"{float(h):g}" if h != "?" else "?", round(float(v), 1)))
        except ValueError:
            continue
    return out
