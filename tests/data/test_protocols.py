"""Tests for the ArborSonic report reader, on small made-up .docx files (no real data)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from treescreen.data.protocols import (
    apply_protocols,
    collect_reports,
    protocol_labels,
    read_reports,
)

NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _p(text: str) -> str:
    return f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>"


def _tbl(rows: list[list[str]]) -> str:
    def cell(t: str) -> str:
        return f"<w:tc><w:p><w:r><w:t>{escape(t)}</w:t></w:r></w:p></w:tc>"

    return (
        "<w:tbl>" + "".join("<w:tr>" + "".join(map(cell, r)) + "</w:tr>" for r in rows) + "</w:tbl>"
    )


def report(tree_id: str, identifier: str, layers: list[tuple[str, str, str]], header_id=True):
    """One report as WordprocessingML body parts; layers = (name, 'Výška', 'Plocha')."""
    parts = [_p("Protokol z měření přístrojem ArborSonic 3D")]
    if header_id:
        parts.append(_p(tree_id))
    parts += [_p("06.05.2022 19:40"), _p("Druh stromu: Quercus petraea")]
    parts.append(_tbl([["Tree location", ""], ["Tree identifier", identifier]]))
    parts.append(_p("Biomechanika"))
    head = ["Název vrstvy", "Výška", "Plocha defektu", "Bezpečnostní faktor", "Nebezpečí"]
    parts.append(_tbl([head] + [[n, h, p, "", ""] for n, h, p in layers]))
    parts.append(_p("Bezpečnostní faktor:  nedostatečná data"))
    for name, h, _ in layers:
        parts += [_p(name), _p("Pozice snímačů")]
        parts.append(_tbl([["Výška", h], ["Schéma", "Kruh"], ["Počet snímačů", "10"]]))
    return "".join(parts)


def write_docx(path: Path, *bodies: str) -> Path:
    xml = f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{NS}"><w:body>'
    xml += "".join(bodies) + "</w:body></w:document>"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)
    return path


def test_height_comes_from_the_height_column_not_the_layer_name(tmp_path):
    f = write_docx(
        tmp_path / "010122A001.docx",
        report("010122A001", "010122A001", [("1,5 m", "150 cm", "30 %"), ("0,5", "50 cm", "45 %")]),
    )
    (r,) = read_reports(f)
    assert r.tree_id == "010122a001" and r.id_from == "identifier"
    assert [(la.height_cm, la.defect_pct) for la in r.layers] == [(150, 30), (50, 45)]
    assert r.schemes == {150.0: "Circle", 50.0: "Circle"}
    assert r.species == "Quercus petraea"


def test_identifier_with_circuit_code_and_header_fallback(tmp_path):
    f = write_docx(
        tmp_path / "Stromy-detsky-okruh.docx",
        report("010122A002", "010122A002, DO1", [("Vrstva #1", "100 cm", "12 %")], header_id=False),
        report("010122A003", "", [("1  m", "100 cm", "7,5 %")]),
        report("", "", [("1,5 m", "150 cm", "52 %")], header_id=False),
    )
    a, b, c = read_reports(f)
    assert (a.tree_id, a.id_from) == ("010122a002", "identifier")
    assert (b.tree_id, b.id_from) == ("010122a003", "header")
    assert b.layers[0].defect_pct == 7.5
    assert c.tree_id is None


def test_collect_prefers_single_file_and_drops_disagreeing_copies(tmp_path):
    one = report("010122A004", "010122A004, JO08", [("1  m", "100 cm", "6 %")])
    write_docx(tmp_path / "junior" / "JO08.docx", one)
    write_docx(tmp_path / "junior" / "Stromy-juniorsky-okruh.docx", one)
    write_docx(
        tmp_path / "x" / "A.docx", report("020122A001", "020122A001", [("a", "50 cm", "1 %")])
    )
    write_docx(
        tmp_path / "x" / "B.docx", report("020122A001", "020122A001", [("a", "50 cm", "2 %")])
    )
    write_docx(
        tmp_path / "hriste" / "Strom č.1.docx", report("", "", [("a", "50 cm", "3 %")], False)
    )
    (tmp_path / "x" / "~$A.docx").write_bytes(b"lock file, not a zip")
    reps, problems = collect_reports(tmp_path)
    assert reps.tree_id.tolist() == ["010122a004"]
    assert reps.iloc[0].file.endswith("JO08.docx") and reps.iloc[0].n_copies == 2
    assert any("copies disagree" in p and "020122a001" in p for p in problems)
    assert any("no tree ID" in p for p in problems)
    assert not any("~$" in p for p in problems)


def test_labels_threshold_and_format(tmp_path):
    write_docx(tmp_path / "a.docx", report("020122A001", "020122A001", [("a", "150 cm", "30 %")]))
    write_docx(tmp_path / "b.docx", report("020122A002", "020122A002", [("a", "122 cm", "29 %")]))
    lab = protocol_labels(collect_reports(tmp_path)[0]).set_index("tree_id")
    # Word report labels are called protocol in the generated source table.
    assert set(lab.label_source) == {"protocol"}
    assert lab.loc["020122a001", "y30"] == 1.0 and lab.loc["020122a002", "y30"] == 0.0
    assert lab.loc["020122a001", "layers_height_m_pct"] == "1.5m:30.0"
    assert lab.loc["020122a002", "layers_height_m_pct"] == "1.22m:29.0"


def test_apply_replaces_and_lists_only_real_changes():
    labels = pd.DataFrame(
        {
            "tree_id": ["A1", "a2", "a3"],
            "label_source": ["protocol", "image_est", "protocol"],
            "defect_max_pct": [30.0, 12.7, 1.0],
            "y30": [1.0, 0.0, 0.0],
            "layers_height_m_pct": ["1.5m:30.0", "?m:12.7", "1.5m:1.0 0.5m:0.0"],
            "pred_photos": [67, 80, 61],
        }
    )
    prot = pd.DataFrame(
        {
            "tree_id": ["a1", "a2", "a3", "a4"],
            "label_source": ["protocol"] * 4,
            "defect_max_pct": [56.0, 13.0, 1.0, 40.0],
            "y30": [1.0, 0.0, 0.0, 1.0],
            "layers_height_m_pct": ["1.5m:30.0 0.5m:56.0", "1m:13.0", "0.5m:0.0 1.5m:1.0", "1m:40"],
        }
    )
    new, changes = apply_protocols(labels, prot)
    new = new.set_index("tree_id")
    assert new.loc["a1", "defect_max_pct"] == 56.0 and new.loc["a2", "label_source"] == "protocol"
    assert new.loc["a1", "pred_photos"] == 67 and new.loc["a4", "y30"] == 1.0
    assert changes.tree_id.tolist() == ["a1", "a2", "a4"]
    assert changes.set_index("tree_id").loc["a4", "source_before"] == "absent"
