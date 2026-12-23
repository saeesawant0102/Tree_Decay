"""Estimate missing defect-area labels from ArborSonic raw time-of-flight data.

    # 1) features from every .f3d project (one row per scan height)
    python scripts/16_tof_labels.py extract --tomography <AiDecayData>/02-Tomography/01-Improved \
        --out tof_layers.csv
    # 2) validate by spatial group and label trees without a defect-area value
    python scripts/16_tof_labels.py label --layers tof_layers.csv \
        --labels hrdina_tree_labels.csv \
        --trees-info <AiDecayData>/Trees-info.xlsx --tomography <...>/01-Improved \
        --reports <...>/01-Improved --out labels_v3.csv

With ``--reports``, the ArborSonic Word reports under that folder are read again and replace
the labels of every sheet tree that has one (see ``treescreen.data.protocols``). The changes
are written next to the output as ``<out>.protocol_changes.csv``.

With ``--pictures`` (``SharedWithCustomer/Pictures-Tomograms``), the defect % measured from the
author's 3D tomogram pictures (``treescreen.data.tomogram_pictures``) becomes the label of every
tree without a report or image measurement; the time-of-flight estimate is then kept only as a
cross-check (columns ``tof_estimate_pct``, ``tof_status``). Order of label sources:
protocol > image_est > picture > tof_severity. Per-slice values go to ``<out>.picture_slices.csv``.

The label rule needs agreement between the time-of-flight estimate and the author's
severity score; disagreements are written as ``uncertain``. Exit codes: 0 ok, 2 config error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from treescreen.data.arborsonic import project_features, read_f3d  # noqa: E402
from treescreen.data.hrdina import read_xlsx_sheet, tomography_groups  # noqa: E402
from treescreen.data.protocols import (  # noqa: E402
    apply_protocols,
    collect_reports,
    protocol_labels,
)
from treescreen.data.tof_labels import (  # noqa: E402
    evaluate,
    fit_labeller,
    label_trees,
    match_layers,
    sheet_only,
)
from treescreen.data.tomogram_pictures import picture_labels  # noqa: E402


def extract(tomo: Path, out: Path) -> int:
    files: dict[str, Path] = {}
    for f in sorted(tomo.rglob("*.f3d")):
        tid = f.stem.lower()
        if tid not in files or "SharedWithCustomer" in files[tid].parts:
            files[tid] = f
    rows = []
    for tid, f in sorted(files.items()):
        try:
            for ft in project_features(read_f3d(f)):
                rows.append({"tree_id": tid, **ft})
        except Exception as exc:  # report and continue: one damaged file must not stop the run
            print(f"skip {f.name}: {exc}", file=sys.stderr)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} layers from {len(files)} projects -> {out}")
    return 0


def block_of(tid: str, groups: dict[str, str]) -> str:
    g = groups.get(tid, "?")
    return f"Mastov:{tid[:6]}" if g == "Tomograf-Mastov" else g


def apply_pictures(v2, folder, info, layers, sheet_ids, out: str) -> None:
    """Label trees without report or image measurement from the 3D pictures (in place)."""
    numbers = {
        str(t).lower(): int(float(n))
        for t, n in zip(info.TreeID, info["No."], strict=True)
        if str(t).strip() and str(n).strip()
    }
    heights: dict[str, list] = {}
    for tid, g in layers.groupby(layers.tree_id.str.lower(), sort=False):
        heights[tid] = [None if pd.isna(h) else float(h) for h in g.height_cm]
    pics, slices, problems = picture_labels(folder, numbers, heights)
    slices.to_csv(out + ".picture_slices.csv", index=False)
    pics = sheet_only(pics, sheet_ids).set_index("tree_id")
    print(f"pictures: {len(pics)} trees measured, {len(problems)} not usable")
    for msg in problems:
        print("picture problem:", msg)
    v2["picture_max_pct"] = pics.defect_max_pct.reindex(v2.index)
    v2["picture_flags"] = pics.picture_flags.reindex(v2.index)
    # check against trees that also have a report
    both = [t for t in pics.index if t in v2.index and v2.loc[t, "label_source"] == "protocol"]
    if both:
        rep = pd.to_numeric(v2.loc[both, "y30"])
        same = int((rep == pics.loc[both, "y30"]).sum())
        mae = (
            pd.to_numeric(v2.loc[both, "defect_max_pct"]) - pics.loc[both, "defect_max_pct"]
        ).abs()
        print(f"pictures vs reports: {same}/{len(both)} trees on the same side of 30 %, "
              f"tree maximum MAE {mae.mean():.1f} points")  # fmt: skip
    use = [t for t in pics.index if v2.loc[t, "label_source"] not in ("protocol", "image_est")]
    before = v2.loc[use, ["label_source", "y30"]].copy()
    for c in ["label_source", "defect_max_pct", "y30", "layers_height_m_pct"]:
        v2.loc[use, c] = pics.loc[use, c]
    tof = before[before.label_source == "tof_severity"]
    agree = int((pd.to_numeric(tof.y30) == pics.loc[tof.index, "y30"]).sum())
    print(f"picture labels used: {len(use)} (were {before.label_source.value_counts().to_dict()})")
    print(f"pictures vs time-of-flight labels: {agree}/{len(tof)} agree at 30 %")
    unc = before[before.label_source == "uncertain"]
    print(f"uncertain trees now labelled by pictures: {len(unc)}, "
          f"decayed {int(pics.loc[unc.index, 'y30'].sum())}")  # fmt: skip


def label(args) -> int:
    layers = pd.read_csv(args.layers, dtype={"tree_id": str})
    labels = pd.read_csv(args.labels, dtype={"tree_id": str})
    groups = tomography_groups(args.tomography.parents[1]) if args.tomography else {}
    layers["block"] = [block_of(t, groups) for t in layers.tree_id]
    info = read_xlsx_sheet(args.trees_info, "Data")
    severity = pd.to_numeric(
        info.set_index(info.TreeID.str.lower())["DecaySeveritySubjectivelyBasedOnTomo"],
        errors="coerce",
    )
    sheet_ids = info.TreeID.dropna().str.lower()
    if args.reports:
        reports, problems = collect_reports(args.reports)
        no_id = [m for m in problems if m.startswith("no tree ID")]
        print(f"reports without a tree ID (playground scans), skipped: {len(no_id)}")
        for msg in problems:
            if msg not in no_id:
                print("report problem:", msg)
        prot = sheet_only(protocol_labels(reports), sheet_ids)
        print(f"reports read: {len(reports)} trees, {len(prot)} of them in the tree sheet")
        labels, changes = apply_protocols(labels, prot)
        changes.to_csv(str(args.out) + ".protocol_changes.csv", index=False)
        print(f"labels changed by the reports: {len(changes)}")
        if len(changes):
            print(changes.to_string(index=False))
        stale = labels[
            (labels.label_source == "protocol") & ~labels.tree_id.str.lower().isin(prot.tree_id)
        ]
        if len(stale):
            print("protocol labels with no report (kept as given):", sorted(stale.tree_id))
    known_all = labels[labels.label_source.isin(["protocol", "image_est"])]
    known = sheet_only(known_all, sheet_ids)
    dropped = sorted(set(known_all.tree_id) - set(known.tree_id))
    print(f"not in the tree sheet, left out of training: {len(dropped)} {dropped}")
    train = match_layers(sheet_only(layers, sheet_ids), known)
    print(
        f"training: {len(train)} layers from {train.tree_id.nunique()} trees, "
        f"{train.block.nunique()} spatial groups"
    )
    report = evaluate(train, severity=severity, repeats=args.repeats)
    print("grouped CV:", json.dumps(report))
    lab = fit_labeller(train)
    todo = sheet_only(layers, sheet_ids)
    todo = todo[~todo.tree_id.str.lower().isin(known_all.tree_id.str.lower())]
    est = lab.tree_estimates(todo)
    out = label_trees(est, severity)
    v2 = labels.set_index("tree_id")
    for tid, r in out.iterrows():
        src = "tof_severity" if r.status == "concordant" else "uncertain"
        v2.loc[tid, "label_source"] = src
        v2.loc[tid, "defect_max_pct"] = r.estimate_pct if src == "tof_severity" else None
        v2.loc[tid, "y30"] = r.y30
        v2.loc[tid, "tof_estimate_pct"] = r.estimate_pct
        v2.loc[tid, "tof_status"] = r.status
    if args.pictures:
        apply_pictures(v2, args.pictures, info, layers, sheet_ids, str(args.out))
    # photo counts came from an incomplete early copy; use the inspection's photos_per_tree.csv
    v2 = v2.drop(columns=["pred_photos"], errors="ignore")
    outside = sorted(set(v2.index) - set(sheet_ids))
    print(f"rows not in the tree sheet, removed from the output: {outside}")
    v2 = v2[v2.index.isin(sheet_ids)]
    v2.reset_index().to_csv(args.out, index=False)
    Path(str(args.out) + ".report.json").write_text(
        json.dumps(
            {"cv": report, "lambda": lab.lam, "status": out.status.value_counts().to_dict()},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(out.status.value_counts().to_dict(), "->", args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--tomography", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    lb = sub.add_parser("label")
    lb.add_argument("--layers", required=True, type=Path)
    lb.add_argument("--labels", required=True, type=Path)
    lb.add_argument("--trees-info", required=True, type=Path)
    lb.add_argument("--tomography", type=Path, help="01-Improved folder, for spatial groups")
    lb.add_argument("--reports", type=Path, help="folder with the ArborSonic .docx reports")
    lb.add_argument("--pictures", type=Path, help="folder with the 3D tomogram pictures NNN.png")
    lb.add_argument("--out", required=True, type=Path)
    lb.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        if not args.tomography.is_dir():
            print(f"not found: {args.tomography}", file=sys.stderr)
            return 2
        return extract(args.tomography, args.out)
    for p in (args.layers, args.labels, args.trees_info, args.reports, args.pictures):
        if p is not None and not p.exists():
            print(f"not found: {p}", file=sys.stderr)
            return 2
    return label(args)


if __name__ == "__main__":
    raise SystemExit(main())
