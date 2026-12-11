"""CLI: pilot repeatability report (P2-T10; DR-45, DR-65, DR-71).

* tau test-retest SD across sessions of the same (tree, view slot)
* segmentation overlap (IoU / Dice) of the configured backend against manual masks

The tau tolerance must be fixed in advance (DR-65). Without --tau-tolerance the decision
is reported as "undecided". This script never edits configs/features.yaml.

Usage:
    python scripts/11_pilot_repeatability.py --config configs/features.yaml [--tau-tolerance 50]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from treescreen.common.config import ConfigError, load_config
from treescreen.data.loaders import TreeDataset
from treescreen.data.validate import validate_dataset
from treescreen.features.assemble import extract_features
from treescreen.features.config import load_feature_config
from treescreen.features.repeatability import (
    segmentation_overlap,
    tau_repeatability_decision,
    tau_test_retest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pilot repeatability report.")
    p.add_argument("--config", default="configs/features.yaml")
    p.add_argument("--paths-config", default=None)
    p.add_argument(
        "--tau-tolerance",
        type=float,
        default=None,
        help="pre-registered tau SD tolerance (DR-65), in tau units",
    )
    p.add_argument("--out-dir", default=None, help="default: <output_root>/pilot_repeatability")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        fcfg = load_feature_config(args.config)
        cfg = load_config(args.paths_config or fcfg.paths_config, require_data_root_exists=True)
    except ConfigError as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        return 2
    report = validate_dataset(cfg.data_root, cfg.dataset)
    if report.status != "VALID":
        print(f"Dataset validation: {report.status} — cannot run repeatability.", file=sys.stderr)
        return 1

    ds = TreeDataset.from_config(cfg)
    auto = extract_features(
        ds,
        fcfg,
        v_max=cfg.dataset.v_max,
        azimuth_slots=cfg.dataset.azimuth_slots_deg,
        all_sessions=True,
        keep_masks=True,
    )
    rep = tau_test_retest(auto.views)
    decision = tau_repeatability_decision(rep.pooled_sd, args.tau_tolerance)

    manual_cfg = replace(fcfg, segmentation=replace(fcfg.segmentation, backend="manual"))
    manual = extract_features(
        ds,
        manual_cfg,
        v_max=cfg.dataset.v_max,
        azimuth_slots=cfg.dataset.azimuth_slots_deg,
        all_sessions=True,
        keep_masks=True,
    )
    manual_masks = {
        vid: {"trunk": m.trunk, "cue": m.cue, "sealed": m.sealed_surface}
        for vid, m in manual.view_masks.items()
        if m.trunk.any()
    }
    auto_masks = {
        vid: {"trunk": m.trunk, "cue": m.cue, "sealed": m.sealed_surface}
        for vid, m in auto.view_masks.items()
        if vid in manual_masks
    }
    overlap = segmentation_overlap(auto_masks, manual_masks)

    out_dir = Path(args.out_dir) if args.out_dir else cfg.output_root / "pilot_repeatability"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.per_group.to_csv(out_dir / "tau_test_retest_groups.csv", index=False)
    overlap.to_csv(out_dir / "segmentation_overlap.csv", index=False)

    def _mean(kind: str, col: str) -> float | None:
        vals = overlap.loc[overlap["kind"] == kind, col].dropna()
        return None if vals.empty else float(np.mean(vals))

    summary = {
        "data_provenance": auto.manifest["data_provenance"],
        "segmentation_backend": auto.manifest["segmentation_backend"],
        "tau_pooled_sd": None if not np.isfinite(rep.pooled_sd) else rep.pooled_sd,
        "tau_units": rep.units,
        "tau_n_groups": rep.n_groups,
        "tau_n_measurements": rep.n_measurements,
        "tau_tolerance_DR65": args.tau_tolerance,
        "tau_decision_DR14": decision,
        "segmentation_overlap_views": int(overlap["view_id"].nunique()) if not overlap.empty else 0,
        "mean_iou": {k: _mean(k, "iou") for k in ("trunk", "cue", "sealed")},
        "mean_dice": {k: _mean(k, "dice") for k in ("trunk", "cue", "sealed")},
    }
    if summary["data_provenance"] == "synthetic":
        summary["notice"] = "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT"
        print("*** SYNTHETIC DATA — NOT A SCIENTIFIC RESULT ***")
    (out_dir / "repeatability_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
