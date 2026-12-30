"""CLI: extract Phase 2 feature tables (Contract C2) from a validated dataset root.

Usage:
    python scripts/03_extract_features.py --config configs/features.yaml
    python scripts/03_extract_features.py --config configs/features.yaml --out-dir /tmp/features

Exit codes: 0 = tables written and validated; 1 = dataset invalid/empty or feature
validation failed; 2 = configuration error.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from treescreen.common.config import ConfigError, load_config
from treescreen.common.manifest import build_run_manifest, write_run_manifest
from treescreen.data.loaders import TreeDataset
from treescreen.data.validate import validate_dataset
from treescreen.features.assemble import extract_features
from treescreen.features.config import load_feature_config
from treescreen.features.store import (
    load_feature_tables,
    validate_feature_tables,
    write_feature_tables,
)
from treescreen.features.viz import plot_descriptor_histograms, save_mask_pngs, save_overlay_png


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract Phase 2 feature tables.")
    p.add_argument("--config", default="configs/features.yaml", help="features.yaml path")
    p.add_argument(
        "--paths-config", default=None, help="override paths.yaml (default: from features.yaml)"
    )
    p.add_argument(
        "--out-dir", default=None, help="output directory (default: <data_root>/processed)"
    )
    p.add_argument("--save-masks", action="store_true", help="write interim mask PNGs")
    p.add_argument(
        "--save-qc", action="store_true", help="write QC overlay PNGs and descriptor plot"
    )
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
    print(f"Dataset validation: {report.status}")
    if report.status != "VALID":
        for e in report.errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        if report.status == "EMPTY_PENDING_REAL_DATA":
            print(
                "Dataset is an empty skeleton: nothing to extract (real data pending).",
                file=sys.stderr,
            )
        return 1

    if fcfg.cue_set == "park_rgb_v1":
        return _run_park(fcfg, cfg, args)

    save_masks = args.save_masks or fcfg.outputs.save_masks
    save_qc = args.save_qc or fcfg.outputs.save_qc_overlays
    ds = TreeDataset.from_config(cfg)
    result = extract_features(
        ds,
        fcfg,
        v_max=cfg.dataset.v_max,
        azimuth_slots=cfg.dataset.azimuth_slots_deg,
        keep_masks=save_masks or save_qc,
    )
    out_dir = Path(args.out_dir) if args.out_dir else cfg.data_root / fcfg.outputs.processed_dir
    try:
        paths = write_feature_tables(out_dir, result.views, result.trees, result.manifest)
    except ValueError as exc:
        print(f"FEATURE VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1
    errors = validate_feature_tables(load_feature_tables(out_dir))
    if errors:
        print("FEATURE VALIDATION FAILED after reload:", file=sys.stderr)
        for e in errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        return 1

    interim = cfg.data_root / fcfg.outputs.interim_dir
    if save_masks or save_qc:
        vid_to_tid = dict(
            zip(
                result.views["view_id"].astype(str),
                result.views["tree_id"].astype(str),
                strict=True,
            )
        )
        for vid, masks in result.view_masks.items():
            tid = vid_to_tid[vid]
            ann = result.view_annuli.get(vid)
            if save_masks:
                save_mask_pngs(interim / "masks" / tid, vid, masks, ann)
            if save_qc and masks.trunk.any():
                save_overlay_png(
                    interim / "qc" / tid / f"{vid}_overlay.png", ds.load_rgb(vid), masks, ann
                )
    if save_qc:
        plot_descriptor_histograms(
            result.views,
            interim / "qc" / "descriptor_histograms.png",
            result.manifest["data_provenance"],
        )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_manifest = build_run_manifest(
        config_dict={"features": fcfg.to_dict(), "paths": cfg.raw_paths_config},
        device="cpu",
        data_root=cfg.data_root,
        data_provenance=result.manifest["data_provenance"],
        seeds={"base_seed": cfg.base_seed},
        schema_version=cfg.dataset.schema_version,
        extra={
            "script": "03_extract_features",
            "feature_dir": str(out_dir.name),
            "feature_schema_version": fcfg.feature_schema_version,
        },
    )
    write_run_manifest(
        cfg.output_root / "runs" / f"03_extract_features_{stamp}" / "run_manifest.json",
        run_manifest,
    )

    m = result.manifest
    if m["data_provenance"] == "synthetic":
        print("*** SYNTHETIC DATA — NOT A SCIENTIFIC RESULT ***")
    names = ", ".join(paths[k].name for k in ("views", "trees", "manifest"))
    print(f"Wrote: {names} -> {out_dir}")
    print(
        f"Trees: {m['n_trees']} | view rows: {m['n_view_rows']} | "
        f"usable views: {m['n_usable_views']} | "
        f"valid lean fits: {m['n_lean_valid']} | tau: {m['tau_calibration_status']} | "
        f"segmentation: {m['segmentation_backend']}"
    )
    return 0


def _run_park(fcfg, cfg, args) -> int:
    """Cue set park_rgb_v1 (V3): Step 0 feature tables from precomputed trunk masks."""
    from treescreen.features.park import extract_park_features, write_park_feature_tables
    from treescreen.features.segmentation import ManualMaskSegmenter, build_segmenter

    ds = TreeDataset.from_config(cfg)
    if (cfg.data_root / fcfg.park.masks_dir).is_dir():
        seg = ManualMaskSegmenter(cfg.data_root, fcfg.park.masks_dir)
        backend = f"mask_files:{fcfg.park.masks_dir}"
    else:
        try:
            seg = build_segmenter(fcfg, cfg.data_root)
        except (ConfigError, FileNotFoundError, ImportError) as exc:
            print(
                f"CONFIGURATION ERROR: no masks in {fcfg.park.masks_dir} and {exc}", file=sys.stderr
            )
            return 2
        backend = fcfg.segmentation.backend
    views, trees, manifest = extract_park_features(ds, seg, fcfg, backend_name=backend)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else cfg.data_root / fcfg.outputs.processed_dir / "features_park"
    )
    try:
        write_park_feature_tables(out_dir, views, trees, manifest)
    except ValueError as exc:
        print(f"FEATURE VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1
    if manifest["data_provenance"] == "synthetic":
        print("*** SYNTHETIC DATA — NOT A SCIENTIFIC RESULT ***")
    usable = int(views["mask"].sum())
    print(
        f"park_rgb_v1 features -> {out_dir} | trees: {len(trees)} | usable views: {usable} | "
        f"masks: {backend} | a measured: {manifest['a_measured']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
