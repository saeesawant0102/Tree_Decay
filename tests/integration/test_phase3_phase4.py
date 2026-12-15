"""Integration tests: Phase 2 C2 -> Phase 3 C3 -> Phase 4 quantum/gating -> Contract C4.

SYNTHETIC DATA ONLY — demonstrates software integration, not scientific validity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from treescreen.anomaly import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    PercentileScorer,
    SoundViewSet,
    UnentangledDetector,
)
from treescreen.anomaly.scoring import score_views, sensitivity_audit
from treescreen.features.store import load_feature_tables, write_feature_tables
from treescreen.gating import DynamicGate, build_gated_inputs_for_model, gate_view_arrays
from treescreen.quantum import (
    DR31_BLOCK_MESSAGE,
    QuantumAutoencoder,
    UnentangledCircuitDetector,
    compare_analytic_vs_closed_form,
)

pytestmark = [pytest.mark.synthetic, pytest.mark.quantum]


def _make_synthetic_c2(scene_extraction, scene_root: Path, tmp_path: Path):
    trees = scene_extraction.trees.copy()
    trees["street_block_id"] = trees.tree_id
    trees["ward_id"] = trees.tree_id
    features_dir = tmp_path / "features"
    write_feature_tables(features_dir, scene_extraction.views, trees, scene_extraction.manifest)
    labels = pd.read_csv(scene_root / "metadata" / "tomography.csv")
    labels_path = tmp_path / "tomo.csv"
    labels.to_csv(labels_path, index=False)
    train_ids = labels.tree_id.iloc[:-1].tolist()
    test_id = labels.tree_id.iloc[-1]
    split = {
        "block5": {"folds": [{"fold": 0, "train_tree_ids": train_ids, "test_tree_ids": [test_id]}]}
    }
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(split), encoding="utf-8")
    return features_dir, labels_path, split_path, train_ids, test_id


def test_phase3_to_phase4_gate_and_unentangled_integration(scene_root, scene_extraction, tmp_path):
    features_dir, labels_path, _, train_ids, _ = _make_synthetic_c2(
        scene_extraction, scene_root, tmp_path
    )
    ft = load_feature_tables(features_dir)
    tomo = pd.read_csv(labels_path)
    from treescreen.anomaly.sound import prepare_tomography_labels

    labels = prepare_tomography_labels(tomo, accepted_quality_flags={"ok"})
    fit_set = SoundViewSet.from_tables(ft.views, labels, train_ids, threshold=1.0, seed=12345)

    # 1. Phase 3 closed-form unentangled scorer <-> Phase 4 PennyLane circuit control
    comp = compare_analytic_vs_closed_form(fit_set, fit_set.heldback_views, seed=12345)
    assert comp["analytic_equivalent"] is True

    # 2. Phase 3 PercentileScorer -> Phase 4 UnentangledCircuitDetector & audit
    ctrl = UnentangledCircuitDetector(shots=None, seed=12345).fit(fit_set, seed=12345)
    cal = PercentileScorer().fit(ctrl.distance(fit_set.heldback_views))
    scored = score_views(ctrl, cal, ft.views)
    assert list(scored.columns) == ["view_id", "detector", "distance", "rho"]
    audit = sensitivity_audit(ctrl, fit_set.heldback_views)
    assert len(audit) == 8

    # 3. Phase 3 detectors -> Phase 4 DynamicGate -> Contract C4 shapes for Phase 5
    va = ft.view_matrix()
    valid_mask = va.mask & np.isfinite(va.X).all(axis=-1)
    # Build safe ViewArrays with effective mask for DynamicGate
    x_clean = va.X.copy()
    x_clean[~valid_mask] = np.nan

    gate = DynamicGate()
    with torch.no_grad():
        gate.gamma.fill_(0.25)

    for model_id, det in (
        ("M1", MahalanobisDetector()),
        ("M2", ClassicalAutoencoder(epochs=5)),
        ("M3", UnentangledDetector()),
    ):
        det.fit(fit_set, seed=12345)
        scorer = PercentileScorer().fit(det.distance(fit_set.heldback_views))
        df_scores = score_views(det, scorer, ft.views)
        rho_map = dict(zip(df_scores["view_id"], df_scores["rho"], strict=True))
        rho_mat = np.full(va.mask.shape, np.nan, dtype=np.float32)
        for row in ft.views.itertuples(index=False):
            i = va.tree_ids.index(str(row.tree_id))
            rho_mat[i, int(row.view_slot)] = rho_map[str(row.view_id)]

        # Restrict mask to complete finite-cue views per Contract C2/C4
        va_effective = type(va)(
            tree_ids=va.tree_ids,
            X=x_clean,
            mask=valid_mask,
            Q=va.Q,
            azimuth=va.azimuth,
            t=va.t,
        )
        z, g = gate_view_arrays(va_effective, model_or_detector=model_id, gate=gate, rho=rho_mat)
        assert z.shape == (len(va.tree_ids), 6, 4)
        assert g.shape == (len(va.tree_ids), 6, 4)
        assert ((g > 0) & (g < 2)).all()
        assert torch.equal(z[torch.tensor(~valid_mask)], torch.zeros((int((~valid_mask).sum()), 4)))

    # 4. M0 identity and M4 DR-31 block check
    z0, g0 = build_gated_inputs_for_model(
        "M0",
        torch.as_tensor(x_clean),
        torch.as_tensor(va.Q),
        torch.as_tensor(valid_mask),
    )
    assert torch.equal(g0, torch.ones_like(g0))
    assert z0.shape == (len(va.tree_ids), 6, 4)

    with pytest.raises(NotImplementedError, match=DR31_BLOCK_MESSAGE):
        QuantumAutoencoder().fit(fit_set, seed=12345)


def test_cli_05_refuses_qae_and_runs_unentangled_control(
    scene_root, scene_extraction, tmp_path, capsys
):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_quantum_anomaly", Path("scripts/05_run_quantum_anomaly.py")
    )
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    features_dir, labels_path, split_path, _, _ = _make_synthetic_c2(
        scene_extraction, scene_root, tmp_path
    )

    base_args = [
        "--config",
        "configs/quantum.yaml",
        "--features-dir",
        str(features_dir),
        "--labels",
        str(labels_path),
        "--c1-labels",
        "--accept-quality",
        "ok",
        "--splits",
        str(split_path),
        "--split-kind",
        "block5",
        "--fold",
        "0",
        "--threshold",
        "1.0",
        "--provenance",
        "synthetic",
        "--out",
        str(tmp_path / "out_qae"),
    ]

    # Refuses QAE mode when DR-31 is unapproved
    rc_qae = cli_mod.main([*base_args, "--mode", "qae"])
    captured = capsys.readouterr()
    assert rc_qae != 0
    assert DR31_BLOCK_MESSAGE in captured.err
    assert not (tmp_path / "out_qae").exists()

    # Runs unentangled control cleanly (analytic + 1k/5k/10k shots)
    ctrl_args = base_args.copy()
    ctrl_args[ctrl_args.index("--out") + 1] = str(tmp_path / "out_ctrl")
    rc_ctrl = cli_mod.main([*ctrl_args, "--mode", "unentangled_control"])
    assert rc_ctrl == 0
    manifest = json.loads((tmp_path / "out_ctrl" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dr31_approved"] is False
    assert manifest["qae_status"] == DR31_BLOCK_MESSAGE
    assert manifest["is_hardware_result"] is False
    assert manifest["analytic_vs_closed_form"]["analytic_equivalent"] is True
    assert [r["shots"] for r in manifest["finite_shot_deviations"]] == [1_000, 5_000, 10_000]
    assert "NOT A SCIENTIFIC RESULT" in manifest["notice"]
    assert (tmp_path / "out_ctrl" / "unentangled_circuit_analytic_scores.csv").exists()
    assert (tmp_path / "out_ctrl" / "unentangled_circuit_primary_shots_scores.csv").exists()
    assert (tmp_path / "out_ctrl" / "unentangled_circuit_audit.csv").exists()
