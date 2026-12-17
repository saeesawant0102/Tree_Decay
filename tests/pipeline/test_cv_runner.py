"""Unit tests for S3 CV runner, inner-fold tuning, equal budget, metadata, and CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from treescreen.interfaces import RandomScoreModel, load_bundle
from treescreen.interfaces import formats as F
from treescreen.pipeline import DummyCovariateModel, ModelSpec, run_cv

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"
REPO = Path(__file__).resolve().parents[2]


def test_runner_fits_models_deterministically_and_writes_metadata(tmp_path: Path) -> None:
    bundle = load_bundle(FIXTURE)
    out_dir = tmp_path / "run1"
    res1 = run_cv(
        bundle,
        [RandomScoreModel, lambda: DummyCovariateModel(model_id="dummy_cov", use_cues=True)],
        run_id="s3_check",
        out_dir=out_dir,
    )
    res2 = run_cv(
        bundle,
        [RandomScoreModel, lambda: DummyCovariateModel(model_id="dummy_cov", use_cues=True)],
        run_id="s3_check",
    )
    pd_pred = res1["predictions"]
    assert F.validate_predictions(pd_pred, bundle.folds) == []
    assert set(pd_pred["model_id"]) == {"random", "dummy_cov"}
    assert pd_pred.equals(res2["predictions"])

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "s3_check"
    assert meta["data_provenance"] == "synthetic"
    assert "SYNTHETIC DATA" in meta["notice"]
    assert meta["git_commit"] is not None
    assert len(meta["config_hash"]) == 64
    assert len(meta["checksums"]["labels_sha256"]) == 64
    assert len(meta["checksums"]["folds_sha256"]) == 64
    assert (out_dir / "predictions.csv").exists()


def test_runner_inner_tuning_and_equal_budget_enforcement() -> None:
    bundle = load_bundle(FIXTURE)
    spec_a = ModelSpec(
        model_id="M_A",
        candidates=(
            lambda: DummyCovariateModel(model_id="M_A", c_reg=0.1),
            lambda: DummyCovariateModel(model_id="M_A", c_reg=1.0),
        ),
        candidate_configs=({"C": 0.1}, {"C": 1.0}),
        is_probability=True,
    )
    spec_b = ModelSpec(
        model_id="M_B",
        candidates=(
            lambda: DummyCovariateModel(model_id="M_B", c_reg=0.2, use_cues=True),
            lambda: DummyCovariateModel(model_id="M_B", c_reg=2.0, use_cues=True),
        ),
        candidate_configs=({"C": 0.2}, {"C": 2.0}),
        is_probability=True,
    )
    res = run_cv(bundle, [spec_a, spec_b], tuning_budget=2, selection_metric="pr_auc")
    for m_meta in res["metadata"]["models"]:
        assert m_meta["n_candidates_evaluated"] == 2
        assert len(m_meta["fold_selections"]) == 8  # 2 repeats x 4 outer folds
        for sel in m_meta["fold_selections"]:
            assert len(sel["inner_scores"]) == 2
            assert sel["selected_index"] in (0, 1)

    # Unequal candidate count across tuned models must fail under DR-17
    spec_unequal = ModelSpec(
        model_id="M_C",
        candidates=(
            lambda: DummyCovariateModel(model_id="M_C", c_reg=0.1),
            lambda: DummyCovariateModel(model_id="M_C", c_reg=1.0),
            lambda: DummyCovariateModel(model_id="M_C", c_reg=10.0),
        ),
    )
    with pytest.raises(ValueError, match="equal tuning budget"):
        run_cv(bundle, [spec_a, spec_unequal], enforce_equal_budget=True)

    with pytest.raises(ValueError, match="tuning_budget"):
        run_cv(bundle, [spec_unequal], tuning_budget=2, budget_policy="strict")


def test_runner_refuses_banned_inputs_and_po_masks(tmp_path: Path) -> None:
    root = Path(shutil.copytree(FIXTURE, tmp_path / "b"))
    bundle = load_bundle(root, validate=True)

    bad_ctx = bundle.context.copy()
    bad_ctx["survey_date"] = "2022-05-01"
    bad_bundle = load_bundle(root, validate=True)
    bad_bundle.context = bad_ctx
    with pytest.raises(ValueError, match="banned"):
        run_cv(bad_bundle, [RandomScoreModel])

    po_bundle = load_bundle(root, validate=True)
    po_bundle.masks = po_bundle.masks.copy()
    po_bundle.masks.loc[0, "mask_path"] = "annotations/masks/Po/FAKE001_s0_trunk.png"
    with pytest.raises(ValueError, match="Po"):
        run_cv(po_bundle, [RandomScoreModel])


def test_cli_run_cv_with_shuffle_and_evaluate(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_i2"
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "20_run_cv.py"),
            "--bundle",
            str(FIXTURE),
            "--out",
            str(out_dir),
            "--model",
            "random",
            "--model",
            "dummy_cov",
            "--shuffle",
            "global",
            "--seed",
            "12345",
            "--n-boot",
            "50",
            "--evaluate",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert (out_dir / "predictions.csv").exists()
    assert (out_dir / "run_metadata.json").exists()
    assert (out_dir / "effective_labels.csv").exists()
    assert (out_dir / "eval" / "summary_metrics.csv").exists()

    # Refuses non-empty output folder
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "20_run_cv.py"),
            "--bundle",
            str(FIXTURE),
            "--out",
            str(out_dir),
            "--model",
            "random",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r2.returncode == 2
