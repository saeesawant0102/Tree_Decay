"""S8 integration checks: runner compatibility with existing Step 0 TreeModel classes."""

from __future__ import annotations

from pathlib import Path

import pytest

from treescreen.evaluation import evaluate_bundle_predictions
from treescreen.interfaces import RandomScoreModel, TreeModel, load_bundle
from treescreen.interfaces import formats as F
from treescreen.pipeline import DummyCovariateModel, run_cv

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


def test_runner_compatible_with_existing_step0_models() -> None:
    bundle = load_bundle(FIXTURE)
    assert isinstance(RandomScoreModel(), TreeModel)
    assert isinstance(DummyCovariateModel(), TreeModel)

    res = run_cv(
        bundle,
        [
            RandomScoreModel,
            lambda: DummyCovariateModel(model_id="B1cov", use_cues=False),
            lambda: DummyCovariateModel(model_id="M0", use_cues=True),
        ],
        run_id="s8_compat",
    )
    assert F.validate_predictions(res["predictions"], bundle.folds) == []

    ev = evaluate_bundle_predictions(
        res["predictions"],
        res["effective_labels"],
        bundle.groups,
        n_boot=100,
        seed=12345,
        probability_models={"B1cov", "M0"},
    )
    assert set(ev["models_summary"]["model_id"]) == {"random", "B1cov", "M0"}
    assert set(ev["paired_comparisons"]["metric"]) == {"recall_at_budget", "pr_auc", "roc_auc"}
