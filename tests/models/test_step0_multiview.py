"""M0-M4 behind the TreeModel interface: leakage, determinism, approval gate, runner."""

import importlib.util
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import treescreen.models as models
from treescreen.anomaly.step0_detectors import fit_sound_detector
from treescreen.common.config import ConfigError
from treescreen.interfaces import build_fold, check_scores, load_bundle
from treescreen.interfaces import formats as F
from treescreen.interfaces.model import TreeModel
from treescreen.models.step0_multiview import (
    MultiViewConfig,
    MultiViewModel,
    _internal_splits,
    load_model_config,
)
from treescreen.pipeline.cv_runner import resolve_model_entry, run_cv
from treescreen.quantum.circuit import is_circuit_approved

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"
FAST = {"max_epochs": 12, "patience": 4, "n_seeds": 2, "n_seeds_internal": 1}
ALL = ["M0", "M1", "M2", "M3", "M4"]


@pytest.fixture(scope="module")
def fold():
    return build_fold(load_bundle(FIXTURE), 0, 0)


@pytest.mark.parametrize("model_id", ALL)
def test_model_follows_the_interface_and_repeats_exactly(model_id, fold):
    train, test = fold
    first = MultiViewModel(model_id, **FAST)
    assert isinstance(first, TreeModel)
    a = check_scores(first.fit(train).score(test), test, model_id)
    b = MultiViewModel(model_id, **FAST).fit(train).score(test)
    pd.testing.assert_series_equal(a, b.loc[a.index], check_names=False)
    assert a.between(0, 1).all()
    meta = first.metadata()
    assert not any(t in str(meta) for t in (*train.tree_ids, *test.tree_ids))
    assert meta["n_detector_parameters"] == {"M2": 22, "M4": 32}.get(model_id, 0)


@pytest.mark.parametrize("model_id", ["M0", "M2", "M4"])
def test_a_score_depends_on_that_tree_alone(model_id, fold):
    """Scoring one test tree alone gives the value it gets among the others."""
    train, test = fold
    model = MultiViewModel(model_id, **FAST).fit(train)
    together = model.score(test)
    tid = test.tree_ids[1]
    alone = replace(
        test,
        tree_ids=(tid,),
        context=test.context.loc[[tid]],
        feature_views=test.feature_views[test.feature_views.tree_id.eq(tid)],
        feature_trees=test.feature_trees.loc[[tid]],
    )
    assert model.score(alone).iloc[0] == pytest.approx(together[tid], abs=1e-6)


@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4"])
def test_detector_sees_sound_training_trees_only(model_id, fold):
    train, test = fold
    model = MultiViewModel(model_id, **FAST).fit(train)
    split = model.inputs_.split_
    used = set(split.fit_tree_ids) | set(split.heldback_tree_ids)
    assert used and used <= set(train.y.index[train.y.eq(0)])
    assert not used & set(test.tree_ids)


def test_internal_splits_keep_groups_whole_even_with_one_inner_fold_left(fold):
    train, _ = fold
    one_left = replace(train, inner_folds=train.inner_folds * 0)
    for data in (train, one_left):
        splits = _internal_splits(data)
        assert splits
        for fit_ids, val_ids in splits:
            assert not set(data.groups.loc[fit_ids]) & set(data.groups.loc[val_ids])
            assert set(fit_ids) | set(val_ids) == set(data.tree_ids)


def test_tree_without_usable_views_is_scored_from_covariates(fold):
    train, test = fold
    tid = test.tree_ids[0]
    views = test.feature_views.copy()
    row = views.tree_id.eq(tid)
    cues = [f"cue_{c}" for c in test.cue_order]
    views.loc[row, "mask"] = False
    views.loc[row, cues] = np.nan
    views.loc[row, [f"q_{c}" for c in test.cue_order]] = 0.0
    for model_id in ("M0", "M2"):
        scores = (
            MultiViewModel(model_id, **FAST).fit(train).score(replace(test, feature_views=views))
        )
        assert np.isfinite(scores[tid])


def test_view_with_one_missing_cue_is_treated_as_unusable(fold):
    """Contract C2/C4 convention; M0 and the gated models share the same view mask."""
    train, _ = fold
    views = train.feature_views.copy()
    first = views.index[views["mask"]][0]
    views.loc[first, "cue_lambda"], views.loc[first, "q_lambda"] = np.nan, 0.0
    changed = replace(train, feature_views=views)
    before = MultiViewModel("M0", **FAST).fit(train).inputs_.transform(train)["mask"].sum()
    after = MultiViewModel("M0", **FAST).fit(changed).inputs_.transform(changed)["mask"].sum()
    assert int(before - after) == 1


def test_m4_refuses_real_data_until_the_circuit_is_approved(fold):
    assert is_circuit_approved() is False
    train, test = fold
    real = replace(train, context=train.context.assign(data_provenance="real"))
    with pytest.raises(PermissionError, match="DR-31"):
        MultiViewModel("M4", **FAST).fit(real)
    MultiViewModel("M2", **FAST).fit(real)  # classical models are not affected
    fitted = MultiViewModel("M4", **FAST).fit(train)
    with pytest.raises(PermissionError, match="DR-31"):
        fitted.score(replace(test, context=test.context.assign(data_provenance="real")))


def test_quantum_detector_itself_refuses_real_data(fold):
    """The block also holds for code that calls the detector without going through M4."""
    train, _ = fold
    real = replace(train, context=train.context.assign(data_provenance="real"))
    with pytest.raises(NotImplementedError, match="DR-31"):
        fit_sound_detector(real, "quantum_ae")
    mixed = train.context.copy()
    mixed.iloc[0, mixed.columns.get_loc("data_provenance")] = "real"
    with pytest.raises(NotImplementedError, match="DR-31"):
        fit_sound_detector(replace(train, context=mixed), "quantum_ae")


def test_missing_tables_and_single_class_fail(fold):
    train, _ = fold
    with pytest.raises(ValueError, match="feature_views"):
        MultiViewModel("M0").fit(replace(train, feature_views=None))
    with pytest.raises(ValueError, match="both binary classes"):
        MultiViewModel("M0").fit(replace(train, y=train.y * 0))


def test_config_file_equals_the_code_defaults_and_rejects_unknown_keys(tmp_path):
    root = Path(__file__).resolve().parents[2]
    assert load_model_config(root / "configs" / "model.yaml") == MultiViewConfig()
    bad = tmp_path / "model.yaml"
    bad.write_text("model: {typo: 1}\ntrain: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="typo"):
        load_model_config(bad)
    assert {f.name for f in fields(MultiViewConfig)}
    with pytest.raises(ValueError, match="n_seeds"):
        MultiViewConfig(n_seeds=0)


def test_all_models_run_nested_in_the_shared_runner():
    bundle = load_bundle(FIXTURE)
    candidates = [{**FAST, "view_hidden": 8}, {**FAST, "view_hidden": 16}]
    specs = [models.make_multiview_spec(m, candidates) for m in ("M0", "M2", "M4")]
    result = run_cv(bundle, specs, repeats=[0], tuning_budget=2)
    folds = bundle.folds[bundle.folds["repeat"].eq(0)]
    assert F.validate_predictions(result["predictions"], folds) == []
    chosen = [
        f["selected_index"] for m in result["metadata"]["models"] for f in m["fold_selections"]
    ]
    assert set(chosen) <= {0, 1}
    with pytest.raises(ValueError, match="candidate"):
        models.make_multiview_spec("M0", [])


def test_ranking_score_is_not_tied_to_the_training_decay_rate():
    """No signal at all: calibrated scores rank pooled folds below chance, raw ones do not."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "30_model_sanity_study.py"
    spec = importlib.util.spec_from_file_location("sanity_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    fast = {**FAST, "max_epochs": 40}
    auc = {False: [], True: []}
    for seed in (1, 5, 11):
        bundle = study.synthetic_bundle(seed, signal=0.0)
        y = bundle.labels.set_index("tree_id")["decayed"].astype(int)
        for calibrate in auc:
            entry = models.make_multiview_spec("M0", [{**fast, "calibrate": calibrate}])
            assert entry.is_probability is calibrate
            pred = run_cv(bundle, [entry])["predictions"].set_index("tree_id")["score"]
            auc[calibrate].append(roc_auc_score(y.loc[pred.index], pred))
    assert np.mean(auc[True]) < np.mean(auc[False]) - 0.05
    assert 0.40 < np.mean(auc[False]) < 0.60


def test_gate_leaves_its_starting_point_during_training(fold):
    """Otherwise M1-M4 equal M0 and the M4-M2 test passes without testing anything."""
    train, _ = fold
    settings = {**FAST, "max_epochs": 60, "patience": 60}
    gamma = MultiViewModel("M2", **settings).fit(train).metadata()["gate_gamma"]
    assert np.abs(gamma).max() > 0.2


@pytest.mark.parametrize("name", ["B1cov", "B1", "B2", *ALL])
def test_registry_names_resolve_for_the_command_line(name):
    assert resolve_model_entry(f"treescreen.models:{name}").model_id == name
