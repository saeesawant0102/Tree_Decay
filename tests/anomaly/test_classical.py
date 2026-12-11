import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    PercentileScorer,
    SoundViewSet,
    UnentangledDetector,
)
from treescreen.anomaly.pipeline import run_classical_fold
from treescreen.anomaly.scoring import score_views, sensitivity_audit
from treescreen.anomaly.sound import prepare_tomography_labels


def tables():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(8):
        for v in range(3):
            rows.append([f"t{i}", f"t{i}_v{v}", True, *rng.normal(size=4)])
    views = pd.DataFrame(
        rows, columns=["tree_id", "view_id", "mask", "cue_a", "cue_s", "cue_lambda", "cue_tau"]
    )
    labels = pd.DataFrame(
        {
            "tree_id": [f"t{i}" for i in range(8)],
            "compromised_fraction": [0.1] * 6 + [0.7, np.nan],
            "quality_ok": [True] * 8,
        }
    )
    return views, labels


def test_sound_split_is_tree_disjoint_and_excludes_test_unsound_unknown():
    views, labels = tables()
    s = SoundViewSet.from_tables(
        views, labels, [f"t{i}" for i in range(1, 8)], threshold=0.3, seed=4
    )
    assert set(s.fit_tree_ids).isdisjoint(s.heldback_tree_ids)
    assert set(s.fit_tree_ids + s.heldback_tree_ids) == {f"t{i}" for i in range(1, 6)}
    assert s.fit_views.shape[1] == 4
    s2 = SoundViewSet.from_tables(
        views, labels, [f"t{i}" for i in range(1, 8)], threshold=0.3, seed=4
    )
    assert s.fit_tree_ids == s2.fit_tree_ids


def test_duplicate_label_and_bad_reference_rejected():
    views, labels = tables()
    with pytest.raises(ValueError):
        SoundViewSet.from_tables(
            views, pd.concat([labels, labels.iloc[:1]]), ["t0", "t1"], threshold=0.3, seed=0
        )
    with pytest.raises(ValueError):
        PercentileScorer().fit(np.array([]))


def test_c1_tomography_requires_explicit_quality_and_converts_percent():
    tomo = pd.DataFrame(
        {
            "tree_id": ["a", "b", "c"],
            "compromised_pct": [10, 30, 0],
            "quality_flag": ["ok", None, "uncertain"],
            "ambiguous_flag": [False, False, True],
        }
    )
    with pytest.raises(ValueError):
        prepare_tomography_labels(tomo, accepted_quality_flags=set())
    labels = prepare_tomography_labels(tomo, accepted_quality_flags={"ok"})
    assert labels.quality_ok.tolist() == [True, False, False]
    np.testing.assert_allclose(labels.compromised_fraction, [0.1, 0.3, 0])


def test_strict_percentile_ties_and_bounds():
    p = PercentileScorer().fit(np.array([1.0, 1.0, 2.0]))
    np.testing.assert_allclose(p.transform(np.array([0.0, 1.0, 2.0, 3.0])), [0, 0, 2 / 3, 1])


def test_detectors_finite_and_mahalanobis_shift():
    views, labels = tables()
    s = SoundViewSet.from_tables(views, labels, [f"t{i}" for i in range(8)], threshold=0.3, seed=7)
    for cls in (MahalanobisDetector, UnentangledDetector):
        d = cls().fit(s, seed=7)
        assert np.isfinite(d.distance(s.heldback_views)).all()
        assert (d.distance(s.heldback_views) >= 0).all()
    d = MahalanobisDetector().fit(s)
    assert d.distance(d.mean_[None, :] + 10 * d.scale_).item() > d.distance(d.mean_[None, :]).item()


def test_autoencoder_reproducibility_and_parameter_count():
    views, labels = tables()
    s = SoundViewSet.from_tables(views, labels, [f"t{i}" for i in range(8)], threshold=0.3, seed=7)
    a = ClassicalAutoencoder(epochs=4).fit(s, seed=13)
    b = ClassicalAutoencoder(epochs=4).fit(s, seed=13)
    assert sum(p.numel() for p in a.model_.parameters()) == a.n_trainable_params == 22
    np.testing.assert_allclose(a.distance(s.heldback_views), b.distance(s.heldback_views))


def test_scoring_keeps_invalid_rows_and_audit_covers_all_cues():
    views, labels = tables()
    s = SoundViewSet.from_tables(views, labels, [f"t{i}" for i in range(8)], threshold=0.3, seed=7)
    detector = MahalanobisDetector().fit(s)
    scorer = PercentileScorer().fit(detector.distance(s.heldback_views))
    views.loc[0, "cue_tau"] = np.nan
    views.loc[1, "mask"] = False
    scored = score_views(detector, scorer, views)
    assert scored.view_id.tolist() == views.view_id.tolist()
    assert scored.rho.iloc[:2].isna().all()
    assert scored.rho.iloc[2:].between(0, 1).all()
    audit = sensitivity_audit(detector, s.heldback_views)
    assert len(audit) == 8 and audit.auc.between(0, 1).all()


def test_fold_pipeline_keeps_test_trees_out_of_fit_and_calibration():
    views, labels = tables()
    result = run_classical_fold(
        views, labels, [f"t{i}" for i in range(1, 8)], threshold=0.3, seed=7
    )
    assert "t0" not in result["fit_tree_ids"] + result["heldback_tree_ids"]
    assert set(result["scores"]) == {"mahalanobis", "classical_ae", "unentangled"}
    assert all(len(frame) == len(views) for frame in result["scores"].values())
