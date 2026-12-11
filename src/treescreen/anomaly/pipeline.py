"""Fold-local classical scoring; caller must supply a separate training partition."""

from .classical import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    PercentileScorer,
    UnentangledDetector,
)
from .scoring import score_views, sensitivity_audit
from .sound import SoundViewSet


def run_classical_fold(views, labels, train_tree_ids, *, threshold, seed, heldback_fraction=0.25):
    """Fit sound-only detectors within one fold and return view scores and audits.

    The caller controls CV boundaries and must supply explicitly prepared labels;
    this function does not conduct model selection or publish research results.
    """
    fit_set = SoundViewSet.from_tables(
        views,
        labels,
        train_tree_ids,
        threshold=threshold,
        seed=seed,
        heldback_fraction=heldback_fraction,
    )
    scores, audits, detectors = {}, {}, {}
    for detector in (MahalanobisDetector(), ClassicalAutoencoder(), UnentangledDetector()):
        detector.fit(fit_set, seed=seed)
        calibrator = PercentileScorer().fit(detector.distance(fit_set.heldback_views))
        scores[detector.name] = score_views(detector, calibrator, views)
        audits[detector.name] = sensitivity_audit(detector, fit_set.heldback_views)
        detectors[detector.name] = (detector, calibrator)
    return {
        "scores": scores,
        "audits": audits,
        "detectors": detectors,
        "fit_tree_ids": fit_set.fit_tree_ids,
        "heldback_tree_ids": fit_set.heldback_tree_ids,
        "seed": seed,
        "threshold": threshold,
        "heldback_fraction": heldback_fraction,
    }
