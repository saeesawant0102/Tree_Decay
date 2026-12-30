"""Ready-made model entries for ``scripts/20_run_cv.py --model treescreen.models:<name>``.

Each entry runs one fixed configuration and returns a score for ranking, not a probability.
The baselines are class-balanced like M0-M4, so the pooled comparison treats both alike.
The tuning grid and its budget are still open (DR-61), so none is hidden here: pass agreed
candidates to ``make_multiview_spec``.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import partial

from treescreen.anomaly.step0_baselines import make_baseline_spec
from treescreen.models.step0_multiview import MultiViewConfig, MultiViewModel
from treescreen.pipeline.cv_runner import ModelSpec


def make_multiview_spec(
    model_id: str, candidates: list[dict], base: MultiViewConfig | None = None
) -> ModelSpec:
    """Candidates for the nested runner; each dict overrides fields of ``base``."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    base = base or MultiViewConfig()
    for overrides in candidates:
        MultiViewModel(model_id, base, **overrides)  # reject bad settings before the run
    return ModelSpec(
        model_id=model_id,
        candidates=tuple(partial(MultiViewModel, model_id, base, **c) for c in candidates),
        candidate_configs=tuple(dict(c) for c in candidates),
        is_probability=all({**asdict(base), **c}["calibrate"] for c in candidates),
    )


B1cov = make_baseline_spec("B1cov", [{"c_reg": 1.0}], class_weight="balanced")
B1 = make_baseline_spec("B1", [{"c_reg": 1.0}], class_weight="balanced")
B2 = make_baseline_spec("B2", [{"max_leaf_nodes": 31}], class_weight="balanced")
M0 = make_multiview_spec("M0", [{}])
M1 = make_multiview_spec("M1", [{}])
M2 = make_multiview_spec("M2", [{}])
M3 = make_multiview_spec("M3", [{}])
M4 = make_multiview_spec("M4", [{}])
