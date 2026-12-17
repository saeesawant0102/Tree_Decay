"""V1 segmentation v2: prompt building, candidate choice, cleaning and fallbacks (stand-in SAM)."""

from __future__ import annotations

import numpy as np
import pytest

from treescreen.features.config import ColorThresholdConfig
from treescreen.features.repeatability import iou
from treescreen.features.segmentation import (
    ColorThresholdSegmenter,
    SamTrunkSegmenter,
    segment_trunk,
)
from treescreen.features.segmentation.v2 import V2Config, build_prompts, candidate_score, clean_mask
from treescreen.features.synthetic_scenes import Camera, TreeSpec, render_view

pytestmark = pytest.mark.synthetic


@pytest.fixture(scope="module")
def scene() -> dict[str, np.ndarray]:
    return render_view(
        TreeSpec(radius_m=0.25, t_east=0.04), 60.0, 6.0, Camera(), np.random.default_rng(3)
    )


class StandInSam:
    """Mimics SamPredictor: returns fixed candidates and records the prompts it got."""

    def __init__(self, candidates: list[np.ndarray], scores: list[float]) -> None:
        self.candidates, self.scores, self.calls = candidates, scores, []

    def set_image(self, image, image_format="RGB"):
        self.image_shape = image.shape

    def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=True):
        self.calls.append((point_coords, point_labels, box))
        return np.stack(self.candidates), np.array(self.scores), None


def test_prompts_centre_and_from_classical(scene) -> None:
    h, w = scene["trunk"].shape
    pts, labels, box, src = build_prompts((h, w), V2Config())
    assert src == "centre" and (labels == 1).sum() == 4 and (labels == 0).sum() == 2
    assert np.allclose(pts[labels == 1][:, 0], 0.5 * (w - 1))
    pts2, labels2, box2, src2 = build_prompts((h, w), V2Config(), scene["trunk"])
    assert src2 == "classical"
    for x, y in pts2[labels2 == 1]:
        assert scene["trunk"][
            int(round(y)), int(round(x))
        ], "classical prompts must sit on the trunk"
    assert (
        box2[0] <= np.nonzero(scene["trunk"])[1].min()
        and box2[2] >= np.nonzero(scene["trunk"])[1].max()
    )


def test_selects_trunk_over_background_and_small_blob(scene) -> None:
    trunk = scene["trunk"]
    everything = np.ones_like(trunk)
    blob = np.zeros_like(trunk)
    blob[250:262, 110:130] = True
    sam = StandInSam([everything, trunk, blob], [0.97, 0.90, 0.99])
    res = segment_trunk(scene["rgb"], predictor=sam)
    assert res.method == "sam" and res.prompt_source == "centre"
    assert iou(res.mask, trunk) > 0.99 and 0 < res.score <= 1
    assert sam.calls and sam.calls[0][2].shape == (4,)


def test_clean_mask_keeps_prompted_component_and_fills_holes() -> None:
    m = np.zeros((40, 30), bool)
    m[5:35, 12:18] = True
    m[20, 14] = False  # hole
    m[2:4, 1:3] = True  # stray blob
    out = clean_mask(m, np.array([[15.0, 10.0]]))
    assert out[20, 14] and not out[2, 1] and out.sum() == 30 * 6


def test_candidate_score_rules() -> None:
    cfg = V2Config()
    tall = np.zeros((100, 60), bool)
    tall[10:95, 25:35] = True
    pos = np.array([[30.0, 40.0], [30.0, 70.0]])
    assert candidate_score(tall, 0.9, cfg, pos) > 0
    short = np.zeros_like(tall)
    short[80:95, 25:35] = True
    assert candidate_score(short, 0.99, cfg, pos) == 0  # too short and misses the prompts
    assert candidate_score(tall, 0.9, cfg, np.array([[5.0, 40.0], [5.0, 70.0]])) == 0  # off-prompt


def test_fallbacks(scene) -> None:
    classical = ColorThresholdSegmenter(ColorThresholdConfig())
    only_classical = segment_trunk(scene["rgb"], classical=classical)
    assert only_classical.method == "classical" and iou(only_classical.mask, scene["trunk"]) > 0.99
    nothing = segment_trunk(np.full((50, 40, 3), 200, np.uint8))
    assert nothing.method == "none" and not nothing.ok
    useless = StandInSam([np.zeros_like(scene["trunk"])], [0.99])
    fb = segment_trunk(scene["rgb"], predictor=useless, classical=classical)
    assert fb.method == "classical" and "fallback_classical" in fb.notes
    with pytest.raises(ValueError):
        segment_trunk(scene["rgb"].astype(float))


def test_sam_backend_marks_cue_as_not_measured(scene) -> None:
    seg = SamTrunkSegmenter(StandInSam([scene["trunk"]], [0.9]))
    m = seg.segment(scene["rgb"], tree_id="T", view_id="V")
    assert m.backend == "sam" and m.trunk.any() and not m.cue_measured
    assert any(n.startswith("method=sam") for n in m.notes)
    fail = SamTrunkSegmenter(StandInSam([np.zeros_like(scene["trunk"])], [0.9])).segment(
        scene["rgb"], tree_id="T", view_id="V"
    )
    assert not fail.trunk.any()
