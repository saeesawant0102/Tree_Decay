"""Tests for the time-of-flight labeller on synthetic data with a known relation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from treescreen.data.tof_labels import (
    BASE_FEATURES,
    evaluate,
    fit_labeller,
    label_trees,
    match_layers,
    sheet_only,
)


def synthetic(n_trees=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_trees):
        block = f"b{t % 12}"
        truth = float(np.clip(rng.gamma(0.8, 18), 0, 90))
        for h in (50, 100, 150):
            pct = float(np.clip(truth * rng.uniform(0.6, 1.0), 0, 100))
            core = pct / 100
            f = {k: 0.0 for k in BASE_FEATURES}
            for i, a in enumerate((50, 55, 60, 65, 70, 75, 80, 85, 90)):
                f[f"fr{a}"] = float(np.clip(core * (0.6 + 0.08 * i) + rng.normal(0, 0.02), 0, 1))
            f.update(q10=1 - core * 0.8, q25=1 - core * 0.6, q50=1 - core * 0.3, fr07=core * 0.7)
            f.update(longr=1 - core * 0.9 + rng.normal(0, 0.02), shortr=0.95)
            rows.append({"tree_id": f"t{t:03d}", "height_cm": h, "block": block, "pct": pct, **f})
    return pd.DataFrame(rows)


def test_match_layers_by_height_and_single_layer():
    layers = pd.DataFrame(
        {"tree_id": ["a", "a", "b"], "height_cm": [50, 150, 100], "longr": [1, 1, 1]}
    )
    labels = pd.DataFrame(
        {"tree_id": ["a", "b"], "layers_height_m_pct": ["1.5m:40.0 0.5m:10.0", "?m:7.0"]}
    )
    m = match_layers(layers, labels).sort_values(["tree_id", "height_cm"])
    assert m.pct.tolist() == [10.0, 40.0, 7.0]


def test_sheet_only_drops_playground_and_typo_ids():
    rows = pd.DataFrame({"tree_id": ["020122a101", "hs3", "010122a101", "030122A102"]})
    kept = sheet_only(rows, ["020122A101", "030122a102"])
    assert kept.tree_id.tolist() == ["020122a101", "030122A102"]


def test_labeller_recovers_relation_under_grouped_cv():
    data = synthetic()
    res = evaluate(data, repeats=1)
    assert res["layer_mae"] < 6 and res["tree_mae"] < 8
    assert res["sens"] > 0.8 and res["spec"] > 0.85


def test_fit_and_label_rule():
    data = synthetic()
    lab = fit_labeller(data)
    est = lab.tree_estimates(data)
    assert est.between(0, 100).all()
    sev = pd.Series(np.where(data.groupby("tree_id").pct.max() >= 30, 3, 0), index=est.index)
    sev.iloc[0] = np.nan
    out = label_trees(est, sev)
    assert out.loc[out.index[0], "status"] == "uncertain"
    conc = out[out.status == "concordant"]
    assert set(conc.y30.unique()) <= {0, 1}
    assert len(conc) > 0.8 * len(out)
