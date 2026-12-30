"""Synthetic sanity study of M0-M4 at the size of the real study (K2, K4, K7, K8).

Makes invented data sets with 143 trees in 31 groups (39 decayed, 6 views each) and runs
grouped CV on them. Two questions:

* ``--signal 0``: with no signal, how far from 0.5 does the pooled ROC-AUC wander? This is
  what the I2 pass band has to allow for.
* ``--signal > 0``: do the models find a cue signal that the covariates do not carry?

SYNTHETIC DATA - NOT A SCIENTIFIC RESULT. It reads no real file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import treescreen.models as models
from treescreen.data.splits import make_repeated_grouped_folds
from treescreen.evaluation.metrics import compute_metric
from treescreen.interfaces import formats as F
from treescreen.interfaces.bundle import Bundle, validate_bundle
from treescreen.pipeline.cv_runner import run_cv

N_TREES, N_GROUPS, N_DECAYED = 143, 31, 39
GENERA = (
    ("Picea", "conifer"),
    ("Acer", "broadleaf"),
    ("Fagus", "broadleaf"),
    ("Tilia", "broadleaf"),
)


def synthetic_bundle(seed: int, signal: float) -> Bundle:
    """One invented data set; ``signal`` shifts cues a and omega of decayed trees, in SD."""
    rng = np.random.default_rng(seed)
    ids = [f"SYN{i:03d}" for i in range(N_TREES)]
    # uneven group sizes, every group at least one tree
    extra = rng.multinomial(N_TREES - N_GROUPS, rng.dirichlet(np.full(N_GROUPS, 0.9)))
    group = np.repeat(np.arange(N_GROUPS), 1 + extra)
    # decay clusters by group, as it does by site and month in the real counts
    risk = rng.normal(0, 0.7, N_GROUPS)[group] + rng.gumbel(size=N_TREES)
    decayed = np.zeros(N_TREES, dtype=int)
    decayed[np.argsort(-risk)[:N_DECAYED]] = 1
    genus = rng.integers(0, len(GENERA), N_TREES)
    prov = {"data_provenance": "synthetic"}
    context = pd.DataFrame(
        {
            "tree_id": ids,
            "genus": [GENERA[g][0] for g in genus],
            "leaf_type": [GENERA[g][1] for g in genus],
            "height_m": rng.uniform(8, 30, N_TREES).round(1),
            "dbh_cm": rng.uniform(20, 90, N_TREES).round(1),
            **prov,
        }
    )
    groups = pd.DataFrame(
        {
            "tree_id": ids,
            "group_id": [f"g{g:02d}" for g in group],
            "site_id": [f"site_{g % 2}" for g in group],
            **prov,
        }
    )
    labels = pd.DataFrame(
        {
            "tree_id": ids,
            "label_status": "labelled",
            "decayed": decayed.astype(object),
            "threshold_pct": 30.0,
            **prov,
        }
    )
    cue_order = F.CUE_SETS[F.DEFAULT_CUE_SET]
    tree_level = rng.normal(size=(N_TREES, 4))
    view_level = rng.normal(size=(N_TREES, 6, 4))
    cues = (tree_level[:, None, :] + view_level) / np.sqrt(2)
    cues[:, :, [0, 3]] += signal * decayed[:, None, None]
    views = pd.DataFrame(
        {
            "tree_id": np.repeat(ids, 6),
            "view_id": [f"{t}_sess01_s{s}" for t in ids for s in range(6)],
            "view_slot": np.tile(np.arange(6), N_TREES).astype("int8"),
            "azimuth_deg": np.tile(np.arange(6) * 60.0, N_TREES),
            "mask": True,
            **{f"cue_{c}": cues[:, :, j].ravel() for j, c in enumerate(cue_order)},
            **{f"q_{c}": rng.uniform(0.5, 1, N_TREES * 6) for c in cue_order},
            **prov,
        }
    )
    trees = pd.DataFrame(
        {
            "tree_id": ids,
            "lean_tx": rng.normal(0, 0.05, N_TREES),
            "lean_ty": rng.normal(0, 0.05, N_TREES),
            "lean_valid": True,
            "n_usable_views": 6,
            **prov,
        }
    )
    folds = make_repeated_grouped_folds(
        groups, labels, n_repeats=1, n_outer_folds=5, n_inner_folds=4, base_seed=seed
    )
    bundle = Bundle(
        root=Path("synthetic"),
        context=context,
        groups=groups,
        labels=labels,
        folds=folds,
        feature_views=views,
        feature_trees=trees,
        feature_manifest={
            "interfaces_version": F.INTERFACES_VERSION,
            "cue_set": F.DEFAULT_CUE_SET,
            "cue_order": list(cue_order),
            "data_provenance": "synthetic",
            "segmentation_backend": "none",
        },
    )
    errors = validate_bundle(bundle)
    if errors:
        raise ValueError("; ".join(errors))
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--signal", type=float, default=0.0, help="cue shift in SD (0 = null)")
    parser.add_argument("--datasets", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["B1cov", "M0", "M1", "M2", "M3", "M4"])
    parser.add_argument("--out", type=Path, default=None, help="optional JSON file")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    rows = []
    for seed in range(args.first_seed, args.first_seed + args.datasets):
        bundle = synthetic_bundle(seed, args.signal)
        for name in args.models:
            pred = run_cv(bundle, [getattr(models, name)], run_id="sanity")["predictions"]
            joined = pred.merge(bundle.labels[["tree_id", "decayed"]], on="tree_id")
            y, s = joined["decayed"].to_numpy(dtype=int), joined["score"].to_numpy(dtype=float)
            row = {"seed": seed, "signal": args.signal, "model": name}
            for metric in ("roc_auc", "pr_auc", "recall_at_budget"):
                row[metric] = float(compute_metric(metric, y, s, budget=0.30))
            rows.append(row)
            print(json.dumps(row), flush=True)
    table = pd.DataFrame(rows).groupby("model")[["roc_auc", "pr_auc", "recall_at_budget"]]
    print("SYNTHETIC DATA - NOT A SCIENTIFIC RESULT")
    print(table.agg(["mean", "std", "min", "max"]).round(3).to_string())
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
