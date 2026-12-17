"""Step 0.5: small deterministic FAKE files for every Step 0 format.

Everything here is invented: tree IDs (``FAKE001``…), sites, groups, covariates, labels,
cues, embeddings and masks. A weak signal is injected on purpose (decayed trees get larger
``cue_omega``, ``cue_a``, ``emb_000`` and DBH) so model code can be checked to learn
*something*. It says nothing about real trees.

Regenerate the committed copy with::

    python scripts/18_make_fake_files.py --out tests/fixtures/step0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from treescreen.interfaces import formats as F
from treescreen.interfaces.masks import auto_mask_relpath, manual_mask_relpath, write_mask

PROV = "synthetic"
N_TREES = 24
GENERA = (
    ("Picea", "conifer"),
    ("Fagus", "broadleaf"),
    ("Tilia", "broadleaf"),
    ("Quercus", "broadleaf"),
)
REPEATS = 2
OUTER_FOLDS = 4
INNER_FOLDS = 2
EMB_DIM = 8
MASK_SHAPE = (24, 16)  # (height, width) of the tiny fake mask PNGs

README = """# Step 0 fake files — SYNTHETIC, NOT REAL DATA

Made by `scripts/18_make_fake_files.py` (`treescreen.interfaces.fake`). Every value is
invented, tree IDs included. Formats: `docs/interfaces.md`. A weak signal is injected on
purpose so models can be smoke-tested; it says nothing about real trees.

24 trees (FAKE001–FAKE024), 2 sites, 8 groups of 3; FAKE024 is `uncertain` and therefore
not in `folds.csv`; FAKE007 has no DBH; FAKE005 has an invalid lean fit. Folds: 2 repeats ×
4 outer folds × 2 inner folds (the real plan uses 5 × 5 × 4).
"""


def _tree_ids() -> list[str]:
    return [f"FAKE{i:03d}" for i in range(1, N_TREES + 1)]


def make_tables(seed: int = 2026) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = _tree_ids()
    n = len(ids)
    site = ["site_a" if i < n // 2 else "site_b" for i in range(n)]
    group = [f"g{1 + i // 3:02d}" for i in range(n)]
    genus = [GENERA[i % len(GENERA)] for i in range(n)]
    latent = rng.normal(size=n)
    decayed = (latent > np.quantile(latent, 0.68)).astype(int)
    dbh = np.round(35 + 12 * latent + rng.normal(0, 6, n), 1).clip(12, None)
    height = np.round(rng.uniform(8, 28, n), 1)

    context = pd.DataFrame(
        {
            "tree_id": ids,
            "genus": [g for g, _ in genus],
            "leaf_type": [t for _, t in genus],
            "height_m": height,
            "dbh_cm": dbh.astype(object),
            "data_provenance": PROV,
        }
    )
    context.loc[context.tree_id == "FAKE007", "dbh_cm"] = None
    groups = pd.DataFrame(
        {"tree_id": ids, "group_id": group, "site_id": site, "data_provenance": PROV}
    )
    labels = pd.DataFrame(
        {
            "tree_id": ids,
            "label_status": "labelled",
            "decayed": decayed.astype(object),
            "threshold_pct": 30.0,
            "data_provenance": PROV,
        }
    )
    labels.loc[labels.tree_id == "FAKE024", ["label_status", "decayed"]] = ["uncertain", None]

    # folds: grouped, nested; fixture-only algorithm (Saee's S2 makes the real folds)
    lab = labels[labels.label_status == "labelled"].merge(groups, on="tree_id")
    uniq = sorted(lab.group_id.unique())
    fold_rows = []
    for r in range(REPEATS):
        rseed = 11 + r
        order = np.random.default_rng(rseed).permutation(uniq)
        outer_of = {g: i % OUTER_FOLDS for i, g in enumerate(order)}
        for k in range(OUTER_FOLDS):
            train_groups = [g for g in order if outer_of[g] != k]
            inner_of = {g: i % INNER_FOLDS for i, g in enumerate(train_groups)}
            for t in lab.itertuples(index=False):
                test = outer_of[t.group_id] == k
                fold_rows.append(
                    {
                        "repeat": r,
                        "outer_fold": k,
                        "tree_id": t.tree_id,
                        "split": "test" if test else "train",
                        "inner_fold": -1 if test else inner_of[t.group_id],
                        "group_id": t.group_id,
                        "seed": rseed,
                    }
                )
    folds = (
        pd.DataFrame(fold_rows)
        .sort_values(["repeat", "outer_fold", "tree_id"])
        .reset_index(drop=True)
    )

    cues = F.CUE_SETS[F.DEFAULT_CUE_SET]
    view_rows, tree_rows, emb_rows = [], [], []
    for i, t in enumerate(ids):
        tx, ty = rng.normal(0, 0.05, 2)
        lean_valid = t != "FAKE005"
        usable = 0
        for slot in range(F.V_MAX):
            vid = f"{t}_sess01_s{slot}"
            mask = not (rng.random() < 0.1 or (i % 5 == 0 and slot == 3))
            row = {
                "tree_id": t,
                "view_id": vid,
                "view_slot": slot,
                "azimuth_deg": 60.0 * slot,
                "mask": mask,
            }
            vals = {
                "a": rng.uniform(0, 0.15) + 0.10 * decayed[i],
                "beta": rng.uniform(0.05, 0.5),
                "lambda": float(
                    np.degrees(
                        np.arctan(
                            -tx * np.sin(np.radians(60 * slot)) + ty * np.cos(np.radians(60 * slot))
                        )
                    )
                ),
                "omega": rng.uniform(0, 0.12) + 0.08 * decayed[i],
            }
            for c in cues:
                ok = mask and not (c == "lambda" and not lean_valid)
                row[f"cue_{c}"] = round(vals[c], 6) if ok else np.nan
                row[f"q_{c}"] = round(rng.uniform(0.5, 1.0), 4) if ok else 0.0
            row["data_provenance"] = PROV
            view_rows.append(row)
            if mask:
                usable += 1
                e = rng.normal(0, 1, EMB_DIM)
                e[0] += 1.0 * decayed[i]
                emb_rows.append(
                    {
                        "tree_id": t,
                        "view_id": vid,
                        "view_slot": slot,
                        **{
                            c: float(v)
                            for c, v in zip(F.embedding_columns(EMB_DIM), e, strict=True)
                        },
                        "data_provenance": PROV,
                    }
                )
        tree_rows.append(
            {
                "tree_id": t,
                "lean_tx": float(tx) if lean_valid else np.nan,
                "lean_ty": float(ty) if lean_valid else np.nan,
                "lean_valid": lean_valid,
                "n_usable_views": usable,
                "data_provenance": PROV,
            }
        )
    feature_views = pd.DataFrame(view_rows)
    feature_views["view_slot"] = feature_views["view_slot"].astype("int8")
    emb = pd.DataFrame(emb_rows)
    emb[F.embedding_columns(EMB_DIM)] = emb[F.embedding_columns(EMB_DIM)].astype("float32")
    return {
        "context": context,
        "groups": groups,
        "labels": labels,
        "folds": folds,
        "feature_views": feature_views,
        "feature_trees": pd.DataFrame(tree_rows),
        "embeddings": emb,
    }


def _fake_trunk(rng: np.random.Generator, jitter: int) -> np.ndarray:
    h, w = MASK_SHAPE
    m = np.zeros((h, w), bool)
    left = 5 + rng.integers(-1, 2) + jitter
    m[2:, left : left + 6] = True
    m[h - 4 :, left - 1 : left + 7] = True  # basal flare
    return m


def write_fake_bundle(root: Path | str, seed: int = 2026) -> Path:
    """Write every Step 0 format into ``root`` (created if needed) and return it."""
    from treescreen.interfaces.model import RandomScoreModel, run_local_cv

    r = Path(root)
    r.mkdir(parents=True, exist_ok=True)
    t = make_tables(seed)
    for name in ("context", "groups", "labels", "folds"):
        F.write_csv(t[name], r / f"{name}.csv")
    (r / "features").mkdir(exist_ok=True)
    t["feature_views"].to_parquet(r / "features" / "features_views.parquet", index=False)
    t["feature_trees"].to_parquet(r / "features" / "features_trees.parquet", index=False)
    F.write_json(
        {
            "interfaces_version": F.INTERFACES_VERSION,
            "cue_set": F.DEFAULT_CUE_SET,
            "cue_order": list(F.CUE_SETS[F.DEFAULT_CUE_SET]),
            "data_provenance": PROV,
            "segmentation_backend": "fake",
            "notice": "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT",
        },
        r / "features" / "feature_manifest.json",
    )
    (r / "embeddings").mkdir(exist_ok=True)
    t["embeddings"].to_parquet(r / "embeddings" / "embeddings.parquet", index=False)
    F.write_json(
        {
            "interfaces_version": F.INTERFACES_VERSION,
            "model_name": "fake_random",
            "weights": "none",
            "dim": EMB_DIM,
            "crop_rule": "trunk mask bounding box, 10% margin (fake)",
            "data_provenance": PROV,
            "notice": "SYNTHETIC DATA — NOT A SCIENTIFIC RESULT",
        },
        r / "embeddings" / "embedding_manifest.json",
    )

    rng = np.random.default_rng(seed + 1)
    mask_rows = []
    for tid in _tree_ids()[:3]:
        for slot in (0, 2, 4):
            vid = f"{tid}_sess01_s{slot}"
            for source, rel, jitter in (
                ("manual:fake_annotator", manual_mask_relpath(tid, vid), 0),
                ("auto:fake_backend", auto_mask_relpath("fake_backend", tid, vid), 1),
            ):
                write_mask(r / rel, _fake_trunk(rng, jitter))
                mask_rows.append(
                    {
                        "tree_id": tid,
                        "view_id": vid,
                        "source": source,
                        "mask_path": rel,
                        "height": MASK_SHAPE[0],
                        "width": MASK_SHAPE[1],
                        "data_provenance": PROV,
                    }
                )
    F.write_csv(pd.DataFrame(mask_rows), r / "masks.csv")

    from treescreen.interfaces.bundle import load_bundle

    bundle = load_bundle(r)  # validates everything written so far
    F.write_csv(run_local_cv(RandomScoreModel, bundle, run_id="fake_run"), r / "predictions.csv")
    (r / "README.md").write_text(README, encoding="utf-8")
    load_bundle(r)
    return r
