"""S5 leakage invariants, sound-only detector isolation, label shuffle harness, and E2E."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.anomaly.classical import MahalanobisDetector, PercentileScorer
from treescreen.anomaly.sound import SoundViewSet
from treescreen.data.splits import make_repeated_grouped_folds
from treescreen.evaluation import evaluate_bundle_predictions, roc_auc
from treescreen.interfaces import Bundle, TestData, TrainData, load_bundle
from treescreen.interfaces import formats as F
from treescreen.pipeline import DummyCovariateModel, ModelSpec, run_cv, shuffle_labels

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


def _make_synthetic_study_bundle(
    root: Path,
    *,
    n_groups: int = 25,
    trees_per_group: int = 6,
    site_shortcut: bool = False,
    seed: int = 2026,
) -> tuple[Bundle, pd.DataFrame]:
    """Generate a synthetic Step 0 bundle on disk with configurable signal/shortcut."""
    rng = np.random.default_rng(seed)
    ctx_rows, grp_rows, lab_rows, fv_rows, ft_rows = [], [], [], [], []
    group_meta_rows = []
    cues = F.CUE_SETS[F.DEFAULT_CUE_SET]

    for g in range(n_groups):
        gid = f"grp_{g:02d}"
        sid = (
            "site_high"
            if (site_shortcut and g % 2 == 1)
            else ("site_low" if site_shortcut else f"site_{g % 3}")
        )
        period = "2022-09" if g % 2 == 1 else "2022-05"
        p_decay = 0.72 if (site_shortcut and g % 2 == 1) else (0.12 if site_shortcut else 0.32)

        for j in range(trees_per_group):
            tid = f"SYN{g:02d}{j:02d}"
            if site_shortcut:
                y = int(rng.random() < p_decay)
                # Cue encodes site/season strongly even without decay signal
                site_bias = 2.0 if sid == "site_high" else -2.0
                dbh = float(35.0 + rng.normal(0, 5.0))
                cue_a = float(np.clip(0.15 + 0.08 * site_bias + rng.normal(0, 0.03), 0.0, 1.0))
                cue_omega = float(np.clip(0.20 + 0.10 * site_bias + rng.normal(0, 0.03), 0.0, 1.0))
            else:
                signal = rng.normal()
                y = int(signal > 0.45)
                dbh = float(np.clip(38.0 + 10.0 * signal + rng.normal(0, 4.0), 12.0, 120.0))
                cue_a = float(np.clip(0.12 + 0.14 * y + rng.normal(0, 0.04), 0.0, 1.0))
                cue_omega = float(np.clip(0.10 + 0.12 * y + rng.normal(0, 0.04), 0.0, 1.0))

            ctx_rows.append(
                {
                    "tree_id": tid,
                    "genus": "Picea" if j % 2 == 0 else "Quercus",
                    "leaf_type": "conifer" if j % 2 == 0 else "broadleaf",
                    "height_m": float(np.round(rng.uniform(10.0, 25.0), 1)),
                    "dbh_cm": float(np.round(dbh, 1)),
                    "data_provenance": "synthetic",
                }
            )
            grp_rows.append(
                {
                    "tree_id": tid,
                    "group_id": gid,
                    "site_id": sid,
                    "data_provenance": "synthetic",
                }
            )
            group_meta_rows.append({"tree_id": tid, "survey_period": period})
            lab_rows.append(
                {
                    "tree_id": tid,
                    "label_status": "labelled",
                    "decayed": y,
                    "threshold_pct": 30.0,
                    "data_provenance": "synthetic",
                }
            )
            for slot in range(F.V_MAX):
                vid = f"{tid}_sess01_s{slot}"
                vals = {
                    "a": cue_a + rng.normal(0, 0.01),
                    "beta": rng.uniform(0.05, 0.35),
                    "lambda": rng.normal(0, 1.5),
                    "omega": cue_omega + rng.normal(0, 0.01),
                }
                row = {
                    "tree_id": tid,
                    "view_id": vid,
                    "view_slot": slot,
                    "azimuth_deg": 60.0 * slot,
                    "mask": True,
                    **{f"cue_{c}": float(vals[c]) for c in cues},
                    **{f"q_{c}": 0.9 for c in cues},
                    "data_provenance": "synthetic",
                }
                fv_rows.append(row)
            ft_rows.append(
                {
                    "tree_id": tid,
                    "lean_tx": 0.01,
                    "lean_ty": -0.01,
                    "lean_valid": True,
                    "n_usable_views": F.V_MAX,
                    "data_provenance": "synthetic",
                }
            )

    context = pd.DataFrame(ctx_rows)
    groups = pd.DataFrame(grp_rows)
    labels = pd.DataFrame(lab_rows)
    folds = make_repeated_grouped_folds(groups, labels=labels, base_seed=seed)

    root.mkdir(parents=True, exist_ok=True)
    F.write_csv(context, root / F.CONTEXT.file)
    F.write_csv(groups, root / F.GROUPS.file)
    F.write_csv(labels, root / F.LABELS.file)
    F.write_csv(folds, root / F.FOLDS.file)
    (root / "features").mkdir(exist_ok=True)
    pd.DataFrame(fv_rows).to_parquet(root / "features" / "features_views.parquet", index=False)
    pd.DataFrame(ft_rows).to_parquet(root / "features" / "features_trees.parquet", index=False)
    F.write_json(
        {
            "interfaces_version": F.INTERFACES_VERSION,
            "cue_set": F.DEFAULT_CUE_SET,
            "cue_order": list(cues),
            "data_provenance": "synthetic",
            "segmentation_backend": "synthetic",
        },
        root / "features" / "feature_manifest.json",
    )
    return load_bundle(root, validate=True), pd.DataFrame(group_meta_rows)


def test_spy_model_confirms_outer_and_inner_isolation() -> None:
    bundle = load_bundle(FIXTURE)
    recorded_calls: list[dict] = []

    class SpyModel(DummyCovariateModel):
        model_id = "spy"

        def __init__(self, c_reg: float = 1.0) -> None:
            super().__init__(model_id="spy", c_reg=c_reg)

        def fit(self, train: TrainData) -> SpyModel:
            # Determine outer test fold from bundle.folds for verification inside the test spy.
            f_rk = bundle.folds[
                (bundle.folds["repeat"] == train.repeat)
                & (bundle.folds["outer_fold"] == train.outer_fold)
            ]
            outer_test_trees = set(f_rk.loc[f_rk["split"] == "test", "tree_id"])
            outer_test_groups = set(f_rk.loc[f_rk["split"] == "test", "group_id"])

            tr_set = set(train.tree_ids)
            assert tr_set.isdisjoint(outer_test_trees), "outer test tree leaked into fit()"
            assert set(train.groups).isdisjoint(
                outer_test_groups
            ), "outer test group leaked into fit()"
            assert set(train.y.index) == tr_set
            assert set(train.context.index) == tr_set
            assert set(train.feature_views["tree_id"]) == tr_set
            assert set(train.feature_trees.index) == tr_set
            assert set(train.embeddings["tree_id"]) <= tr_set
            assert F.banned_columns(train.context.columns) == []
            assert F.banned_columns(train.feature_views.columns) == []

            recorded_calls.append(
                {
                    "repeat": train.repeat,
                    "outer_fold": train.outer_fold,
                    "n_train": len(tr_set),
                    "n_inner": train.inner_folds.nunique(),
                    "train_ids": tr_set,
                }
            )
            return super().fit(train)

        def score(self, test: TestData) -> pd.Series:
            assert not hasattr(test, "y") and not hasattr(test, "groups")
            assert not hasattr(test, "inner_folds")
            te_set = set(test.tree_ids)
            assert set(test.context.index) == te_set
            assert set(test.feature_views["tree_id"]) == te_set
            assert F.banned_columns(test.context.columns) == []
            return super().score(test)

    spec = ModelSpec(
        model_id="spy",
        candidates=(lambda: SpyModel(c_reg=0.5), lambda: SpyModel(c_reg=2.0)),
        candidate_configs=({"C": 0.5}, {"C": 2.0}),
    )
    res = run_cv(bundle, [spec], repeats=[0])
    # 4 outer folds * (2 candidates * 2 inner folds + 1 refit on outer_train) = 20 fit calls
    assert len(recorded_calls) == 20

    # Inner-fold calls must see strictly fewer trees than outer-fold refits, and never overlap
    inner_sizes = [c["n_train"] for c in recorded_calls if c["n_inner"] == 1]
    outer_sizes = [c["n_train"] for c in recorded_calls if c["n_inner"] == 2]
    assert len(inner_sizes) == 16 and len(outer_sizes) == 4
    assert max(inner_sizes) < min(outer_sizes)

    # Flipping outer test labels in one fold must not alter that fold's predictions
    bundle_flipped = load_bundle(FIXTURE)
    fold0_test = set(
        bundle.folds[
            (bundle.folds["repeat"] == 0)
            & (bundle.folds["outer_fold"] == 0)
            & (bundle.folds["split"] == "test")
        ]["tree_id"]
    )
    mask_flip = bundle_flipped.labels["tree_id"].isin(fold0_test)
    bundle_flipped.labels.loc[mask_flip, "decayed"] = 1 - bundle_flipped.labels.loc[
        mask_flip, "decayed"
    ].astype(int)
    res_flipped = run_cv(bundle_flipped, [spec], repeats=[0])
    p0 = res["predictions"][res["predictions"]["outer_fold"] == 0].reset_index(drop=True)
    p0_f = res_flipped["predictions"][res_flipped["predictions"]["outer_fold"] == 0].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(p0, p0_f)


def test_sound_tree_only_detector_isolation() -> None:
    bundle = load_bundle(FIXTURE)
    seen_detector_labels: list[set[int]] = []
    seen_detector_trees: list[set[str]] = []

    class SoundDetectorSpyModel:
        model_id = "sound_detector_spy"

        def fit(self, train: TrainData) -> SoundDetectorSpyModel:
            sound_ids = [t for t in train.tree_ids if int(train.y.loc[t]) == 0]
            decayed_ids = {t for t in train.tree_ids if int(train.y.loc[t]) == 1}
            assert not set(sound_ids) & decayed_ids
            seen_detector_labels.append(set(int(train.y.loc[t]) for t in sound_ids))
            seen_detector_trees.append(set(sound_ids))

            # Build SoundViewSet-compatible input using park_rgb_v1 cues on sound training trees
            cue_cols = [f"cue_{c}" for c in train.cue_order]
            fv = train.feature_views
            valid_fv = fv[fv["tree_id"].isin(sound_ids) & fv["mask"].astype(bool)].dropna(
                subset=cue_cols
            )
            x_sound = valid_fv[cue_cols].to_numpy(dtype=float)
            self.mean_ = x_sound.mean(axis=0)
            self.sd_ = np.maximum(x_sound.std(axis=0), 1e-6)
            return self

        def score(self, test: TestData) -> pd.Series:
            cue_cols = [f"cue_{c}" for c in test.cue_order]
            fv = test.feature_views
            out = {}
            for tid in test.tree_ids:
                sub = fv[(fv["tree_id"] == tid) & fv["mask"].astype(bool)].dropna(subset=cue_cols)
                if sub.empty:
                    out[tid] = 0.5
                else:
                    z = np.abs((sub[cue_cols].to_numpy(dtype=float) - self.mean_) / self.sd_)
                    out[tid] = float(z.mean())
            return pd.Series(out, index=list(test.tree_ids))

    res = run_cv(bundle, [SoundDetectorSpyModel], repeats=[0])
    assert len(seen_detector_labels) == 4
    assert all(lbls == {0} for lbls in seen_detector_labels)

    # Also verify Phase 3 SoundViewSet rejects test/decayed/ambiguous trees
    fv_legacy = bundle.feature_views.rename(columns={"cue_beta": "cue_s", "cue_omega": "cue_tau"})
    lab_legacy = pd.DataFrame(
        {
            "tree_id": bundle.labels["tree_id"],
            "compromised_fraction": bundle.labels["decayed"].map(
                lambda v: np.nan if pd.isna(v) else (0.5 if int(v) == 1 else 0.1)
            ),
            "quality_ok": bundle.labels["label_status"].eq("labelled"),
        }
    )
    tr_ids = bundle.folds[
        (bundle.folds["repeat"] == 0)
        & (bundle.folds["outer_fold"] == 0)
        & (bundle.folds["split"] == "train")
    ]["tree_id"].tolist()
    te_ids = set(
        bundle.folds[
            (bundle.folds["repeat"] == 0)
            & (bundle.folds["outer_fold"] == 0)
            & (bundle.folds["split"] == "test")
        ]["tree_id"]
    )
    svs = SoundViewSet.from_tables(fv_legacy, lab_legacy, tr_ids, threshold=0.30, seed=12345)
    used_trees = set(svs.fit_tree_ids) | set(svs.heldback_tree_ids)
    assert used_trees.isdisjoint(te_ids)
    decayed_all = set(lab_legacy.loc[lab_legacy["compromised_fraction"] >= 0.30, "tree_id"])
    assert used_trees.isdisjoint(decayed_all)
    assert "FAKE024" not in used_trees  # uncertain excluded
    det = MahalanobisDetector().fit(svs, seed=12345)
    scorer = PercentileScorer().fit(det.distance(svs.heldback_views))
    assert scorer.transform(det.distance(svs.heldback_views)).shape[0] == len(svs.heldback_views)
    assert len(res["predictions"]) > 0


def test_global_shuffle_collapses_auc_near_half(tmp_path: Path) -> None:
    bundle, _ = _make_synthetic_study_bundle(
        tmp_path / "b_global", n_groups=25, trees_per_group=6, site_shortcut=False, seed=101
    )
    # Unshuffled learns strong signal
    real_run = run_cv(
        bundle,
        [lambda: DummyCovariateModel(model_id="M0", use_cues=True)],
        repeats=[0, 1],
        shuffle_mode="none",
        base_seed=101,
    )
    y_map = bundle.labels.set_index("tree_id")["decayed"].astype(int)
    p0 = real_run["predictions"][real_run["predictions"]["repeat"] == 0]
    auc_unshuffled = roc_auc(y_map.loc[p0["tree_id"]].to_numpy(), p0["score"].to_numpy())
    assert auc_unshuffled > 0.75

    # Global shuffle permutes once before training & collapses AUC near 0.5
    shuf_run = run_cv(
        bundle,
        [lambda: DummyCovariateModel(model_id="M0", use_cues=True)],
        repeats=[0, 1],
        shuffle_mode="global",
        shuffle_seed=202,
        base_seed=101,
    )
    # Shuffled once per run: effective_labels identical across repeats; predictions deterministic
    assert (
        shuf_run["metadata"]["checksums"]["effective_labels_sha256"]
        != shuf_run["metadata"]["checksums"]["labels_sha256"]
    )
    y_shuf = shuf_run["effective_labels"].set_index("tree_id")["decayed"].astype(int)
    ps0 = shuf_run["predictions"][shuf_run["predictions"]["repeat"] == 0]
    ps1 = shuf_run["predictions"][shuf_run["predictions"]["repeat"] == 1]
    auc_shuf = 0.5 * (
        roc_auc(y_shuf.loc[ps0["tree_id"]].to_numpy(), ps0["score"].to_numpy())
        + roc_auc(y_shuf.loc[ps1["tree_id"]].to_numpy(), ps1["score"].to_numpy())
    )
    assert 0.35 <= auc_shuf <= 0.65


def test_within_group_shuffle_preserves_group_rates_and_diagnostic_shortcut(tmp_path: Path) -> None:
    bundle, _ = _make_synthetic_study_bundle(
        tmp_path / "b_wg", n_groups=20, trees_per_group=8, site_shortcut=True, seed=303
    )
    shuffled = shuffle_labels(bundle.labels, bundle.groups, mode="within_group", seed=404)
    # Verify exact decay rate preserved in every group
    orig_rates = (
        bundle.labels.merge(bundle.groups, on="tree_id").groupby("group_id")["decayed"].sum()
    )
    shuf_rates = shuffled.merge(bundle.groups, on="tree_id").groupby("group_id")["decayed"].sum()
    pd.testing.assert_series_equal(orig_rates, shuf_rates)

    # Diagnostic: cue correlates with site decay rate, so within-group shuffle stays > 0.5
    wg_run = run_cv(
        bundle,
        [lambda: DummyCovariateModel(model_id="M0", use_cues=True)],
        repeats=[0, 1],
        shuffle_mode="within_group",
        shuffle_seed=404,
        base_seed=303,
    )
    y_wg = wg_run["effective_labels"].set_index("tree_id")["decayed"].astype(int)
    aucs = [
        roc_auc(y_wg.loc[df_r["tree_id"]].to_numpy(), df_r["score"].to_numpy())
        for _, df_r in wg_run["predictions"].groupby("repeat")
    ]
    assert np.mean(aucs) > 0.60


def test_end_to_end_groups_to_folds_to_runner_to_evaluation(tmp_path: Path) -> None:
    bundle, group_meta = _make_synthetic_study_bundle(
        tmp_path / "b_e2e", n_groups=15, trees_per_group=4, site_shortcut=False, seed=505
    )
    models = [
        ModelSpec(
            model_id="B1cov",
            candidates=(
                lambda: DummyCovariateModel(model_id="B1cov", c_reg=0.5, use_cues=False),
                lambda: DummyCovariateModel(model_id="B1cov", c_reg=2.0, use_cues=False),
            ),
            is_probability=True,
        ),
        ModelSpec(
            model_id="M0",
            candidates=(
                lambda: DummyCovariateModel(model_id="M0", c_reg=0.5, use_cues=True),
                lambda: DummyCovariateModel(model_id="M0", c_reg=2.0, use_cues=True),
            ),
            is_probability=True,
        ),
        ModelSpec(
            model_id="M2",
            candidates=(lambda: DummyCovariateModel(model_id="M2", c_reg=1.0, use_cues=True),),
            is_probability=True,
        ),
        ModelSpec(
            model_id="M4",
            candidates=(lambda: DummyCovariateModel(model_id="M4", c_reg=1.0, use_cues=True),),
            is_probability=True,
        ),
    ]
    out_dir = tmp_path / "e2e_out"
    run_res = run_cv(
        bundle,
        models,
        run_id="e2e_syn",
        tuning_budget=2,
        out_dir=out_dir,
    )
    eval_res = evaluate_bundle_predictions(
        run_res["predictions"],
        run_res["effective_labels"],
        bundle.groups,
        n_boot=100,
        seed=505,
        probability_models={"B1cov", "M0", "M2", "M4"},
        group_metadata=group_meta,
    )
    summary = eval_res["models_summary"].set_index("model_id")
    assert set(summary.index) == {"B1cov", "M0", "M2", "M4"}
    assert summary.loc["M0", "roc_auc"] > 0.70
    assert summary.loc["M0", "recall_at_budget"] > 0.45
    assert set(eval_res["paired_comparisons"]["metric"]) == {
        "recall_at_budget",
        "pr_auc",
        "roc_auc",
    }
    assert eval_res["non_inferiority"] is not None
    assert eval_res["non_inferiority"]["non_inferior"] is True
    assert set(eval_res["subgroups"]["subgroup_col"]) == {"site_id", "survey_period"}
