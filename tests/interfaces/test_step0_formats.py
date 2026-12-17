"""Step 0 formats: validators accept the fake files and reject every rule violation."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from treescreen.interfaces import formats as F
from treescreen.interfaces.bundle import BundleError, load_bundle
from treescreen.interfaces.fake import make_tables, write_fake_bundle

pytestmark = pytest.mark.synthetic
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "step0"


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return make_tables()


def test_committed_fixture_is_valid_and_synthetic() -> None:
    b = load_bundle(FIXTURE)
    assert b.provenance == "synthetic"
    assert b.cue_order == ("a", "beta", "lambda", "omega")
    assert b.repeats == [0, 1] and b.outer_folds(0) == [0, 1, 2, 3]
    assert b.masks is not None and b.embeddings is not None and b.predictions is not None
    assert all(
        t.startswith("FAKE") for t in b.context["tree_id"]
    ), "fixtures must never hold real tree IDs"


def test_committed_fixture_matches_generator(tmp_path: Path) -> None:
    """The committed fake files are exactly what the generator writes (no hand edits)."""
    fresh = write_fake_bundle(tmp_path / "b")
    for name in (
        "context.csv",
        "groups.csv",
        "labels.csv",
        "folds.csv",
        "masks.csv",
        "predictions.csv",
    ):
        assert (fresh / name).read_bytes() == (FIXTURE / name).read_bytes(), name
    for rel in (
        "features/features_views.parquet",
        "features/features_trees.parquet",
        "embeddings/embeddings.parquet",
    ):
        pd.testing.assert_frame_equal(pd.read_parquet(fresh / rel), pd.read_parquet(FIXTURE / rel))


@pytest.mark.parametrize(
    "name,spec,validator",
    [
        ("context", F.CONTEXT, F.validate_context),
        ("groups", F.GROUPS, F.validate_groups),
        ("labels", F.LABELS, F.validate_labels),
    ],
)
def test_simple_tables_valid(tables, name, spec, validator) -> None:
    assert validator(tables[name]) == []
    assert list(tables[name].columns) == spec.column_names()


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda d: d.assign(leaf_type=["palm"] + d.leaf_type.tolist()[1:]), "not in"),
        (lambda d: d.assign(height_m=[-1.0] + d.height_m.tolist()[1:]), "below"),
        (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate key"),
        (lambda d: d.assign(severity=1), "banned"),
        (lambda d: d.assign(site_id="x"), "banned"),
        (lambda d: d.drop(columns=["genus"]), "missing column"),
        (lambda d: d.assign(tree_id=["bad id"] + d.tree_id.tolist()[1:]), "invalid id"),
        (
            lambda d: d.assign(data_provenance=["real"] + d.data_provenance.tolist()[1:]),
            "mixed data_provenance",
        ),
    ],
)
def test_context_rejections(tables, mutate, expected) -> None:
    errs = F.validate_context(mutate(tables["context"].copy()))
    assert any(expected in e for e in errs), errs


def test_labels_and_groups_rules(tables) -> None:
    lab = tables["labels"].copy()
    lab.loc[lab.tree_id == "FAKE024", "decayed"] = 1
    assert any("null where label_status" in e for e in F.validate_labels(lab))
    lab = tables["labels"].copy()
    lab.loc[0, "decayed"] = None
    assert any("must be 0/1" in e for e in F.validate_labels(lab))
    grp = tables["groups"].copy()
    grp.loc[0, "site_id"] = "site_b"
    assert any("spanning several sites" in e for e in F.validate_groups(grp))


def test_folds_valid_and_both_classes_in_every_training_fold(tables) -> None:
    folds = tables["folds"]
    assert F.validate_folds(folds, groups=tables["groups"], labels=tables["labels"]) == []
    y = tables["labels"].set_index("tree_id")["decayed"]
    for _, f in folds[folds.split == "train"].groupby(["repeat", "outer_fold"]):
        assert set(y.loc[f.tree_id].astype(int)) == {0, 1}


@pytest.mark.parametrize(
    "case",
    [
        "group_split",
        "test_inner",
        "missing_tree",
        "uncertain_in_folds",
        "group_mismatch",
        "two_tests",
        "inner_group_split",
    ],
)
def test_fold_rejections(tables, case) -> None:
    f = tables["folds"].copy()
    kw = {"groups": tables["groups"], "labels": tables["labels"]}
    sel = (f.repeat == 0) & (f.outer_fold == 0)
    if case == "group_split":  # one tree of a test group moved to train
        i = f.index[sel & (f.split == "test")][0]
        f.loc[i, ["split", "inner_fold"]] = ["train", 0]
        expected = "test tree in exactly one"
    elif case == "test_inner":
        f.loc[f.index[sel & (f.split == "test")][0], "inner_fold"] = 0
        expected = "inner_fold = -1"
    elif case == "missing_tree":
        f = f.drop(index=f.index[sel][0])
        expected = "must list every tree"
    elif case == "uncertain_in_folds":
        extra = f[sel].iloc[:1].assign(tree_id="FAKE024", group_id="g08")
        f = pd.concat([f, extra], ignore_index=True)
        expected = "without a 'labelled' label"
    elif case == "group_mismatch":
        f.loc[f.tree_id == "FAKE001", "group_id"] = "g02"
        expected = "differs from groups.csv"
    elif case == "two_tests":
        i = f.index[
            (f.repeat == 0)
            & (f.outer_fold == 1)
            & (f.tree_id == f.loc[f.index[sel & (f.split == "test")][0], "tree_id"])
        ][0]
        f.loc[i, ["split", "inner_fold"]] = ["test", -1]
        expected = "exactly one outer fold"
    else:  # one tree of a training group moved to another inner fold
        i = f.index[sel & (f.split == "train")][0]
        f.loc[i, "inner_fold"] = 1 - f.loc[i, "inner_fold"]
        expected = "split across inner folds"
    errs = F.validate_folds(f, **kw)
    assert any(expected in e for e in errs), errs


def test_feature_views_rules(tables) -> None:
    man = {
        "interfaces_version": "1.0.0",
        "cue_set": "park_rgb_v1",
        "cue_order": ["a", "beta", "lambda", "omega"],
        "data_provenance": "synthetic",
        "segmentation_backend": "fake",
    }
    fv = tables["feature_views"]
    assert F.validate_feature_views(fv, man) == []
    bad = fv.copy()
    bad.loc[bad.index[~bad["mask"]][0], "cue_omega"] = 0.1
    assert any("mask False requires" in e for e in F.validate_feature_views(bad, man))
    assert any(
        "cue_order" in e
        for e in F.validate_feature_views(fv, {**man, "cue_order": ["a", "s", "lambda", "tau"]})
    )
    assert any(
        "missing column" in e
        for e in F.validate_feature_views(
            fv, {**man, "cue_set": "mumbai_v1", "cue_order": ["a", "s", "lambda", "tau"]}
        )
    )
    assert any("missing key" in e for e in F.validate_feature_views(fv, {"cue_set": "park_rgb_v1"}))
    assert any("slots" in e for e in F.validate_feature_views(fv.iloc[1:], man))


def test_embeddings_and_feature_trees_rules(tables) -> None:
    man = {
        "interfaces_version": "1.0.0",
        "model_name": "x",
        "weights": "none",
        "dim": 8,
        "crop_rule": "bbox",
        "data_provenance": "synthetic",
    }
    emb = tables["embeddings"]
    assert F.validate_embeddings(emb, man) == []
    assert any("manifest dim" in e for e in F.validate_embeddings(emb, {**man, "dim": 16}))
    nan = emb.copy()
    nan.loc[0, "emb_003"] = np.nan
    assert any("null" in e for e in F.validate_embeddings(nan, man))
    ft = tables["feature_trees"].copy()
    assert F.validate_feature_trees(ft) == []
    ft.loc[ft.tree_id == "FAKE005", "lean_tx"] = 0.1
    assert any("lean_valid is False" in e for e in F.validate_feature_trees(ft))


def test_banned_inputs_fail_closed() -> None:
    df = pd.DataFrame({"tree_id": ["a"], "Group_ID": ["g"], "dbh_cm": [30.0]})
    assert F.banned_columns(df.columns) == ["Group_ID"]
    with pytest.raises(ValueError, match="banned"):
        F.check_no_banned_inputs(df)
    for name in (
        "severity",
        "felled",
        "label_source",
        "compromised_pct",
        "stem_shape",
        "survey_date",
    ):
        assert name in F.BANNED_INPUT_COLUMNS


def test_masks_index_checks_files(tmp_path: Path) -> None:
    root = Path(shutil.copytree(FIXTURE, tmp_path / "b"))
    idx = F.read_csv(root / "masks.csv", F.MASKS)
    assert F.validate_masks_index(idx, root=root) == []
    bad = idx.copy()
    bad.loc[0, "source"] = "human"
    assert any("auto:<name>" in e for e in F.validate_masks_index(bad, root=root))
    assert any(
        "relative POSIX" in e
        for e in F.validate_masks_index(idx.assign(mask_path="../x.png"), root=root)
    )
    (root / idx.mask_path.iloc[0]).unlink()
    assert any("file missing" in e for e in F.validate_masks_index(idx, root=root))


def test_bundle_cross_file_checks(tmp_path: Path) -> None:
    root = Path(shutil.copytree(FIXTURE, tmp_path / "b"))
    ctx = F.read_csv(root / "context.csv", F.CONTEXT)
    F.write_csv(ctx.iloc[1:], root / "context.csv")
    with pytest.raises(BundleError, match="different trees"):
        load_bundle(root)
    (root / "groups.csv").unlink()
    with pytest.raises(BundleError, match="missing required"):
        load_bundle(root)


def test_csv_round_trip_keeps_types(tmp_path: Path, tables) -> None:
    F.write_csv(tables["labels"], tmp_path / "labels.csv")
    back = F.read_csv(tmp_path / "labels.csv", F.LABELS)
    assert F.validate_labels(back) == []
    assert back.loc[back.tree_id == "FAKE024", "decayed"].isna().all()
    assert (tmp_path / "labels.csv").read_bytes().count(b"\r\n") == 0
