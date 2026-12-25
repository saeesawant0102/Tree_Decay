"""Unit tests for Step 0 / S2 repeated nested grouped folds (folds.csv)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from treescreen.data.splits import make_repeated_grouped_folds
from treescreen.interfaces import formats as F

pytestmark = pytest.mark.synthetic
REPO = Path(__file__).resolve().parents[2]


def _make_groups(
    n_groups: int = 33,
    sizes: list[int] | None = None,
    n_sites: int = 4,
) -> pd.DataFrame:
    rows = []
    idx = 1
    for g_idx in range(n_groups):
        size = sizes[g_idx] if sizes is not None else (3 + (g_idx % 4))
        gid = f"grp_{g_idx:02d}"
        sid = f"site_{g_idx % n_sites}"
        for _ in range(size):
            rows.append(
                {
                    "tree_id": f"SYN{idx:04d}",
                    "group_id": gid,
                    "site_id": sid,
                    "data_provenance": "synthetic",
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def _make_labels(groups: pd.DataFrame, *, uncertain_ids: set[str] | None = None) -> pd.DataFrame:
    uncertain_ids = uncertain_ids or set()
    rows = []
    for i, tid in enumerate(groups["tree_id"]):
        unc = tid in uncertain_ids
        rows.append(
            {
                "tree_id": tid,
                "label_status": "uncertain" if unc else "labelled",
                "decayed": None if unc else int(i % 3 == 0),
                "threshold_pct": 30.0,
                "data_provenance": "synthetic",
            }
        )
    return pd.DataFrame(rows)


def test_5x5_folds_generation_and_group_isolation() -> None:
    groups = _make_groups(n_groups=33)
    labels = _make_labels(groups, uncertain_ids={"SYN0005"})
    folds = make_repeated_grouped_folds(groups, labels=labels, base_seed=12345)

    assert F.validate_folds(folds, groups=groups, labels=labels) == []
    assert sorted(folds["repeat"].unique()) == [0, 1, 2, 3, 4]
    assert sorted(folds["outer_fold"].unique()) == [0, 1, 2, 3, 4]
    assert "SYN0005" not in set(folds["tree_id"])
    assert folds["tree_id"].nunique() == len(groups) - 1

    for (_r, _k), df_rk in folds.groupby(["repeat", "outer_fold"]):
        tr = df_rk[df_rk["split"] == "train"]
        te = df_rk[df_rk["split"] == "test"]
        assert not set(tr["group_id"]) & set(te["group_id"])
        assert sorted(tr["inner_fold"].unique()) == [0, 1, 2, 3]
        assert set(te["inner_fold"]) == {-1}
        assert tr.groupby("group_id")["inner_fold"].nunique().eq(1).all()


def test_folds_deterministic_and_row_order_independent() -> None:
    groups = _make_groups(n_groups=17)
    labels = _make_labels(groups)

    f1 = make_repeated_grouped_folds(groups, labels=labels, base_seed=777)
    f2 = make_repeated_grouped_folds(groups, labels=labels, base_seed=777)
    pd.testing.assert_frame_equal(f1, f2)

    shuffled_groups = groups.sample(frac=1.0, random_state=99).reset_index(drop=True)
    shuffled_labels = labels.sample(frac=1.0, random_state=42).reset_index(drop=True)
    f3 = make_repeated_grouped_folds(shuffled_groups, labels=shuffled_labels, base_seed=777)
    pd.testing.assert_frame_equal(f1, f3)

    f_diff_seed = make_repeated_grouped_folds(groups, labels=labels, base_seed=778)
    assert not f1["split"].equals(f_diff_seed["split"])
    assert not f1["seed"].equals(f_diff_seed["seed"])


def test_splits_ignore_label_values() -> None:
    groups = _make_groups(n_groups=12)
    labels_a = _make_labels(groups)
    labels_b = labels_a.copy()
    labels_b["decayed"] = 1 - labels_b["decayed"].astype(int)

    fa = make_repeated_grouped_folds(groups, labels=labels_a, base_seed=2026)
    fb = make_repeated_grouped_folds(groups, labels=labels_b, base_seed=2026)
    fc = make_repeated_grouped_folds(groups, labels=None, base_seed=2026)
    pd.testing.assert_frame_equal(fa, fb)
    pd.testing.assert_frame_equal(fa, fc)


def test_handles_arbitrary_group_names_and_varying_sizes() -> None:
    groups = _make_groups(n_groups=7, sizes=[1, 2, 10, 3, 1, 8, 4], n_sites=2)
    groups["group_id"] = "custom_" + groups["group_id"]
    folds = make_repeated_grouped_folds(groups, n_repeats=3, n_outer_folds=5, n_inner_folds=4)
    assert F.validate_folds(folds, groups=groups) == []


def test_invalid_inputs_raise_clear_errors() -> None:
    groups = _make_groups(n_groups=6)
    labels = _make_labels(groups)

    # Duplicate tree_id
    dup = pd.concat([groups, groups.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate key"):
        make_repeated_grouped_folds(dup)

    # Missing group_id
    miss_grp = groups.copy()
    miss_grp.loc[0, "group_id"] = None
    with pytest.raises(ValueError, match="null value"):
        make_repeated_grouped_folds(miss_grp)

    # Missing tree between groups and labels
    miss_lab = labels.iloc[1:].copy()
    with pytest.raises(ValueError, match="different trees"):
        make_repeated_grouped_folds(groups, labels=miss_lab)

    # Too few groups for outer folds
    too_few = _make_groups(n_groups=4)
    with pytest.raises(ValueError, match="Too few groups"):
        make_repeated_grouped_folds(too_few, n_outer_folds=5, n_inner_folds=4)

    # Too few training groups for inner folds
    five_groups = _make_groups(n_groups=5)
    with pytest.raises(ValueError, match="Too few training groups"):
        make_repeated_grouped_folds(five_groups, n_outer_folds=3, n_inner_folds=4)


def test_cli_make_folds_writes_valid_csv(tmp_path: Path) -> None:
    groups = _make_groups(n_groups=10)
    labels = _make_labels(groups, uncertain_ids={"SYN0001"})
    g_path = tmp_path / "groups.csv"
    l_path = tmp_path / "labels.csv"
    out_path = tmp_path / "folds.csv"
    F.write_csv(groups, g_path)
    F.write_csv(labels, l_path)

    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    res = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "19_make_folds.py"),
            "--groups",
            str(g_path),
            "--labels",
            str(l_path),
            "--out",
            str(out_path),
            "--seed",
            "12345",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    loaded = F.read_csv(out_path, F.FOLDS)
    assert F.validate_folds(loaded, groups=groups, labels=labels) == []
