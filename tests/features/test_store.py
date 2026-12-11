"""Contract C2 store: writer, loader, validators and dense view arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from treescreen.common.constants import V_MAX
from treescreen.features.store import (
    CUE_COLUMNS,
    FEATURE_MANIFEST_FILE,
    FEATURES_TREES_FILE,
    FEATURES_VIEWS_FILE,
    Q_COLUMNS,
    FeatureTables,
    coerce_tree_table,
    coerce_view_table,
    load_feature_tables,
    validate_feature_tables,
    write_feature_tables,
)

pytestmark = pytest.mark.synthetic


@pytest.fixture()
def tables(scene_extraction) -> FeatureTables:
    r = scene_extraction
    return FeatureTables(
        coerce_view_table(r.views.copy()), coerce_tree_table(r.trees.copy()), dict(r.manifest)
    )


def test_extracted_tables_are_valid_and_complete(tables: FeatureTables) -> None:
    assert validate_feature_tables(tables) == []
    assert len(tables.views) == len(tables.trees) * V_MAX
    assert tables.views["view_slot"].dtype == np.int8
    assert tables.views["cue_a"].dtype == np.float32


def test_round_trip_write_and_load(tmp_path: Path, scene_extraction) -> None:
    r = scene_extraction
    paths = write_feature_tables(tmp_path, r.views, r.trees, r.manifest)
    assert {p.name for p in paths.values()} == {
        FEATURES_VIEWS_FILE,
        FEATURES_TREES_FILE,
        FEATURE_MANIFEST_FILE,
    }
    ft = load_feature_tables(tmp_path)
    assert validate_feature_tables(ft) == []
    assert ft.manifest["cue_order"] == ["a", "s", "lambda", "tau"]
    assert list(ft.views["view_slot"].iloc[:V_MAX]) == list(range(V_MAX))


def test_view_matrix_shapes_order_and_masking(tables: FeatureTables) -> None:
    ids = ["SCN_0003", "SCN_0001"]
    va = tables.view_matrix(ids)
    assert va.tree_ids == ids
    assert va.X.shape == (2, V_MAX, 4) and va.X.dtype == np.float32
    assert va.Q.shape == (2, V_MAX, 4) and va.mask.shape == (2, V_MAX) and va.t.shape == (2, 2)
    assert np.isnan(va.X[~va.mask]).all() and (va.Q[~va.mask] == 0).all()
    row = tables.views[(tables.views.tree_id == "SCN_0001") & (tables.views.view_slot == 2)].iloc[0]
    assert va.X[1, 2, 0] == pytest.approx(row["cue_a"]) and va.azimuth[1, 2] == pytest.approx(120.0)
    with pytest.raises(KeyError):
        tables.view_matrix(["NOPE"])


def _first_masked_index(ft: FeatureTables) -> int:
    return int(ft.views.index[~ft.views["mask"]][0])


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("cue_on_masked_view", "must be NaN where mask is False"),
        ("q_without_cue", "must be 0 where cue_tau is NaN"),
        ("q_out_of_range", "q_a must be finite and in [0, 1]"),
        ("missing_slot", "without exactly slots"),
        ("lean_invalid_with_t", "must be NaN when lean_valid is False"),
        ("mixed_provenance", "mixed data_provenance"),
        ("manifest_missing_key", "manifest: missing key 'units'"),
        ("cue_a_out_of_range", "cue_a outside [0, 1]"),
        ("calibrated_without_valid_thermal", "tau_is_calibrated=True requires thermal_valid=True"),
        ("usable_count_mismatch", "n_usable_views"),
    ],
)
def test_validators_catch_contract_violations(
    tables: FeatureTables, mutation: str, expected: str
) -> None:
    v, t, m = tables.views.copy(), tables.trees.copy(), dict(tables.manifest)
    if mutation == "cue_on_masked_view":
        v.loc[_first_masked_index(tables), "cue_a"] = 0.5
    elif mutation == "q_without_cue":
        i = int(v.index[v["cue_tau"].isna()][0])
        v.loc[i, "q_tau"] = 0.3
    elif mutation == "q_out_of_range":
        v.loc[0, "q_a"] = 1.5
    elif mutation == "missing_slot":
        v = v.drop(index=v.index[(v.tree_id == "SCN_0004") & (v.view_slot == 5)]).reset_index(
            drop=True
        )
    elif mutation == "lean_invalid_with_t":
        i = int(t.index[~t["lean_valid"]][0])
        t.loc[i, "lean_tx"] = 0.1
    elif mutation == "mixed_provenance":
        v["data_provenance"] = v["data_provenance"].astype(object)
        v.loc[0, "data_provenance"] = "real"
    elif mutation == "manifest_missing_key":
        m.pop("units")
    elif mutation == "cue_a_out_of_range":
        i = int(v.index[v["mask"]][0])
        v.loc[i, "cue_a"] = 1.2
    elif mutation == "calibrated_without_valid_thermal":
        i = int(v.index[~v["thermal_valid"]][0])
        v.loc[i, "tau_is_calibrated"] = True
    elif mutation == "usable_count_mismatch":
        t.loc[0, "n_usable_views"] = 0
    errors = validate_feature_tables(FeatureTables(v, t, m))
    assert any(expected in e for e in errors), errors


def test_write_refuses_invalid_tables(tmp_path: Path, scene_extraction) -> None:
    r = scene_extraction
    bad = r.views.copy()
    bad.loc[bad.index[~bad["mask"]][0], "cue_s"] = 0.5
    with pytest.raises(ValueError, match="failed validation"):
        write_feature_tables(tmp_path, bad, r.trees, r.manifest)
    assert not (tmp_path / FEATURES_VIEWS_FILE).exists()


def test_load_missing_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_feature_tables(tmp_path)


def test_column_groups_follow_cue_order() -> None:
    assert CUE_COLUMNS == ("cue_a", "cue_s", "cue_lambda", "cue_tau")
    assert Q_COLUMNS == ("q_a", "q_s", "q_lambda", "q_tau")
