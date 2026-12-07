"""Real-data test placeholder (must SKIP when no real data exist)."""

from __future__ import annotations

import pytest

from treescreen.data.loaders import TreeDataset


@pytest.mark.real_data
def test_real_data_loads_cleanly(real_data_root) -> None:
    ds = TreeDataset.from_root(real_data_root)
    assert not ds.trees.empty
