"""Build tree-disjoint fitting and calibration sets without test-fold leakage."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

CUES = ("cue_a", "cue_s", "cue_lambda", "cue_tau")


def prepare_tomography_labels(tomography: pd.DataFrame, *, accepted_quality_flags: set[str]):
    """Convert C1 percentages only with an explicit quality policy.

    Missing and unrecognised quality flags are excluded, never assumed sound.
    """
    required = {"tree_id", "compromised_pct", "quality_flag", "ambiguous_flag"}
    if not required.issubset(tomography.columns) or not accepted_quality_flags:
        raise ValueError("C1 columns and a nonempty explicit quality policy are required")
    pct = pd.to_numeric(tomography["compromised_pct"], errors="coerce")
    if (pct.notna() & ~pct.between(0, 100)).any():
        raise ValueError("compromised_pct must be in [0,100]")
    return pd.DataFrame(
        {
            "tree_id": tomography["tree_id"],
            "compromised_fraction": pct / 100,
            "quality_ok": tomography["quality_flag"].isin(accepted_quality_flags)
            & tomography["ambiguous_flag"].eq(False).fillna(False),
        }
    )


@dataclass(frozen=True)
class SoundViewSet:
    """Container for sound-view partitions; use from_tables to enforce eligibility.

    Direct construction trusts the caller and does not validate labels or folds.
    """

    fit_views: np.ndarray
    heldback_views: np.ndarray
    fit_tree_ids: tuple[str, ...]
    heldback_tree_ids: tuple[str, ...]

    @classmethod
    def from_tables(
        cls,
        views: pd.DataFrame,
        labels: pd.DataFrame,
        train_tree_ids: list[str],
        *,
        threshold: float,
        seed: int,
        heldback_fraction: float = 0.25,
    ) -> "SoundViewSet":
        """Use confirmed, unambiguous tomography only; split at tree level.

        labels must have tree_id, compromised_fraction and quality_ok. Missing or
        ambiguous labels are excluded, never interpreted as sound.
        """
        if not 0 < threshold <= 1 or not 0 < heldback_fraction < 1:
            raise ValueError("threshold and heldback_fraction must lie in (0, 1]")
        required = {"tree_id", "view_id", "mask", *CUES}
        if not required.issubset(views.columns) or not {
            "tree_id",
            "compromised_fraction",
            "quality_ok",
        }.issubset(labels.columns):
            raise ValueError("missing required feature or tomography columns")
        if labels.tree_id.isna().any() or labels.tree_id.duplicated().any():
            raise ValueError("tomography tree IDs must be unique and non-null")
        if views.view_id.isna().any() or views.view_id.duplicated().any():
            raise ValueError("view IDs must be unique and non-null")
        ids = set(train_tree_ids)
        if not ids or len(ids) != len(train_tree_ids):
            raise ValueError("training tree IDs must be nonempty and unique")
        fraction = pd.to_numeric(labels.compromised_fraction, errors="coerce")
        invalid = fraction.notna() & ((fraction < 0) | (fraction > 1))
        if invalid.any():
            raise ValueError("compromised fraction must lie in [0, 1]")
        sound = labels.loc[
            labels.tree_id.isin(ids) & labels.quality_ok.eq(True) & fraction.lt(threshold),
            "tree_id",
        ]
        rows = views.loc[views.tree_id.isin(sound) & views["mask"].eq(True)].copy()
        values = rows.loc[:, list(CUES)].to_numpy(dtype=np.float64)
        rows = rows.loc[np.isfinite(values).all(axis=1)]
        trees = sorted(rows.tree_id.unique().tolist())
        if len(trees) < 2:
            raise ValueError("need at least two eligible sound trees")
        shuffled = np.random.default_rng(seed).permutation(trees)
        n_hold = min(len(trees) - 1, max(1, int(round(len(trees) * heldback_fraction))))
        held = tuple(sorted(shuffled[:n_hold].tolist()))
        fit = tuple(sorted(shuffled[n_hold:].tolist()))

        def matrix(tree_ids: tuple[str, ...]) -> np.ndarray:
            return rows.loc[rows.tree_id.isin(tree_ids), list(CUES)].to_numpy(dtype=np.float64)

        return cls(matrix(fit), matrix(held), fit, held)
