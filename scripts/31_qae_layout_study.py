"""Compare QAE CNOT layouts and the classical detectors on invented sound views (K6, DR-31).

Each detector is fitted on synthetic "sound" views and must tell shifted copies of unseen
sound views from the originals. Reported value: ROC-AUC (0.5 = blind, below 0.5 = shifted
views look *more* normal than unshifted ones).

* ``one_cue_min``  - worst of the eight one-cue shifts of +/-3 SD (the DR-51 audit);
* ``joint_min``    - worst of all shifts of two or more cues by +/-3 SD at once;
* ``all_up``       - all four cues +3 SD, the pattern a badly decayed trunk could give.

SYNTHETIC DATA - NOT A SCIENTIFIC RESULT. It reads no real file.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from treescreen.anomaly.classical import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    UnentangledDetector,
)
from treescreen.anomaly.sound import SoundViewSet
from treescreen.quantum.circuit import ENTANGLERS
from treescreen.quantum.qae import QuantumAutoencoder

SHIFTS = [np.array(s) for s in itertools.product((-1, 0, 1), repeat=4) if any(s)]
CORRELATION = np.array(
    [[1, 0.6, 0.2, 0.4], [0.6, 1, 0.1, 0.5], [0.2, 0.1, 1, 0.1], [0.4, 0.5, 0.1, 1]]
)


def sound_views(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(n, 4))
    if kind == "independent":
        return z
    if kind == "correlated":
        return z @ np.linalg.cholesky(CORRELATION).T
    if kind == "skewed":  # area and irregularity cues are positive with a long tail
        return np.column_stack(
            [np.exp(0.7 * z[:, 0]), np.exp(0.5 * z[:, 1] + 0.3 * z[:, 0]), z[:, 2], np.abs(z[:, 3])]
        )
    raise ValueError(kind)


def detectors() -> dict:
    out = {
        f"qae_{name}": QuantumAutoencoder(entangler=name, allow_unapproved_circuit=True)
        for name in ENTANGLERS
    }
    out["mahalanobis"] = MahalanobisDetector()
    out["classical_ae"] = ClassicalAutoencoder()
    out["unentangled"] = UnentangledDetector()
    return out


def evaluate(detector, held: np.ndarray, sd: np.ndarray) -> dict[str, float]:
    base = detector.distance(held)
    truth = np.r_[np.zeros(len(held)), np.ones(len(held))]
    one, joint, all_up = [], [], np.nan
    for shift in SHIFTS:
        auc = roc_auc_score(truth, np.r_[base, detector.distance(held + 3 * shift * sd)])
        (one if np.abs(shift).sum() == 1 else joint).append(auc)
        if (shift == 1).all():
            all_up = auc
    return {"one_cue_min": min(one), "joint_min": min(joint), "all_up": all_up}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-fit", type=int, default=400)
    parser.add_argument("--n-held", type=int, default=150)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON file")
    args = parser.parse_args(argv)
    rows = []
    for kind, seed in itertools.product(("independent", "correlated", "skewed"), range(args.seeds)):
        rng = np.random.default_rng(1000 + seed)
        data = SoundViewSet(
            sound_views(kind, args.n_fit, rng), sound_views(kind, args.n_held, rng), (), ()
        )
        sd = data.fit_views.std(axis=0)
        for name, detector in detectors().items():
            result = evaluate(detector.fit(data, seed=seed), data.heldback_views, sd)
            rows.append({"data": kind, "seed": seed, "detector": name, **result})
    table = pd.DataFrame(rows)
    columns = ["one_cue_min", "joint_min", "all_up"]
    print("SYNTHETIC DATA - NOT A SCIENTIFIC RESULT")
    print(table.groupby(["data", "detector"])[columns].mean().round(3).to_string())
    print(table.groupby("detector")[columns].agg(["mean", "min"]).round(3).to_string())
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
