"""M0-M4 behind the Step 0 ``TreeModel`` interface (K2, K4, K7).

Everything is learned inside ``fit`` from the training trees of the fold: covariate and cue
scaling, the anomaly detector (sound training trees only), the number of epochs and, when
asked for, the calibration. For the last two, the training trees are split again by whole
groups, and every step before them is refitted inside each internal split.

The default score is for ranking: the mean output of class-balanced networks. It is not a
probability. Evaluation pools the scores of all outer folds, and a calibrated score carries
the decay rate of its own training trees. That rate is high exactly when the test fold has
few decayed trees, so ranking calibrated scores across folds pushes the AUC below 0.5 when
there is no signal (``docs/model_spec.md`` §6). Use ``calibrate=True`` for a separate run
that reports the Brier score and reliability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression

from treescreen.anomaly.step0_detectors import fit_sound_detector, score_detector_views
from treescreen.common.config import ConfigError
from treescreen.common.constants import V_MAX
from treescreen.common.seeds import derive_seed
from treescreen.gating.gated_features import resolve_detector_name
from treescreen.interfaces.model import TestData, TrainData
from treescreen.models.multiview import MultiViewNet, weighted_bce
from treescreen.quantum.circuit import is_circuit_approved

_NUMERIC = ("height_m", "dbh_cm")
_CATEGORIES = ("genus", "leaf_type")


@dataclass(frozen=True)
class MultiViewConfig:
    """Settings of one candidate. Defaults equal ``configs/model.yaml``."""

    conv_channels: int = 16
    conv_kernel: int = 3
    view_hidden: int = 32
    attention_hidden: int = 16
    mlp_hidden: int = 32
    dropout: float = 0.1
    learning_rate: float = 1e-3
    gate_learning_rate: float = 2e-2
    weight_decay: float = 1e-4
    max_epochs: int = 200
    patience: int = 20
    n_seeds: int = 10
    n_seeds_internal: int = 3
    calibrate: bool = False

    def __post_init__(self) -> None:
        positive = (
            "conv_channels conv_kernel view_hidden attention_hidden mlp_hidden "
            "max_epochs patience n_seeds n_seeds_internal"
        ).split()
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.gate_learning_rate > 0:
            raise ValueError("gate_learning_rate must be positive")
        if not self.learning_rate > 0 or self.weight_decay < 0 or not 0 <= self.dropout < 1:
            raise ValueError("invalid learning_rate, weight_decay or dropout")

    def network_kwargs(self) -> dict:
        names = "conv_channels conv_kernel view_hidden attention_hidden mlp_hidden dropout"
        return {name: getattr(self, name) for name in names.split()}


def load_model_config(path: Path | str = "configs/model.yaml") -> MultiViewConfig:
    """Read ``configs/model.yaml``; unknown or repeated keys are errors."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or set(raw) != {"model", "train"}:
        raise ConfigError("model config needs exactly the sections 'model' and 'train'")
    if set(raw["model"]) & set(raw["train"]):
        raise ConfigError("a setting appears in both sections")
    values = {**raw["model"], **raw["train"]}
    unknown = set(values) - {f.name for f in fields(MultiViewConfig)}
    if unknown:
        raise ConfigError(f"unknown model settings {sorted(unknown)}")
    return MultiViewConfig(**values)


def _subset(train: TrainData, ids: list[str], seed: int) -> TrainData:
    keep = set(ids)
    order = [t for t in train.tree_ids if t in keep]
    views = train.feature_views
    return replace(
        train,
        tree_ids=tuple(order),
        y=train.y.loc[order],
        inner_folds=train.inner_folds.loc[order],
        groups=train.groups.loc[order],
        context=train.context.loc[order],
        feature_views=views.loc[views["tree_id"].isin(keep)].reset_index(drop=True),
        feature_trees=train.feature_trees.loc[order],
        embeddings=None,
        seed=seed,
    )


def _internal_splits(train: TrainData) -> list[tuple[list[str], list[str]]]:
    """(fit trees, validation trees) pairs that never split a group.

    Uses the plan's inner folds. When only one is left (tuning on a two-fold file), whole
    groups are dealt into up to three parts instead. Splits without both classes, or
    without the four sound trees a detector needs, are skipped.
    """
    ids = list(train.tree_ids)
    fold = train.inner_folds.loc[ids]
    if fold.nunique() < 2:
        names = sorted(train.groups.loc[ids].astype(str).unique())
        order = np.random.default_rng(derive_seed(train.seed, "internal_groups")).permutation(names)
        part = {g: i % min(3, len(names)) for i, g in enumerate(order)}
        fold = train.groups.loc[ids].astype(str).map(part)
        if fold.nunique() < 2:
            return []
    splits = []
    for j in sorted(fold.unique()):
        fit_ids = [t for t in ids if fold.loc[t] != j]
        val_ids = [t for t in ids if fold.loc[t] == j]
        y = train.y.loc[fit_ids]
        if y.nunique() == 2 and int(y.eq(0).sum()) >= 4:
            splits.append((fit_ids, val_ids))
    return splits


class _Inputs:
    """Turns tables into tensors with statistics and a detector fitted on training trees."""

    def __init__(self, model_id: str) -> None:
        self.detector_kind = resolve_detector_name(model_id)

    def fit(self, train: TrainData) -> _Inputs:
        self.cue_order_ = tuple(train.cue_order)
        ctx = train.context.loc[list(train.tree_ids)]
        number = self._numbers(ctx)
        if np.isnan(number).all(axis=0).any():
            raise ValueError("a numeric covariate is missing for all training trees")
        self.median_ = np.nanmedian(number, axis=0)
        filled = np.where(np.isnan(number), self.median_, number)
        self.u_mean_, self.u_scale_ = filled.mean(axis=0), _safe_scale(filled.std(axis=0))
        self.levels_ = {c: tuple(sorted(ctx[c].dropna().astype(str).unique())) for c in _CATEGORIES}
        x, _, mask, _, t, lean_ok = self._arrays(train)
        if not mask.any():
            raise ValueError("no training tree has a usable view")
        self.x_mean_, self.x_scale_ = x[mask].mean(axis=0), _safe_scale(x[mask].std(axis=0))
        lean = t[lean_ok]
        self.t_mean_ = lean.mean(axis=0) if len(lean) else np.zeros(2)
        self.t_scale_ = _safe_scale(lean.std(axis=0)) if len(lean) else np.ones(2)
        self.detector_ = self.scorer_ = self.split_ = None
        if self.detector_kind != "none":
            self.detector_, self.scorer_, self.split_ = fit_sound_detector(
                train, self.detector_kind
            )
        return self

    @property
    def n_covariates(self) -> int:
        return len(_NUMERIC) + sum(len(v) for v in self.levels_.values())

    @staticmethod
    def _numbers(ctx: pd.DataFrame) -> np.ndarray:
        out = np.column_stack(
            [pd.to_numeric(ctx[c], errors="raise").to_numpy(dtype=float) for c in _NUMERIC]
        )
        if np.isinf(out).any():
            raise ValueError("infinite covariate values are not allowed")
        return out

    def _arrays(self, data: TrainData | TestData):
        """Raw arrays per tree and slot. Usable = view mask and all four cues present."""
        if tuple(data.cue_order) != self.cue_order_ or len(self.cue_order_) != 4:
            raise ValueError("four cues in the training order are required")
        ids = list(data.tree_ids)
        views = data.feature_views
        if views.duplicated(["tree_id", "view_slot"]).any():
            raise ValueError("duplicate view slot for a tree")
        index = pd.MultiIndex.from_product([ids, range(V_MAX)], names=["tree_id", "view_slot"])
        table = views.set_index(["tree_id", "view_slot"]).reindex(index)
        shape = (len(ids), V_MAX, 4)
        cues = [f"cue_{c}" for c in self.cue_order_]
        quality = [f"q_{c}" for c in self.cue_order_]
        x = table[cues].to_numpy(dtype=float).reshape(shape)
        q = table[quality].to_numpy(dtype=float).reshape(shape)
        mask = table["mask"].eq(True).to_numpy().reshape(shape[:2]) & np.isfinite(x).all(axis=2)
        if np.isnan(q[mask]).any():
            raise ValueError("a usable view has no cue quality")
        view_id = table["view_id"].to_numpy(dtype=object).reshape(shape[:2])
        trees = data.feature_trees.loc[ids]
        lean_ok = trees["lean_valid"].eq(True).to_numpy()
        t = trees[["lean_tx", "lean_ty"]].to_numpy(dtype=float)
        if not np.isfinite(t[lean_ok]).all():
            raise ValueError("a valid lean fit has missing components")
        return x, q, mask, view_id, t, lean_ok

    def transform(self, data: TrainData | TestData) -> dict[str, torch.Tensor | None]:
        ids = list(data.tree_ids)
        x, q, mask, view_id, t, lean_ok = self._arrays(data)
        ctx = data.context.loc[ids]
        number = self._numbers(ctx)
        number = (np.where(np.isnan(number), self.median_, number) - self.u_mean_) / self.u_scale_
        onehot = [
            ctx[c].astype(str).eq(level).to_numpy(dtype=float)
            for c in _CATEGORIES
            for level in self.levels_[c]
        ]
        z = np.where(mask[..., None], (x - self.x_mean_) / self.x_scale_, 0.0)
        lean = np.where(lean_ok[:, None], (t - self.t_mean_) / self.t_scale_, 0.0)
        out = {
            "x": z,
            "q": np.where(mask[..., None], q, 0.0),
            "t": lean,
            "u": np.column_stack([number, *onehot]),
        }
        tensors = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in out.items()}
        tensors["mask"] = torch.as_tensor(mask)
        tensors["rho"] = None
        if self.detector_ is not None:
            scored = score_detector_views(
                data.feature_views,
                tree_ids=tuple(ids),
                cue_order=self.cue_order_,
                detector=self.detector_,
                scorer=self.scorer_,
            ).set_index("view_id")["rho"]
            rho = pd.Series(view_id.ravel()).map(scored).to_numpy(dtype=float).reshape(mask.shape)
            rho = np.where(mask, rho, 0.0)
            tensors["rho"] = torch.as_tensor(rho, dtype=torch.float32)
        return tensors


def _safe_scale(scale: np.ndarray) -> np.ndarray:
    return np.where(scale > 1e-12, scale, 1.0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class MultiViewModel:
    """One of M0-M4. The runner makes a fresh instance per outer fold."""

    def __init__(self, model_id: str = "M0", config: MultiViewConfig | None = None, **overrides):
        if model_id not in {"M0", "M1", "M2", "M3", "M4"}:
            raise ValueError("model_id must be M0, M1, M2, M3 or M4")
        self.model_id = model_id
        self.config = replace(config or MultiViewConfig(), **overrides)

    def _check_inputs(self, data: TrainData | TestData) -> None:
        if data.feature_views is None or data.feature_trees is None:
            raise ValueError(f"{self.model_id} needs feature_views and feature_trees")
        ids = list(data.tree_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("tree IDs must be nonempty and unique")
        if self.model_id == "M4" and not is_circuit_approved():
            provenance = set(data.context["data_provenance"].astype(str))
            if provenance != {"synthetic"}:
                raise PermissionError(
                    "M4 may not run on real data: the quantum circuit (DR-31) is not approved"
                )

    def _train_net(self, tensors, y, n_covariates, seed, *, epochs, validation=None):
        """Train one network; with ``validation`` stop early and return the best epoch."""
        cfg = self.config
        labels = torch.tensor(np.array(y), dtype=torch.float32)
        n1 = float(labels.sum())
        n0 = len(y) - n1
        weights = {"w1": len(y) / (2 * n1), "w0": len(y) / (2 * n0)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = MultiViewNet(self.model_id, n_covariates, **cfg.network_kwargs())
            gate = [] if net.gate is None else list(net.gate.parameters())
            rest = [p for name, p in net.named_parameters() if not name.startswith("gate.")]
            optimiser = torch.optim.Adam(
                [
                    {"params": rest, "lr": cfg.learning_rate},
                    *([{"params": gate, "lr": cfg.gate_learning_rate}] if gate else []),
                ],
                weight_decay=cfg.weight_decay,
            )
            best_loss, best_epoch, best_state = np.inf, 0, None
            for epoch in range(1, epochs + 1):
                net.train()
                optimiser.zero_grad()
                weighted_bce(net(**tensors), labels, **weights).backward()
                optimiser.step()
                if validation is None:
                    continue
                net.eval()
                with torch.no_grad():
                    y_val = torch.tensor(np.array(validation[1]), dtype=torch.float32)
                    loss = float(weighted_bce(net(**validation[0]), y_val, **weights))
                if loss < best_loss - 1e-6:
                    best_loss, best_epoch = loss, epoch
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                elif epoch - best_epoch >= cfg.patience:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch

    @staticmethod
    def _mean_probability(nets, tensors) -> np.ndarray:
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(net(**tensors)) for net in nets]).mean(dim=0)
        return p.numpy().astype(float)

    def fit(self, train: TrainData) -> MultiViewModel:
        self._check_inputs(train)
        cfg = self.config
        ids = list(train.tree_ids)
        y = train.y.loc[ids].to_numpy(dtype=int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("training fold must contain both binary classes")

        epochs, oof_p, oof_y = [], [], []
        for j, (fit_ids, val_ids) in enumerate(_internal_splits(train)):
            part = _subset(train, fit_ids, derive_seed(train.seed, f"internal_{j}"))
            held = _subset(train, val_ids, part.seed)
            inputs = _Inputs(self.model_id).fit(part)
            x_fit, x_val = inputs.transform(part), inputs.transform(held)
            y_fit = part.y.loc[list(part.tree_ids)].to_numpy(dtype=int)
            y_val = held.y.loc[list(held.tree_ids)].to_numpy(dtype=int)
            nets = []
            for s in range(cfg.n_seeds_internal):
                net, best = self._train_net(
                    x_fit,
                    y_fit,
                    inputs.n_covariates,
                    derive_seed(part.seed, f"net_{s}"),
                    epochs=cfg.max_epochs,
                    validation=(x_val, y_val),
                )
                nets.append(net)
                epochs.append(best)
            oof_p.append(self._mean_probability(nets, x_val))
            oof_y.append(y_val)

        self.epochs_ = max(1, int(np.median(epochs))) if epochs else cfg.max_epochs
        self.calibrator_ = None
        if cfg.calibrate and oof_y and len(np.unique(np.concatenate(oof_y))) == 2:
            logits = _logit(np.concatenate(oof_p))[:, None]
            platt = LogisticRegression(C=1.0, max_iter=1000).fit(logits, np.concatenate(oof_y))
            # A negative slope would reverse the ranking on the strength of noise.
            self.calibrator_ = platt if platt.coef_[0, 0] > 0 else None

        self.inputs_ = _Inputs(self.model_id).fit(train)
        tensors = self.inputs_.transform(train)
        self.nets_ = [
            self._train_net(
                tensors,
                y,
                self.inputs_.n_covariates,
                derive_seed(train.seed, f"final_net_{s}"),
                epochs=self.epochs_,
            )[0]
            for s in range(cfg.n_seeds)
        ]
        return self

    def score(self, test: TestData) -> pd.Series:
        self._check_inputs(test)
        p = self._mean_probability(self.nets_, self.inputs_.transform(test))
        if self.calibrator_ is not None:
            p = self.calibrator_.predict_proba(_logit(p)[:, None])[:, 1]
        return pd.Series(p, index=list(test.tree_ids), dtype=float)

    def metadata(self) -> dict:
        """Aggregate run facts, with no tree ID (safe to post)."""
        detector = self.inputs_.detector_
        out = {
            "model_id": self.model_id,
            "config": asdict(self.config),
            "epochs": self.epochs_,
            "calibrated": self.calibrator_ is not None,
            "n_network_parameters": sum(p.numel() for p in self.nets_[0].parameters()),
            "detector": self.inputs_.detector_kind,
            "n_detector_parameters": getattr(detector, "n_trainable_params", 0),
        }
        if self.model_id != "M0":
            out["gate_gamma"] = [n.gate.gamma.detach().tolist() for n in self.nets_]
            out["gate_delta"] = [n.gate.delta.detach().tolist() for n in self.nets_]
        return out
