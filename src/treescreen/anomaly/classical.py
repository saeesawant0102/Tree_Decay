"""Classical distances and strict empirical percentile calibration."""

import numpy as np

from .sound import SoundViewSet


def _matrix(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
        raise ValueError("expected finite array of shape (N, 4)")
    return a


class PercentileScorer:
    def fit(self, distances: np.ndarray) -> "PercentileScorer":
        d = np.asarray(distances, dtype=np.float64)
        if d.ndim != 1 or not d.size or not np.isfinite(d).all() or (d < 0).any():
            raise ValueError("reference distances must be nonempty, finite and nonnegative")
        self.reference_ = np.sort(d.copy())
        return self

    def transform(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        if d.ndim != 1 or not np.isfinite(d).all() or (d < 0).any():
            raise ValueError("distances must be finite and nonnegative")
        return np.searchsorted(self.reference_, d, side="left") / len(self.reference_)


class _Standardized:
    n_trainable_params = 0

    def _fit_scale(self, fit_set: SoundViewSet) -> np.ndarray:
        x = _matrix(fit_set.fit_views)
        if len(x) < 2:
            raise ValueError("at least two fitting views are required")
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        if np.any(self.scale_ <= 1e-12):
            raise ValueError("fitting cues must have nonzero variance")
        return (x - self.mean_) / self.scale_

    def _transform(self, x: np.ndarray) -> np.ndarray:
        return (_matrix(x) - self.mean_) / self.scale_


class MahalanobisDetector(_Standardized):
    name = "mahalanobis"

    def __init__(self, regularization: float = 1e-6):
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be positive")
        self.regularization = regularization

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> "MahalanobisDetector":
        x = self._fit_scale(fit_set)
        covariance = np.cov(x, rowvar=False) + self.regularization * np.eye(4)
        self.precision_ = np.linalg.inv(covariance)
        return self

    def distance(self, x: np.ndarray) -> np.ndarray:
        z = self._transform(x)
        return np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", z, self.precision_, z)))


class UnentangledDetector(_Standardized):
    name = "unentangled"

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> "UnentangledDetector":
        phi = np.pi * np.tanh(self._fit_scale(fit_set) / 2)
        s, c = np.sin(phi).mean(axis=0), np.cos(phi).mean(axis=0)
        if np.any(np.hypot(s, c) < 1e-12):
            raise ValueError("circular mean is undefined")
        self.mu_ = np.arctan2(s, c)
        return self

    def distance(self, x: np.ndarray) -> np.ndarray:
        phi = np.pi * np.tanh(self._transform(x) / 2)
        return (np.sin((phi - self.mu_) / 2) ** 2).mean(axis=1)


class ClassicalAutoencoder(_Standardized):
    """CPU 4→2→4 autoencoder; defaults are provisional DR-49 choices."""

    name = "classical_ae"
    n_trainable_params = 22

    def __init__(self, epochs: int = 200, learning_rate: float = 0.01):
        if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("epochs and learning rate must be positive")
        self.epochs = epochs
        self.learning_rate = learning_rate

    def fit(self, fit_set: SoundViewSet, *, seed: int = 0) -> "ClassicalAutoencoder":
        import torch

        x = torch.tensor(self._fit_scale(fit_set), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model_ = torch.nn.Sequential(
                torch.nn.Linear(4, 2), torch.nn.Tanh(), torch.nn.Linear(2, 4)
            )
            opt = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
            for _ in range(self.epochs):
                opt.zero_grad()
                loss = torch.mean((self.model_(x) - x) ** 2)
                loss.backward()
                opt.step()
        self.model_.eval()
        return self

    def distance(self, x: np.ndarray) -> np.ndarray:
        import torch

        z = torch.tensor(self._transform(x), dtype=torch.float32)
        with torch.no_grad():
            return ((self.model_(z) - z) ** 2).mean(dim=1).numpy().astype(np.float64)
