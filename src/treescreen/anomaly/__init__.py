"""Fold-local anomaly scoring for synthetic and real feature tables."""

from .classical import (
    ClassicalAutoencoder,
    MahalanobisDetector,
    PercentileScorer,
    UnentangledDetector,
)
from .sound import SoundViewSet

__all__ = [
    "ClassicalAutoencoder",
    "MahalanobisDetector",
    "PercentileScorer",
    "SoundViewSet",
    "UnentangledDetector",
]
