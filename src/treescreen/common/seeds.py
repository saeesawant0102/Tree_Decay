"""Central deterministic seeding utilities."""

from __future__ import annotations

import hashlib
import random

import numpy as np

DEFAULT_BASE_SEED: int = 12345


def derive_seed(base_seed: int, component: str) -> int:
    """Derive a stable 32-bit unsigned integer seed from base_seed and component name.

    Uses SHA-256 rather than Python's salted built-in hash() so seeds are identical
    across processes, OSes, and Python invocations.
    """
    payload = f"{int(base_seed)}:{component}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def seed_everything(
    base_seed: int = DEFAULT_BASE_SEED, component: str = "global"
) -> np.random.Generator:
    """Seed Python stdlib random, NumPy (and PyTorch if available) deterministically."""
    seed = derive_seed(base_seed, component)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # lazy import so data code works without torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    return np.random.default_rng(seed)
