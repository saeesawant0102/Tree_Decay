"""Consistent logging configuration for treescreen scripts and modules."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "treescreen", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger writing to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
