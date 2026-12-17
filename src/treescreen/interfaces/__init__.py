"""Step 0 shared interfaces: file formats, model interface, mask/outline helpers, fake files.

See docs/interfaces.md. Every stream reads and writes these formats so nobody needs another
person's real output to start working.
"""

from treescreen.interfaces.bundle import Bundle, BundleError, load_bundle, validate_bundle
from treescreen.interfaces.formats import (
    BANNED_INPUT_COLUMNS,
    CUE_SETS,
    DEFAULT_CUE_SET,
    INTERFACES_VERSION,
    check_no_banned_inputs,
)
from treescreen.interfaces.model import (
    RandomScoreModel,
    TestData,
    TrainData,
    TreeModel,
    build_fold,
    check_scores,
    run_local_cv,
)

__all__ = [
    "BANNED_INPUT_COLUMNS",
    "CUE_SETS",
    "DEFAULT_CUE_SET",
    "INTERFACES_VERSION",
    "Bundle",
    "BundleError",
    "RandomScoreModel",
    "TestData",
    "TrainData",
    "TreeModel",
    "build_fold",
    "check_no_banned_inputs",
    "check_scores",
    "load_bundle",
    "run_local_cv",
    "validate_bundle",
]
