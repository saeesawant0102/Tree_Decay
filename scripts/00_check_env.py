"""Verify Python 3.11 environment, core imports, device fallback, and PennyLane availability."""

from __future__ import annotations

import importlib
import sys

from treescreen.common.device import select_device

REQUIRED_IMPORTS = (
    "numpy",
    "pandas",
    "pyarrow",
    "yaml",
    "scipy",
    "PIL",
    "cv2",
    "tifffile",
    "imageio",
    "sklearn",
    "matplotlib",
)


def main() -> int:
    py_ver = sys.version_info
    print(f"Python version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if (py_ver.major, py_ver.minor) != (3, 11):
        print("ERROR: Python 3.11 is required by the project specification (DR-20).")
        return 1

    missing: list[str] = []
    for mod in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod)
            print(f"  [OK] {mod}")
        except ImportError as exc:
            print(f"  [MISSING] {mod}: {exc}")
            missing.append(mod)

    dev = select_device("auto")
    print(
        f"Device resolution: resolved={dev.resolved}, "
        f"torch={dev.torch_available}, cuda={dev.cuda_available}"
    )
    print(f"  Note: {dev.reason}")

    try:
        import pennylane as qml

        _ = qml.device("default.qubit", wires=4)
        print(f"PennyLane: {qml.__version__} (default.qubit available — informational)")
    except Exception as exc:  # noqa: BLE001
        print(f"PennyLane: unavailable or failed ({exc}) — informational")

    if missing:
        print(f"ERROR: Missing required packages: {', '.join(missing)}")
        return 1

    print("Environment check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
