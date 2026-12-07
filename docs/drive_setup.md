# Dataset Storage & Windows PowerShell Setup (`docs/drive_setup.md`)

> **Important:** Real dataset acquisition and placement are **PENDING REAL-DATA CONFIRMATION**.
> Never copy raw images, thermal files, or private coordinates into the Git repository.

---

## 1. Google Drive Dataset Setup

1. Request access to the shared dataset folder from the project lead: `<DRIVE_LINK_PENDING>`.
2. Install **Google Drive for Desktop** and mark the shared folder **Available offline**, **or** download and copy it to a local SSD (recommended: streaming Drive folders are slow for multi-view image reads).
3. Keep the dataset **outside** `<REPO_NAME>` (e.g., `D:\treescreen_data` or `%USERPROFILE%\treescreen_data` if no `D:` drive exists).

---

## 2. Windows PowerShell Environment Setup (Python 3.11)

Requires **Python 3.11** (`py -3.11 --version`).

```powershell
git clone https://github.com/saeesawant0102/Tree_Decay.git
cd Tree_Decay

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If script execution is blocked in your PowerShell session:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Verify the environment (Python 3.11, imports, CPU-first device fallback, and PennyLane `default.qubit` availability):

```powershell
python scripts/00_check_env.py
```

---

## 3. Setting `TREESCREEN_DATA_ROOT` and `TREESCREEN_OUTPUT_ROOT`

For the **current PowerShell session only**:

```powershell
# Example if D:\ exists:
$env:TREESCREEN_DATA_ROOT   = "D:\treescreen_data"
# Or, if D:\ does not exist:
# $env:TREESCREEN_DATA_ROOT = "$env:USERPROFILE\treescreen_data"

$env:TREESCREEN_OUTPUT_ROOT = "$PWD\outputs"
```

To **persist** `TREESCREEN_DATA_ROOT` for your Windows user account (run this yourself and open a new terminal afterwards):

```powershell
setx TREESCREEN_DATA_ROOT "$env:USERPROFILE\treescreen_data"
# Or, if using D:\:
# setx TREESCREEN_DATA_ROOT "D:\treescreen_data"
```

---

## 4. Running Phase 1 Validation, Splits, and Tests

```powershell
# Validate dataset at $TREESCREEN_DATA_ROOT
python scripts/01_validate_dataset.py --config configs/paths.yaml

# Generate deterministic grouped splits (block5 + lowo)
python scripts/02_make_splits.py --config configs/paths.yaml --seed 12345

# Run fast synthetic tests (real_data tests skip when no real data exist)
pytest -m "not real_data and not slow"
pytest -m real_data
pytest --cov=treescreen
```
