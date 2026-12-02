"""Repository paths and import setup. No machine-specific absolute paths."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANUFACTURING_DIR = REPO_ROOT / "manufacturing_twin"
HEALTHCARE_DIR = REPO_ROOT / "healthcare_twin"
RESULTS_DIR = REPO_ROOT / "results" / "ablation"
PUBLISHED_MODEL_DIR = MANUFACTURING_DIR / "models" / "metropt3_sae"


def ensure_import_paths() -> None:
    """Put both twins on sys.path so their modules import as they do in each app."""
    for path in (HEALTHCARE_DIR, MANUFACTURING_DIR):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
