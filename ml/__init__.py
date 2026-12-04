"""Offline ML training, evaluation, and weight export package for Smart Buildings."""
from __future__ import annotations

from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
ARTIFACTS_DIR = ML_DIR / "artifacts"
DEFAULT_POLICY_PATH = (
    PROJECT_ROOT / "submissions" / "Physics-based Adaptive EMPC" / "v_7.py"
)
ML_SUBMISSIONS_DIR = PROJECT_ROOT / "submissions" / "Offline ML + Physics EMPC"

__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_POLICY_PATH",
    "ML_DIR",
    "ML_SUBMISSIONS_DIR",
    "PROJECT_ROOT",
]
