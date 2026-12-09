"""Offline ML training, evaluation, and weight export package for Smart Buildings."""
from __future__ import annotations

from pathlib import Path

from submissions.registry import resolve_policy_path

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
ARTIFACTS_DIR = ML_DIR / "artifacts"
DEFAULT_POLICY_PATH = resolve_policy_path("v_7")
ML_SUBMISSIONS_DIR = PROJECT_ROOT / "submissions" / "hybrid" / "physics_ml"

__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_POLICY_PATH",
    "ML_DIR",
    "ML_SUBMISSIONS_DIR",
    "PROJECT_ROOT",
]
