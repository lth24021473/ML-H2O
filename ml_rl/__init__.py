"""Independent Machine Learning & Reinforcement Learning research package."""

from pathlib import Path

ML_RL_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_RL_DIR.parent
CONFIGS_DIR = ML_RL_DIR / "configs"
DEFAULT_SPLITS_PATH = CONFIGS_DIR / "splits.yaml"
DEFAULT_EXPERIMENT_CONFIG_PATH = CONFIGS_DIR / "experiment_defaults.yaml"
DEFAULT_FROZEN_BASELINES_PATH = CONFIGS_DIR / "frozen_baselines.json"

__all__ = [
    "CONFIGS_DIR",
    "DEFAULT_EXPERIMENT_CONFIG_PATH",
    "DEFAULT_FROZEN_BASELINES_PATH",
    "DEFAULT_SPLITS_PATH",
    "ML_RL_DIR",
    "REPO_ROOT",
]
