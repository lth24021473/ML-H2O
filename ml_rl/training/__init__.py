"""Task 1.2 Behavior Cloning training preparation: splits, DataLoader, losses, and metrics."""

from ml_rl.training.dataloader import BCBatch, BCDataLoader, FORBIDDEN_INPUT_KEYS
from ml_rl.training.losses import BCLossConfig, compute_bc_loss_numpy
from ml_rl.training.metrics import BCMetricsAccumulator
from ml_rl.training.splits import (
    DEFAULT_INTERNAL_VAL_BUILDING,
    SPLIT_SCHEMA_VERSION,
    TrainingSplitError,
    build_grouped_bc_split_manifest,
    compute_training_subset_statistics,
    verify_split_manifest_isolation,
)

__all__ = [
    "BCBatch",
    "BCDataLoader",
    "FORBIDDEN_INPUT_KEYS",
    "BCLossConfig",
    "compute_bc_loss_numpy",
    "BCMetricsAccumulator",
    "DEFAULT_INTERNAL_VAL_BUILDING",
    "SPLIT_SCHEMA_VERSION",
    "TrainingSplitError",
    "build_grouped_bc_split_manifest",
    "compute_training_subset_statistics",
    "verify_split_manifest_isolation",
]
