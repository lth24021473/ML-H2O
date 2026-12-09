"""Offline trajectory collection, zero-pickle NPZ storage, validation, and streaming reader."""

from ml_rl.data.collector import (
    ActionExplorer,
    CollectionError,
    ExplorationConfig,
    assert_allowed_training_scenario,
    collect_dataset,
    collect_single_episode,
    resolve_verified_teacher,
)
from ml_rl.data.dataset import (
    OfflineTrajectoryDataset,
    collate_graph_batch,
    collate_padded_batch,
)
from ml_rl.data.schema import (
    ALLOWED_TEACHERS,
    DATASET_KIND_EXPERT,
    DATASET_KIND_EXPLORATORY,
    DISALLOWED_LEGACY_TEACHERS,
    TRAJECTORY_SCHEMA_VERSION,
    DatasetSchemaError,
    EpisodeTrajectory,
    validate_episode_trajectory,
)
from ml_rl.data.storage import (
    DatasetManifestStore,
    DatasetStorageError,
    compute_file_sha256,
    load_episode_npz,
    save_episode_npz,
)
from ml_rl.data.validator import DatasetValidationError, validate_and_summarize_dataset

__all__ = [
    "ALLOWED_TEACHERS",
    "DATASET_KIND_EXPERT",
    "DATASET_KIND_EXPLORATORY",
    "DISALLOWED_LEGACY_TEACHERS",
    "TRAJECTORY_SCHEMA_VERSION",
    "DatasetSchemaError",
    "EpisodeTrajectory",
    "validate_episode_trajectory",
    "DatasetManifestStore",
    "DatasetStorageError",
    "compute_file_sha256",
    "load_episode_npz",
    "save_episode_npz",
    "ActionExplorer",
    "CollectionError",
    "ExplorationConfig",
    "assert_allowed_training_scenario",
    "collect_dataset",
    "collect_single_episode",
    "resolve_verified_teacher",
    "DatasetValidationError",
    "validate_and_summarize_dataset",
    "OfflineTrajectoryDataset",
    "collate_padded_batch",
    "collate_graph_batch",
]
