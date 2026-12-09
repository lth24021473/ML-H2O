"""Trajectory data schema, invariants, and validation for offline ML/RL datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml_rl.envs.action_codec import ACTION_TOLERANCE
from ml_rl.envs.representation import (
    D_AHU,
    D_GLOBAL,
    D_PLANT,
    D_ZONE,
    GLOBAL_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    AHU_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
)

TRAJECTORY_SCHEMA_VERSION = 1

DATASET_KIND_EXPERT = "expert"
DATASET_KIND_EXPLORATORY = "exploratory"
VALID_DATASET_KINDS = frozenset({DATASET_KIND_EXPERT, DATASET_KIND_EXPLORATORY})

ALLOWED_TEACHERS = frozenset({"v_9", "v_7", "pid_water"})
DISALLOWED_LEGACY_TEACHERS = frozenset(
    {
        "v_8",
        "v_10",
        "v8_ml",
        "v10_phys",
        "v10_oat",
        "v10_oat_bank",
        "v10_res",
        "v10_val",
        "v10_all",
    }
)

VALID_EPISODE_STATUSES = frozenset({"completed", "failed", "interrupted"})

REQUIRED_EPISODE_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "dataset_kind",
        "episode_id",
        "split",
        "building",
        "weather",
        "building_seed",
        "occupancy_seed",
        "random_seed",
        "episode_steps",
        "num_ahus",
        "num_zones",
        "teacher_policy_id",
        "teacher_source_sha256",
        "teacher_configuration",
        "teacher_configuration_sha256",
        "git_commit",
        "simulator_fingerprint",
        "splits_manifest_sha256",
        "feature_contract_sha256",
        "collection_configuration",
        "exploration_configuration",
        "trajectory_sha256",
        "artifact_relpath",
        "runtime_seconds",
        "peak_ram_mb",
        "artifact_size_bytes",
        "status",
    }
)

# Feature index helpers for prev-action alignment verification
_IDX_HAS_PREV_ACTION = GLOBAL_FEATURE_NAMES.index("has_prev_action")
_IDX_PLANT_PREV_DISC = PLANT_FEATURE_NAMES.index("hws_prev_discrete_cmd")
_IDX_PLANT_PREV_W = PLANT_FEATURE_NAMES.index("hws_prev_water_temp_cmd")
_IDX_PLANT_PREV_DP = PLANT_FEATURE_NAMES.index("hws_prev_dp_cmd")
_IDX_AHU_PREV_DISC = AHU_FEATURE_NAMES.index("ahu_prev_discrete_cmd")
_IDX_AHU_PREV_TEMP = AHU_FEATURE_NAMES.index("ahu_prev_temp_cmd")
_IDX_ZONE_PREV_DAMP = ZONE_FEATURE_NAMES.index("zone_prev_damper_cmd")


class DatasetSchemaError(ValueError):
    """Raised when an episode trajectory or manifest violates schema invariants."""


@dataclass(frozen=True)
class EpisodeTrajectory:
    """Variable-size building trajectory with T transitions and T+1 causal observations.

    Convention:
    - Observation at index ``t`` is ``o_t``; action at index ``t`` is ``a_t`` (executed);
      outcome at index ``t`` is ``(r_t, terminated_t, truncated_t)``; next observation is ``o_{t+1}``.
    - Static building topology is stored once per episode (not duplicated across timesteps).
    - When exploration is active (``is_exploratory=True``), ``teacher_*`` arrays store the
      unperturbed teacher action separately from executed actions so Behavior Cloning never
      mistakes exploratory actions for expert labels.
    """

    # Observations: T + 1 steps
    global_features: np.ndarray     # float32, (T+1, 25)
    plant_features: np.ndarray      # float32, (T+1, 12)
    ahu_features: np.ndarray        # float32, (T+1, K, 22)
    zone_features: np.ndarray       # float32, (T+1, V, 20)

    # Static topology (stored once)
    zone_to_ahu: np.ndarray         # int32,   (V,)
    zone_edge_index: np.ndarray     # int32,   (2, E)
    zone_edge_weight: np.ndarray    # float32, (E,)
    ahu_ids: tuple[str, ...]
    zone_ids: tuple[str, ...]

    # Executed actions (actually passed to simulator after validation/projection): T steps
    ahu_discrete: np.ndarray        # int32,   (T, K)
    plant_discrete: np.ndarray      # int32,   (T,)
    ahu_continuous: np.ndarray      # float32, (T, K, 3)
    plant_continuous: np.ndarray    # float32, (T, 2)
    zone_continuous: np.ndarray     # float32, (T, V, 2)

    # Outcomes: T steps
    reward: np.ndarray              # float32, (T,)
    comfort_loss: np.ndarray        # float32, (T,)
    energy_cost: np.ndarray         # float32, (T,)
    carbon_cost: np.ndarray         # float32, (T,)
    terminated: np.ndarray          # bool,    (T,)
    truncated: np.ndarray           # bool,    (T,)
    timestep: np.ndarray            # int32,   (T,)

    # Optional separate unperturbed teacher action (mandatory when is_exploratory=True)
    is_exploratory: bool = False
    teacher_ahu_discrete: np.ndarray | None = None      # int32,   (T, K)
    teacher_plant_discrete: np.ndarray | None = None    # int32,   (T,)
    teacher_ahu_continuous: np.ndarray | None = None    # float32, (T, K, 3)
    teacher_plant_continuous: np.ndarray | None = None  # float32, (T, 2)
    teacher_zone_continuous: np.ndarray | None = None   # float32, (T, V, 2)

    @property
    def num_transitions(self) -> int:
        return int(self.reward.shape[0])

    @property
    def num_ahus(self) -> int:
        return int(self.ahu_features.shape[1])

    @property
    def num_zones(self) -> int:
        return int(self.zone_features.shape[1])


def _check_array(
    arr: np.ndarray,
    *,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype,
    check_finite: bool = False,
) -> None:
    if not isinstance(arr, np.ndarray):
        raise DatasetSchemaError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.shape != expected_shape:
        raise DatasetSchemaError(f"{name} has shape {arr.shape}, expected {expected_shape}")
    if arr.dtype != expected_dtype:
        raise DatasetSchemaError(f"{name} has dtype {arr.dtype}, expected {expected_dtype}")
    if check_finite and not np.all(np.isfinite(arr)):
        raise DatasetSchemaError(f"{name} contains NaN or Inf values")


def _check_action_arrays(
    *,
    prefix: str,
    ahu_discrete: np.ndarray,
    plant_discrete: np.ndarray,
    ahu_continuous: np.ndarray,
    plant_continuous: np.ndarray,
    zone_continuous: np.ndarray,
    T: int,
    K: int,
    V: int,
) -> None:
    _check_array(ahu_discrete, name=f"{prefix}ahu_discrete", expected_shape=(T, K), expected_dtype=np.dtype(np.int32))
    _check_array(plant_discrete, name=f"{prefix}plant_discrete", expected_shape=(T,), expected_dtype=np.dtype(np.int32))
    _check_array(
        ahu_continuous,
        name=f"{prefix}ahu_continuous",
        expected_shape=(T, K, 3),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    _check_array(
        plant_continuous,
        name=f"{prefix}plant_continuous",
        expected_shape=(T, 2),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    _check_array(
        zone_continuous,
        name=f"{prefix}zone_continuous",
        expected_shape=(T, V, 2),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )

    if not np.all((ahu_discrete == 0) | (ahu_discrete == 1)):
        raise DatasetSchemaError(f"{prefix}ahu_discrete must contain only {{0, 1}}")
    if not np.all((plant_discrete == 0) | (plant_discrete == 1)):
        raise DatasetSchemaError(f"{prefix}plant_discrete must contain only {{0, 1}}")

    bound = 1.0 + ACTION_TOLERANCE
    for nm, arr in (
        (f"{prefix}ahu_continuous", ahu_continuous),
        (f"{prefix}plant_continuous", plant_continuous),
        (f"{prefix}zone_continuous", zone_continuous),
    ):
        if np.any(arr < -bound) or np.any(arr > bound):
            raise DatasetSchemaError(
                f"{nm} out of bounds [-1, 1] (min={float(np.min(arr)):.6f}, max={float(np.max(arr)):.6f})"
            )


def validate_episode_trajectory(
    traj: EpisodeTrajectory,
    *,
    check_prev_action_alignment: bool = True,
    reward_decomp_atol: float = 1e-4,
) -> None:
    """Strictly validate all tensor shapes, dtypes, bounds, alignment, and physics invariants."""
    if traj.reward.ndim != 1 or traj.reward.shape[0] <= 0:
        raise DatasetSchemaError(f"reward must be non-empty 1D array, got shape {traj.reward.shape}")

    T = int(traj.reward.shape[0])
    if traj.ahu_features.ndim != 3 or traj.zone_features.ndim != 3:
        raise DatasetSchemaError("ahu_features and zone_features must be 3D tensors.")
    K = int(traj.ahu_features.shape[1])
    V = int(traj.zone_features.shape[1])
    if K <= 0 or V <= 0:
        raise DatasetSchemaError(f"Building must have K>0 and V>0, got K={K}, V={V}")

    # 1. Observations: T + 1
    _check_array(
        traj.global_features,
        name="global_features",
        expected_shape=(T + 1, D_GLOBAL),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    _check_array(
        traj.plant_features,
        name="plant_features",
        expected_shape=(T + 1, D_PLANT),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    _check_array(
        traj.ahu_features,
        name="ahu_features",
        expected_shape=(T + 1, K, D_AHU),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    _check_array(
        traj.zone_features,
        name="zone_features",
        expected_shape=(T + 1, V, D_ZONE),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )

    # 2. Topology
    _check_array(traj.zone_to_ahu, name="zone_to_ahu", expected_shape=(V,), expected_dtype=np.dtype(np.int32))
    if np.any((traj.zone_to_ahu < 0) | (traj.zone_to_ahu >= K)):
        raise DatasetSchemaError(f"zone_to_ahu values out of [0, {K - 1}]")
    if traj.zone_edge_index.ndim != 2 or traj.zone_edge_index.shape[0] != 2:
        raise DatasetSchemaError(
            f"zone_edge_index must have shape (2, E), got {traj.zone_edge_index.shape}"
        )
    E = int(traj.zone_edge_index.shape[1])
    _check_array(
        traj.zone_edge_index, name="zone_edge_index", expected_shape=(2, E), expected_dtype=np.dtype(np.int32)
    )
    _check_array(
        traj.zone_edge_weight,
        name="zone_edge_weight",
        expected_shape=(E,),
        expected_dtype=np.dtype(np.float32),
        check_finite=True,
    )
    if E > 0 and np.any((traj.zone_edge_index < 0) | (traj.zone_edge_index >= V)):
        raise DatasetSchemaError(f"zone_edge_index contains indices outside [0, {V - 1}]")
    if len(traj.ahu_ids) != K or len(set(traj.ahu_ids)) != K:
        raise DatasetSchemaError(f"ahu_ids must contain {K} unique strings")
    if len(traj.zone_ids) != V or len(set(traj.zone_ids)) != V:
        raise DatasetSchemaError(f"zone_ids must contain {V} unique strings")

    # 3. Executed actions
    _check_action_arrays(
        prefix="",
        ahu_discrete=traj.ahu_discrete,
        plant_discrete=traj.plant_discrete,
        ahu_continuous=traj.ahu_continuous,
        plant_continuous=traj.plant_continuous,
        zone_continuous=traj.zone_continuous,
        T=T,
        K=K,
        V=V,
    )

    # 4. Separate teacher actions (required when exploratory)
    teacher_fields = (
        traj.teacher_ahu_discrete,
        traj.teacher_plant_discrete,
        traj.teacher_ahu_continuous,
        traj.teacher_plant_continuous,
        traj.teacher_zone_continuous,
    )
    any_teacher = any(x is not None for x in teacher_fields)
    all_teacher = all(x is not None for x in teacher_fields)
    if traj.is_exploratory and not all_teacher:
        raise DatasetSchemaError(
            "Exploratory trajectory must store all separate teacher_* action arrays "
            "so exploration actions are never mistaken for expert BC labels."
        )
    if any_teacher and not all_teacher:
        raise DatasetSchemaError("Partial teacher_* action arrays present; provide all 5 or none.")
    if all_teacher:
        _check_action_arrays(
            prefix="teacher_",
            ahu_discrete=traj.teacher_ahu_discrete,
            plant_discrete=traj.teacher_plant_discrete,
            ahu_continuous=traj.teacher_ahu_continuous,
            plant_continuous=traj.teacher_plant_continuous,
            zone_continuous=traj.teacher_zone_continuous,
            T=T,
            K=K,
            V=V,
        )

    # 5. Outcomes, reward decomposition, and terminal/truncation invariants
    for nm, arr in (
        ("reward", traj.reward),
        ("comfort_loss", traj.comfort_loss),
        ("energy_cost", traj.energy_cost),
        ("carbon_cost", traj.carbon_cost),
    ):
        _check_array(arr, name=nm, expected_shape=(T,), expected_dtype=np.dtype(np.float32), check_finite=True)

    _check_array(traj.terminated, name="terminated", expected_shape=(T,), expected_dtype=np.dtype(np.bool_))
    _check_array(traj.truncated, name="truncated", expected_shape=(T,), expected_dtype=np.dtype(np.bool_))
    _check_array(traj.timestep, name="timestep", expected_shape=(T,), expected_dtype=np.dtype(np.int32))

    expected_ts = np.arange(T, dtype=np.int32)
    if not np.array_equal(traj.timestep, expected_ts):
        raise DatasetSchemaError("timestep must be contiguous 0..T-1.")

    if np.any(traj.terminated):
        raise DatasetSchemaError(
            "HVAC control has no true absorbing terminal state; terminated must be False for all steps "
            "(use truncated for time-limit boundaries)."
        )
    if T > 1 and np.any(traj.truncated[:-1]):
        raise DatasetSchemaError("truncated may only be True on the final transition T-1.")

    total_cost = traj.comfort_loss + traj.energy_cost + traj.carbon_cost
    max_diff = float(np.max(np.abs(total_cost + traj.reward)))
    if max_diff > reward_decomp_atol:
        raise DatasetSchemaError(
            f"Reward decomposition mismatch: max |C+E+G - (-reward)| = {max_diff:.6e} > {reward_decomp_atol}"
        )

    # 6. Previous-action causal alignment check: o_0 has no prev_action; o_{t+1} carries executed a_t
    if check_prev_action_alignment:
        if float(traj.global_features[0, _IDX_HAS_PREV_ACTION]) != 0.0:
            raise DatasetSchemaError("o_0 must have has_prev_action == 0.0.")
        if not np.all(traj.global_features[1:, _IDX_HAS_PREV_ACTION] == 1.0):
            raise DatasetSchemaError("All o_{t+1} (t>=0) must have has_prev_action == 1.0.")
        if not np.allclose(
            traj.plant_features[1:, _IDX_PLANT_PREV_DISC],
            traj.plant_discrete.astype(np.float32),
            atol=1e-6,
        ):
            raise DatasetSchemaError("o_{t+1} plant_prev_discrete_cmd does not match executed plant_discrete[t].")
        if not np.allclose(
            traj.plant_features[1:, _IDX_PLANT_PREV_W : _IDX_PLANT_PREV_DP + 1],
            traj.plant_continuous,
            atol=1e-6,
        ):
            raise DatasetSchemaError("o_{t+1} plant_prev_continuous does not match executed plant_continuous[t].")
        if not np.allclose(
            traj.ahu_features[1:, :, _IDX_AHU_PREV_DISC],
            traj.ahu_discrete.astype(np.float32),
            atol=1e-6,
        ):
            raise DatasetSchemaError("o_{t+1} ahu_prev_discrete_cmd does not match executed ahu_discrete[t].")
        if not np.allclose(
            traj.ahu_features[1:, :, _IDX_AHU_PREV_TEMP : _IDX_AHU_PREV_TEMP + 3],
            traj.ahu_continuous,
            atol=1e-6,
        ):
            raise DatasetSchemaError("o_{t+1} ahu_prev_continuous does not match executed ahu_continuous[t].")
        if not np.allclose(
            traj.zone_features[1:, :, _IDX_ZONE_PREV_DAMP : _IDX_ZONE_PREV_DAMP + 2],
            traj.zone_continuous,
            atol=1e-6,
        ):
            raise DatasetSchemaError("o_{t+1} zone_prev_continuous does not match executed zone_continuous[t].")
