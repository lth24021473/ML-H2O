"""Dataset integrity validator and statistical analyzer for offline ML/RL datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.data.collector import assert_allowed_training_scenario, resolve_verified_teacher
from ml_rl.data.schema import (
    DATASET_KIND_EXPERT,
    DATASET_KIND_EXPLORATORY,
    REQUIRED_EPISODE_MANIFEST_FIELDS,
    TRAJECTORY_SCHEMA_VERSION,
    DatasetSchemaError,
    validate_episode_trajectory,
)
from ml_rl.data.storage import DatasetStorageError, compute_file_sha256, load_episode_npz
from ml_rl.envs.representation import GLOBAL_FEATURE_NAMES, feature_contract_sha256

_IDX_COMFORT_NOW = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
_IDX_OCC_PER_ZONE = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
_IDX_MAX_COLD_VIOL = GLOBAL_FEATURE_NAMES.index("max_zone_cold_violation_norm")
_IDX_MAX_HOT_VIOL = GLOBAL_FEATURE_NAMES.index("max_zone_hot_violation_norm")


class DatasetValidationError(ValueError):
    """Raised when an offline dataset fails integrity, schema, provenance, or leakage checks."""


def _cont_stats(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "boundary_frac": 0.0}
    return {
        "mean": round(float(np.mean(flat)), 6),
        "std": round(float(np.std(flat)), 6),
        "min": round(float(np.min(flat)), 6),
        "p05": round(float(np.percentile(flat, 5)), 6),
        "p50": round(float(np.percentile(flat, 50)), 6),
        "p95": round(float(np.percentile(flat, 95)), 6),
        "max": round(float(np.max(flat)), 6),
        "boundary_frac": round(float(np.mean(np.abs(flat) >= 0.98)), 6),
    }


def validate_and_summarize_dataset(
    dataset_dir: Path,
    *,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
    require_complete: bool = True,
    verify_live_teacher_hashes: bool = True,
) -> dict[str, Any]:
    """Validate every artifact, provenance field, leakage rule, and compute rich dataset statistics."""
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Dataset manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != TRAJECTORY_SCHEMA_VERSION:
        raise DatasetValidationError(
            f"Unsupported manifest schema_version={manifest.get('schema_version')}"
        )

    dataset_kind = manifest.get("dataset_kind")
    if dataset_kind not in {DATASET_KIND_EXPERT, DATASET_KIND_EXPLORATORY}:
        raise DatasetValidationError(f"Invalid dataset_kind={dataset_kind!r}")

    if require_complete and manifest.get("status") != "completed":
        raise DatasetValidationError(
            f"Dataset status is {manifest.get('status')!r}; expected 'completed'."
        )

    expected_eps = manifest.get("expected_episodes", [])
    episodes_map = manifest.get("episodes", {})
    if not expected_eps:
        raise DatasetValidationError("Manifest expected_episodes is empty.")

    expected_contract = manifest.get("feature_contract_sha256", feature_contract_sha256())

    # Duplicate detection (by episode_id and by canonical scenario tuple)
    seen_eids: set[str] = set()
    seen_tuples: set[tuple[Any, ...]] = set()

    # Streaming accumulators for statistics (never holding all trajectories simultaneously)
    total_transitions = 0
    total_ahu_samples = 0
    total_zone_samples = 0
    total_bytes = 0
    total_runtime_s = 0.0
    max_peak_ram_mb = 0.0

    ahu_on_count = 0
    ahu_total_count = 0
    plant_on_count = 0
    plant_total_count = 0

    comfort_mode_steps = 0
    occupied_steps = 0
    violation_steps = 0

    rewards_all: list[np.ndarray] = []
    comfort_all: list[np.ndarray] = []
    energy_all: list[np.ndarray] = []
    carbon_all: list[np.ndarray] = []

    ahu_temp_all: list[np.ndarray] = []
    ahu_press_all: list[np.ndarray] = []
    ahu_recirc_all: list[np.ndarray] = []
    plant_w_all: list[np.ndarray] = []
    plant_dp_all: list[np.ndarray] = []
    z_damp_all: list[np.ndarray] = []
    z_reheat_all: list[np.ndarray] = []

    by_climate: dict[str, int] = {}
    by_teacher: dict[str, int] = {}
    by_building: dict[str, dict[str, Any]] = {}
    per_episode_summaries: list[dict[str, Any]] = []

    for exp in expected_eps:
        eid = str(exp["episode_id"])
        if eid in seen_eids:
            raise DatasetValidationError(f"Duplicate episode_id {eid!r} in manifest.")
        seen_eids.add(eid)

        if eid not in episodes_map:
            if require_complete:
                raise DatasetValidationError(f"Missing episode record for {eid!r}.")
            continue

        rec = episodes_map[eid]
        missing_fields = REQUIRED_EPISODE_MANIFEST_FIELDS - set(rec.keys())
        if missing_fields:
            raise DatasetValidationError(
                f"Episode {eid!r} missing required manifest fields: {sorted(missing_fields)}"
            )
        if rec["status"] != "completed":
            if require_complete:
                raise DatasetValidationError(
                    f"Episode {eid!r} has status {rec['status']!r}, expected 'completed'."
                )
            continue

        canon_tuple = (
            rec["building"],
            rec["weather"],
            rec["teacher_policy_id"],
            int(rec["occupancy_seed"]),
            int(rec["random_seed"]),
            int(rec["episode_steps"]),
            json.dumps(rec["exploration_configuration"], sort_keys=True),
        )
        if canon_tuple in seen_tuples:
            raise DatasetValidationError(f"Duplicate episode parameters detected: {canon_tuple}")
        seen_tuples.add(canon_tuple)

        # Verify zero data leakage on every recorded episode
        assert_allowed_training_scenario(
            rec["building"],
            rec["weather"],
            splits_path=splits_path,
            repo_root=repo_root,
        )

        # Verify teacher provenance
        if verify_live_teacher_hashes:
            t_live = resolve_verified_teacher(rec["teacher_policy_id"], repo_root=repo_root)
            if rec["teacher_source_sha256"] != t_live["source_sha256"]:
                raise DatasetValidationError(
                    f"Episode {eid!r} teacher_source_sha256 mismatch with frozen teacher."
                )
            if rec["teacher_configuration_sha256"] != t_live["policy_config_sha256"]:
                raise DatasetValidationError(
                    f"Episode {eid!r} teacher_configuration_sha256 mismatch with frozen teacher."
                )

        # Verify artifact integrity, schema, bounds, alignment, and reward decomposition
        npz_path = root / str(rec["artifact_relpath"])
        try:
            traj = load_episode_npz(
                npz_path,
                expected_sha256=str(rec["trajectory_sha256"]),
                expected_contract_sha256=expected_contract,
                validate=True,
            )
            validate_episode_trajectory(traj)
        except (DatasetStorageError, DatasetSchemaError) as exc:
            raise DatasetValidationError(f"Episode {eid!r} validation failed: {exc}") from exc

        if traj.num_transitions != int(rec["episode_steps"]):
            raise DatasetValidationError(
                f"Episode {eid!r} step count mismatch: traj={traj.num_transitions} != manifest={rec['episode_steps']}"
            )
        if traj.num_ahus != int(rec["num_ahus"]) or traj.num_zones != int(rec["num_zones"]):
            raise DatasetValidationError(f"Episode {eid!r} K/V mismatch with manifest.")

        expected_exploratory = dataset_kind == DATASET_KIND_EXPLORATORY
        if traj.is_exploratory != expected_exploratory:
            raise DatasetValidationError(
                f"Episode {eid!r} is_exploratory={traj.is_exploratory} contradicts dataset_kind={dataset_kind!r}."
            )

        actual_size = int(npz_path.stat().st_size)
        if actual_size != int(rec["artifact_size_bytes"]):
            raise DatasetValidationError(
                f"Episode {eid!r} size mismatch: disk={actual_size} != manifest={rec['artifact_size_bytes']}"
            )

        # Accumulate statistics
        T = traj.num_transitions
        K = traj.num_ahus
        V = traj.num_zones
        total_transitions += T
        total_ahu_samples += T * K
        total_zone_samples += T * V
        total_bytes += actual_size
        total_runtime_s += float(rec["runtime_seconds"])
        if rec["peak_ram_mb"] is not None:
            max_peak_ram_mb = max(max_peak_ram_mb, float(rec["peak_ram_mb"]))

        ahu_on_count += int(np.sum(traj.ahu_discrete == 1))
        ahu_total_count += T * K
        plant_on_count += int(np.sum(traj.plant_discrete == 1))
        plant_total_count += T

        obs_t = traj.global_features[:-1]
        comfort_mode_steps += int(np.sum(obs_t[:, _IDX_COMFORT_NOW] > 0.5))
        occupied_steps += int(np.sum(obs_t[:, _IDX_OCC_PER_ZONE] > 1e-6))
        violation_steps += int(
            np.sum((obs_t[:, _IDX_MAX_COLD_VIOL] > 1e-6) | (obs_t[:, _IDX_MAX_HOT_VIOL] > 1e-6))
        )

        rewards_all.append(traj.reward)
        comfort_all.append(traj.comfort_loss)
        energy_all.append(traj.energy_cost)
        carbon_all.append(traj.carbon_cost)

        ahu_temp_all.append(traj.ahu_continuous[:, :, 0].ravel())
        ahu_press_all.append(traj.ahu_continuous[:, :, 1].ravel())
        ahu_recirc_all.append(traj.ahu_continuous[:, :, 2].ravel())
        plant_w_all.append(traj.plant_continuous[:, 0].ravel())
        plant_dp_all.append(traj.plant_continuous[:, 1].ravel())
        z_damp_all.append(traj.zone_continuous[:, :, 0].ravel())
        z_reheat_all.append(traj.zone_continuous[:, :, 1].ravel())

        climate = str(rec.get("climate") or "unspecified")
        by_climate[climate] = by_climate.get(climate, 0) + T
        tid = str(rec["teacher_policy_id"])
        by_teacher[tid] = by_teacher.get(tid, 0) + T

        b_entry = by_building.setdefault(
            rec["building"],
            {
                "num_ahus": K,
                "num_zones": V,
                "episodes": 0,
                "transitions": 0,
                "total_bytes": 0,
                "max_peak_ram_mb": 0.0,
            },
        )
        b_entry["episodes"] += 1
        b_entry["transitions"] += T
        b_entry["total_bytes"] += actual_size
        if rec["peak_ram_mb"] is not None:
            b_entry["max_peak_ram_mb"] = max(b_entry["max_peak_ram_mb"], float(rec["peak_ram_mb"]))

        per_episode_summaries.append(
            {
                "episode_id": eid,
                "building": rec["building"],
                "weather": rec["weather"],
                "climate": climate,
                "teacher_policy_id": tid,
                "num_ahus": K,
                "num_zones": V,
                "episode_steps": T,
                "mean_benchmark_score": round(float(-np.mean(traj.reward)), 8),
                "mean_comfort_loss": round(float(np.mean(traj.comfort_loss)), 8),
                "mean_energy_cost": round(float(np.mean(traj.energy_cost)), 8),
                "mean_carbon_cost": round(float(np.mean(traj.carbon_cost)), 8),
                "ahu_on_rate": round(float(np.mean(traj.ahu_discrete == 1)), 4),
                "plant_on_rate": round(float(np.mean(traj.plant_discrete == 1)), 4),
                "runtime_seconds": float(rec["runtime_seconds"]),
                "peak_ram_mb": rec["peak_ram_mb"],
                "artifact_size_bytes": actual_size,
                "trajectory_sha256": rec["trajectory_sha256"],
            }
        )

    if total_transitions == 0:
        raise DatasetValidationError("Dataset contains zero validated transitions.")

    rewards_cat = np.concatenate(rewards_all)
    comfort_cat = np.concatenate(comfort_all)
    energy_cat = np.concatenate(energy_all)
    carbon_cat = np.concatenate(carbon_all)

    return {
        "passed": True,
        "dataset_id": manifest["dataset_id"],
        "dataset_kind": dataset_kind,
        "schema_version": manifest["schema_version"],
        "manifest_sha256": compute_file_sha256(manifest_path),
        "feature_contract_sha256": expected_contract,
        "simulator_fingerprint": manifest.get("simulator_fingerprint"),
        "splits_manifest_sha256": manifest.get("splits_manifest_sha256"),
        "validated_episodes": len(per_episode_summaries),
        "total_transitions": total_transitions,
        "total_ahu_samples": total_ahu_samples,
        "total_zone_samples": total_zone_samples,
        "discrete_balance": {
            "ahu_on_rate": round(ahu_on_count / max(ahu_total_count, 1), 6),
            "ahu_off_rate": round(1.0 - ahu_on_count / max(ahu_total_count, 1), 6),
            "plant_on_rate": round(plant_on_count / max(plant_total_count, 1), 6),
            "plant_off_rate": round(1.0 - plant_on_count / max(plant_total_count, 1), 6),
        },
        "continuous_action_stats": {
            "ahu_supply_air_temp": _cont_stats(np.concatenate(ahu_temp_all)),
            "ahu_static_pressure": _cont_stats(np.concatenate(ahu_press_all)),
            "ahu_recirculation": _cont_stats(np.concatenate(ahu_recirc_all)),
            "plant_supply_water_temp": _cont_stats(np.concatenate(plant_w_all)),
            "plant_differential_pressure": _cont_stats(np.concatenate(plant_dp_all)),
            "zone_damper": _cont_stats(np.concatenate(z_damp_all)),
            "zone_reheat": _cont_stats(np.concatenate(z_reheat_all)),
        },
        "reward_and_cost_stats": {
            "mean_benchmark_score": round(float(-np.mean(rewards_cat)), 8),
            "mean_comfort_loss": round(float(np.mean(comfort_cat)), 8),
            "mean_energy_cost": round(float(np.mean(energy_cat)), 8),
            "mean_carbon_cost": round(float(np.mean(carbon_cat)), 8),
            "p95_comfort_loss": round(float(np.percentile(comfort_cat, 95)), 8),
            "comfort_violation_step_rate": round(violation_steps / total_transitions, 6),
        },
        "coverage": {
            "by_climate_transitions": by_climate,
            "by_teacher_transitions": by_teacher,
            "by_building": by_building,
            "comfort_mode_step_rate": round(comfort_mode_steps / total_transitions, 6),
            "occupied_step_rate": round(occupied_steps / total_transitions, 6),
        },
        "resources": {
            "total_artifact_bytes": total_bytes,
            "bytes_per_transition": round(total_bytes / total_transitions, 2),
            "total_runtime_seconds": round(total_runtime_s, 3),
            "transitions_per_second": round(total_transitions / max(total_runtime_s, 1e-6), 3),
            "max_peak_ram_mb": max_peak_ram_mb,
        },
        "episodes": per_episode_summaries,
    }
