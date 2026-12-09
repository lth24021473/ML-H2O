"""Dataset integrity validator and statistical analyzer for offline ML/RL datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.data.collector import (
    assert_allowed_training_scenario,
    make_episode_id,
    official_expert_plan,
    resolve_verified_teacher,
)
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
from ml_rl.eval.splits import splits_manifest_sha256
from ml_rl.experiments.logger import canonical_config_sha256, compute_simulator_fingerprint

_IDX_COMFORT_NOW = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
_IDX_OCC_PER_ZONE = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
_IDX_MAX_COLD_VIOL = GLOBAL_FEATURE_NAMES.index("max_zone_cold_violation_norm")
_IDX_MAX_HOT_VIOL = GLOBAL_FEATURE_NAMES.index("max_zone_hot_violation_norm")
_IDX_DOW_SIN = GLOBAL_FEATURE_NAMES.index("dow_sin_1")
_IDX_DOW_COS = GLOBAL_FEATURE_NAMES.index("dow_cos_1")


class DatasetValidationError(ValueError):
    """Raised when an offline dataset fails integrity, schema, provenance, or leakage checks."""


class _ActionStats:
    """Exact moments and bounded-memory quantiles for normalized commands."""

    def __init__(self) -> None:
        self.edges = np.linspace(-1.00001, 1.00001, 2001)
        self.histogram = np.zeros(len(self.edges) - 1, dtype=np.int64)
        self.count = self.boundary = 0
        self.total = self.squared = 0.0
        self.minimum, self.maximum = float("inf"), float("-inf")

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return
        self.count += values.size
        self.boundary += np.count_nonzero(np.abs(values) >= 0.98)
        self.total += float(values.sum())
        self.squared += float(np.square(values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        self.histogram += np.histogram(values.clip(self.edges[0], self.edges[-1]), bins=self.edges)[0]

    def summarize(self) -> dict[str, float]:
        if self.count == 0:
            return {"count": 0}
        cumulative = self.histogram.cumsum()
        mean = self.total / self.count
        result = {
            "count": int(self.count),
            "mean": mean,
            "std": max(0.0, self.squared / self.count - mean ** 2) ** 0.5,
            "min": self.minimum,
            "max": self.maximum,
            "boundary_frac": self.boundary / self.count,
        }
        for pct in (5, 50, 95):
            index = np.searchsorted(cumulative, 1 + (self.count - 1) * pct / 100)
            midpoint = (self.edges[index] + self.edges[index + 1]) / 2
            result[f"p{pct:02d}"] = float(np.clip(midpoint, self.minimum, self.maximum))
        return {key: round(value, 6) for key, value in result.items()}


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

    action_names = (
        "ahu_supply_air_temp", "ahu_static_pressure", "ahu_recirculation",
        "plant_supply_water_temp", "plant_differential_pressure", "zone_damper", "zone_reheat",
    )
    action_stats = {name: _ActionStats() for name in action_names}
    active_action_stats = {name: _ActionStats() for name in action_names}
    operating_counts: dict[str, int] = {}
    reward_max_error = 0.0
    weekdays = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
    weekly_coverage = {day: {"steps": 0, "comfort_steps": 0, "occupied_steps": 0} for day in weekdays}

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

        for key in exp:
            if rec.get(key) != exp[key]:
                raise DatasetValidationError(f"Episode {eid!r} differs from its plan on {key!r}.")
        for key in ("dataset_id", "dataset_kind", "episode_steps", "simulator_fingerprint",
                    "splits_manifest_sha256", "feature_contract_sha256", "exploration_configuration"):
            if rec.get(key) != manifest.get(key):
                raise DatasetValidationError(f"Episode {eid!r} differs from the manifest on {key!r}.")
        if rec["artifact_relpath"] != f"episodes/{eid}.npz":
            raise DatasetValidationError(f"Unexpected artifact path for episode {eid!r}.")
        if canonical_config_sha256(rec["teacher_configuration"]) != rec["teacher_configuration_sha256"]:
            raise DatasetValidationError(f"Episode {eid!r} teacher configuration checksum mismatch.")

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
        dow = np.rint(np.arctan2(obs_t[:, _IDX_DOW_SIN], obs_t[:, _IDX_DOW_COS]) * 7 / (2 * np.pi)).astype(int) % 7
        for day_num, day in enumerate(weekdays):
            mask = dow == day_num
            weekly_coverage[day]["steps"] += int(np.count_nonzero(mask))
            weekly_coverage[day]["comfort_steps"] += int(np.count_nonzero(mask & (obs_t[:, _IDX_COMFORT_NOW] > 0.5)))
            weekly_coverage[day]["occupied_steps"] += int(np.count_nonzero(mask & (obs_t[:, _IDX_OCC_PER_ZONE] > 0.0)))
        comfort_mode_steps += int(np.sum(obs_t[:, _IDX_COMFORT_NOW] > 0.5))
        occupied_steps += int(np.sum(obs_t[:, _IDX_OCC_PER_ZONE] > 1e-6))
        violation_steps += int(
            np.sum((obs_t[:, _IDX_MAX_COLD_VIOL] > 1e-6) | (obs_t[:, _IDX_MAX_HOT_VIOL] > 1e-6))
        )

        rewards_all.append(traj.reward)
        comfort_all.append(traj.comfort_loss)
        energy_all.append(traj.energy_cost)
        carbon_all.append(traj.carbon_cost)

        ahu_on = traj.ahu_discrete == 1
        plant_on = traj.plant_discrete == 1
        zone_on = ahu_on[:, traj.zone_to_ahu]
        values = (
            *(traj.ahu_continuous[:, :, i] for i in range(3)),
            *(traj.plant_continuous[:, i] for i in range(2)),
            traj.zone_continuous[:, :, 0], traj.zone_continuous[:, :, 1],
        )
        masks = (ahu_on, ahu_on, ahu_on, plant_on, plant_on, zone_on, zone_on & plant_on[:, None])
        for name, vals, active in zip(action_names, values, masks):
            action_stats[name].add(vals)
            active_action_stats[name].add(vals[active])
        reward_max_error = max(reward_max_error, float(np.max(np.abs(
            traj.reward + (traj.comfort_loss + traj.energy_cost + traj.carbon_cost)
        ))))
        equipment = rec.get("equipment_energy_audit", {})
        # Earlier records counted only positive signed cooling power. Keep
        # their verified transitions and treat cooling telemetry as unavailable.
        valid_equipment = {}
        if "heating_steps" in equipment:
            valid_equipment["heating_steps"] = equipment["heating_steps"]
        if "mechanical_cooling_audited_steps" in equipment:
            valid_equipment["mechanical_cooling_audited_steps"] = equipment["mechanical_cooling_audited_steps"]
            valid_equipment["mechanical_cooling_steps"] = equipment["mechanical_cooling_steps"]
        operation = {
            "occupied_steps": int(np.count_nonzero(obs_t[:, _IDX_OCC_PER_ZONE] > 0.0)),
            "comfort_mode_steps": int(np.count_nonzero(obs_t[:, _IDX_COMFORT_NOW] > 0.5)),
            "ahu_starts": int(np.count_nonzero(~ahu_on[:-1] & ahu_on[1:])),
            "ahu_stops": int(np.count_nonzero(ahu_on[:-1] & ~ahu_on[1:])),
            "plant_starts": int(np.count_nonzero(~plant_on[:-1] & plant_on[1:])),
            "plant_stops": int(np.count_nonzero(plant_on[:-1] & ~plant_on[1:])),
            **valid_equipment,
        }
        for name, count in operation.items():
            operating_counts[name] = operating_counts.get(name, 0) + count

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
                "operating_counts": operation,
            }
        )
        del traj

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
        "continuous_action_stats": {name: stats.summarize() for name, stats in action_stats.items()},
        "active_continuous_action_stats": {name: stats.summarize() for name, stats in active_action_stats.items()},
        "action_percentiles_histogram_bin_width": 0.00100001,
        "reward_and_cost_stats": {
            "mean_benchmark_score": round(float(-np.mean(rewards_cat)), 8),
            "mean_comfort_loss": round(float(np.mean(comfort_cat)), 8),
            "mean_energy_cost": round(float(np.mean(energy_cat)), 8),
            "mean_carbon_cost": round(float(np.mean(carbon_cat)), 8),
            "p95_comfort_loss": round(float(np.percentile(comfort_cat, 95)), 8),
            "comfort_violation_step_rate": round(violation_steps / total_transitions, 6),
            "max_reward_decomposition_error": reward_max_error,
        },
        "coverage": {
            "by_climate_transitions": by_climate,
            "by_teacher_transitions": by_teacher,
            "by_building": by_building,
            "comfort_mode_step_rate": round(comfort_mode_steps / total_transitions, 6),
            "occupied_step_rate": round(occupied_steps / total_transitions, 6),
            "operating_counts": operating_counts,
            "by_observed_weekday": weekly_coverage,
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


def validate_official_expert_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Verify Task 1.1's fixed protocol, provenance, and observed operating coverage."""
    spec, plan = official_expert_plan()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        **{key: spec[key] for key in ("dataset_id", "episode_steps", "random_seed", "occupancy_seed", "split")},
        "dataset_kind": DATASET_KIND_EXPERT,
        "splits_manifest_sha256": splits_manifest_sha256(),
        "simulator_fingerprint": compute_simulator_fingerprint(),
        "feature_contract_sha256": feature_contract_sha256(),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise DatasetValidationError(f"Official preset has incorrect {key!r}.")
    if manifest["collection_configuration"]["workers"] != spec["workers"] or manifest["exploration_configuration"]["enabled"]:
        raise DatasetValidationError("Official preset requires one worker and exploration disabled.")
    by_id = manifest["episodes"]
    episode_plan = manifest["expected_episodes"]
    if (
        len(episode_plan) != spec["expected_episodes"]
        or len(by_id) != len(episode_plan)
        or set(by_id) != {row["episode_id"] for row in episode_plan}
        or {(row["building"], row["weather"], row["climate"]) for row in episode_plan}
        != {(row["building"], row["weather"], row["climate"]) for row in plan}
    ):
        raise DatasetValidationError("Official dataset must contain exactly the complete training_set plan.")
    for row in episode_plan:
        if (row["teacher_policy_id"], row["occupancy_seed"], row["random_seed"], row["split"]) != (
            spec["teacher"], spec["occupancy_seed"], spec["random_seed"], spec["split"]
        ):
            raise DatasetValidationError(f"Incorrect teacher, split or seeds in {row['episode_id']}.")
        if row["episode_id"] != make_episode_id(
            building=row["building"], weather=row["weather"],
            teacher_policy_id=spec["teacher"], occupancy_seed=spec["occupancy_seed"],
            random_seed=spec["random_seed"], dataset_kind=DATASET_KIND_EXPERT,
        ):
            raise DatasetValidationError("Official episode ID does not match its provenance.")
        audit = by_id[row["episode_id"]].get("equipment_energy_audit", {})
        if any(type(audit.get(key)) is not int or not 0 <= audit[key] <= spec["episode_steps"]
               for key in ("heating_steps", "mechanical_cooling_steps")):
            raise DatasetValidationError(f"Missing or invalid equipment counts in {row['episode_id']}.")
        if "mechanical_cooling_audited_steps" in audit and audit["mechanical_cooling_audited_steps"] != spec["episode_steps"]:
            raise DatasetValidationError(f"Invalid cooling audit denominator in {row['episode_id']}.")
    report = validate_and_summarize_dataset(dataset_dir)
    total_steps = spec["expected_episodes"] * spec["episode_steps"]
    if report["total_transitions"] != total_steps:
        raise DatasetValidationError(f"Expected {total_steps} validated transitions.")
    op = report["coverage"]["operating_counts"]
    rates = report["discrete_balance"]
    # Require representation of both classes without imposing any target class balance.
    if not (
        0 < op["occupied_steps"] < total_steps and 0 < op["comfort_mode_steps"] < total_steps
        and all(0 < value < 1 for value in rates.values())
        and all(op.get(key, 0) > 0 for key in (
            "heating_steps", "mechanical_cooling_steps", "ahu_starts", "ahu_stops",
            "plant_starts", "plant_stops",
        ))
    ):
        raise DatasetValidationError(f"Missing operating regimes in official collection: {op}")
    report["protocol"] = {**spec, "exploration_enabled": False, "scenario_source": "ml_rl/configs/splits.yaml"}
    report["provenance"] = {
        "collection_git_commit": manifest["git_commit"],
        "episode_git_commits": sorted({row["git_commit"] for row in by_id.values()}),
        "teacher": manifest["teachers"][spec["teacher"]],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--official-expert", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    validate = validate_official_expert_dataset if args.official_expert else validate_and_summarize_dataset
    report = validate(args.dataset_dir)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PASS: {report['validated_episodes']} episodes, {report['total_transitions']} transitions")


if __name__ == "__main__":
    main()
