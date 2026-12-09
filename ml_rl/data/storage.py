"""Zero-pickle, atomic, checksummed NPZ trajectory storage and dataset manifest manager."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl.data.schema import (
    REQUIRED_EPISODE_MANIFEST_FIELDS,
    TRAJECTORY_SCHEMA_VERSION,
    VALID_DATASET_KINDS,
    VALID_EPISODE_STATUSES,
    DatasetSchemaError,
    EpisodeTrajectory,
    validate_episode_trajectory,
)
from ml_rl.envs.representation import feature_contract_sha256
from ml_rl.experiments.logger import (
    canonical_config_sha256,
    compute_simulator_fingerprint,
    get_git_commit,
    utc_now_iso,
)


class DatasetStorageError(RuntimeError):
    """Raised on corrupt NPZ artifacts, checksum mismatch, overwrite, or resume incompatibility."""


def compute_file_sha256(path: Path) -> str:
    """Stream-compute SHA-256 hex digest for a binary artifact."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_episode_npz(
    path: Path,
    traj: EpisodeTrajectory,
    *,
    contract_sha256: str | None = None,
) -> tuple[str, int]:
    """Validate and atomically save an EpisodeTrajectory to compressed NPZ (zero pickle).

    Returns:
        ``(sha256_hex, size_bytes)`` of the final committed ``.npz`` file.
    """
    validate_episode_trajectory(traj)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    c_sha = contract_sha256 or feature_contract_sha256()
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(TRAJECTORY_SCHEMA_VERSION, dtype=np.int32),
        "feature_contract_sha256": np.asarray(c_sha, dtype="<U64"),
        "is_exploratory": np.asarray(bool(traj.is_exploratory), dtype=np.bool_),
        "global_features": traj.global_features,
        "plant_features": traj.plant_features,
        "ahu_features": traj.ahu_features,
        "zone_features": traj.zone_features,
        "zone_to_ahu": traj.zone_to_ahu,
        "zone_edge_index": traj.zone_edge_index,
        "zone_edge_weight": traj.zone_edge_weight,
        "ahu_ids": np.asarray(traj.ahu_ids, dtype="U"),
        "zone_ids": np.asarray(traj.zone_ids, dtype="U"),
        "ahu_discrete": traj.ahu_discrete,
        "plant_discrete": traj.plant_discrete,
        "ahu_continuous": traj.ahu_continuous,
        "plant_continuous": traj.plant_continuous,
        "zone_continuous": traj.zone_continuous,
        "reward": traj.reward,
        "comfort_loss": traj.comfort_loss,
        "energy_cost": traj.energy_cost,
        "carbon_cost": traj.carbon_cost,
        "terminated": traj.terminated,
        "truncated": traj.truncated,
        "timestep": traj.timestep,
    }
    if traj.teacher_ahu_discrete is not None:
        arrays["teacher_ahu_discrete"] = traj.teacher_ahu_discrete
        arrays["teacher_plant_discrete"] = traj.teacher_plant_discrete
        arrays["teacher_ahu_continuous"] = traj.teacher_ahu_continuous
        arrays["teacher_plant_continuous"] = traj.teacher_plant_continuous
        arrays["teacher_zone_continuous"] = traj.teacher_zone_continuous

    # Write into a sibling temporary file, flush, then atomically replace destination.
    # Note: np.savez_compressed appends '.npz' if given a str not ending in '.npz', so open a binary fh.
    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    digest = compute_file_sha256(dest)
    size_bytes = int(dest.stat().st_size)
    return digest, size_bytes


def load_episode_npz(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_contract_sha256: str | None = None,
    validate: bool = True,
) -> EpisodeTrajectory:
    """Load and verify an EpisodeTrajectory from compressed NPZ with ``allow_pickle=False``."""
    src = Path(path)
    if not src.is_file():
        raise DatasetStorageError(f"Episode NPZ artifact not found: {src}")

    if expected_sha256 is not None:
        actual_sha = compute_file_sha256(src)
        if actual_sha != expected_sha256:
            raise DatasetStorageError(
                f"Corrupted artifact {src}: SHA-256 mismatch "
                f"(expected={expected_sha256}, actual={actual_sha})"
            )

    try:
        with np.load(src, allow_pickle=False) as z:
            keys = set(z.files)
            required_meta = {"schema_version", "feature_contract_sha256", "is_exploratory"}
            if not required_meta <= keys:
                raise DatasetStorageError(
                    f"Artifact {src} missing metadata keys: {sorted(required_meta - keys)}"
                )
            schema_v = int(z["schema_version"].item())
            if schema_v != TRAJECTORY_SCHEMA_VERSION:
                raise DatasetStorageError(
                    f"Unsupported trajectory schema_version={schema_v} in {src} "
                    f"(expected {TRAJECTORY_SCHEMA_VERSION})"
                )
            stored_contract = str(z["feature_contract_sha256"].item())
            if expected_contract_sha256 is not None and stored_contract != expected_contract_sha256:
                raise DatasetStorageError(
                    f"Feature contract mismatch in {src}: "
                    f"stored={stored_contract} != expected={expected_contract_sha256}"
                )

            is_exploratory = bool(z["is_exploratory"].item())
            has_teacher = "teacher_ahu_discrete" in keys
            traj = EpisodeTrajectory(
                global_features=z["global_features"].copy(),
                plant_features=z["plant_features"].copy(),
                ahu_features=z["ahu_features"].copy(),
                zone_features=z["zone_features"].copy(),
                zone_to_ahu=z["zone_to_ahu"].copy(),
                zone_edge_index=z["zone_edge_index"].copy(),
                zone_edge_weight=z["zone_edge_weight"].copy(),
                ahu_ids=tuple(str(x) for x in z["ahu_ids"].tolist()),
                zone_ids=tuple(str(x) for x in z["zone_ids"].tolist()),
                ahu_discrete=z["ahu_discrete"].copy(),
                plant_discrete=z["plant_discrete"].copy(),
                ahu_continuous=z["ahu_continuous"].copy(),
                plant_continuous=z["plant_continuous"].copy(),
                zone_continuous=z["zone_continuous"].copy(),
                reward=z["reward"].copy(),
                comfort_loss=z["comfort_loss"].copy(),
                energy_cost=z["energy_cost"].copy(),
                carbon_cost=z["carbon_cost"].copy(),
                terminated=z["terminated"].copy(),
                truncated=z["truncated"].copy(),
                timestep=z["timestep"].copy(),
                is_exploratory=is_exploratory,
                teacher_ahu_discrete=z["teacher_ahu_discrete"].copy() if has_teacher else None,
                teacher_plant_discrete=z["teacher_plant_discrete"].copy() if has_teacher else None,
                teacher_ahu_continuous=z["teacher_ahu_continuous"].copy() if has_teacher else None,
                teacher_plant_continuous=z["teacher_plant_continuous"].copy() if has_teacher else None,
                teacher_zone_continuous=z["teacher_zone_continuous"].copy() if has_teacher else None,
            )
    except (DatasetStorageError, DatasetSchemaError):
        raise
    except Exception as exc:
        raise DatasetStorageError(f"Failed to read NPZ artifact {src}: {exc}") from exc

    if validate:
        validate_episode_trajectory(traj)
    return traj


class DatasetManifestStore:
    """Manages non-overwriting, strictly resumable dataset manifests and episode records."""

    def __init__(
        self,
        *,
        dataset_id: str,
        output_dir: Path,
        dataset_kind: str,
        split_name: str,
        splits_manifest_sha256: str,
        episode_steps: int,
        random_seed: int,
        occupancy_seed: int,
        expected_episodes: list[dict[str, Any]],
        teachers: dict[str, dict[str, Any]],
        collection_configuration: dict[str, Any],
        exploration_configuration: dict[str, Any],
        resume: bool = False,
        git_commit: str | None = None,
        simulator_fingerprint: str | None = None,
        contract_sha256: str | None = None,
    ) -> None:
        if not dataset_id or not dataset_id.strip():
            raise DatasetStorageError("dataset_id must be non-empty.")
        if dataset_kind not in VALID_DATASET_KINDS:
            raise DatasetStorageError(
                f"Invalid dataset_kind {dataset_kind!r}; expected one of {sorted(VALID_DATASET_KINDS)}"
            )
        if episode_steps <= 0:
            raise DatasetStorageError(f"episode_steps must be positive, got {episode_steps}")
        if not expected_episodes:
            raise DatasetStorageError("expected_episodes must be non-empty.")
        ep_ids = [e["episode_id"] for e in expected_episodes]
        if len(ep_ids) != len(set(ep_ids)):
            raise DatasetStorageError("Duplicate episode_id detected in expected_episodes.")

        self.dataset_id = dataset_id
        self.output_dir = Path(output_dir)
        self.episodes_dir = self.output_dir / "episodes"
        self.records_dir = self.output_dir / "records"
        self.manifest_path = self.output_dir / "manifest.json"

        self.dataset_kind = dataset_kind
        self.split_name = split_name
        self.splits_manifest_sha256 = splits_manifest_sha256
        self.episode_steps = int(episode_steps)
        self.random_seed = int(random_seed)
        self.occupancy_seed = int(occupancy_seed)
        self.expected_episodes = [dict(e) for e in expected_episodes]
        self.teachers = {k: dict(v) for k, v in teachers.items()}
        self.collection_configuration = dict(collection_configuration)
        self.exploration_configuration = dict(exploration_configuration)
        self.git_commit = git_commit or get_git_commit()
        self.simulator_fingerprint = simulator_fingerprint or compute_simulator_fingerprint()
        self.feature_contract_sha256 = contract_sha256 or feature_contract_sha256()

        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not resume:
                raise DatasetStorageError(
                    f"Refusing to overwrite existing dataset at {self.output_dir}. "
                    "Pass resume=True to continue an interrupted collection, or choose a new dataset_id."
                )
            self._validate_resume_compatibility(existing)
            self.manifest = existing
            if existing.get("status") != "completed":
                self.manifest["resumed_utc"] = utc_now_iso()
                self.manifest["status"] = "running"
                _atomic_write_json(self.manifest_path, self.manifest)
        else:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.episodes_dir.mkdir(parents=True, exist_ok=True)
            self.records_dir.mkdir(parents=True, exist_ok=True)
            self.manifest = {
                "schema_version": TRAJECTORY_SCHEMA_VERSION,
                "dataset_id": self.dataset_id,
                "dataset_kind": self.dataset_kind,
                "created_utc": utc_now_iso(),
                "git_commit": self.git_commit,
                "simulator_fingerprint": self.simulator_fingerprint,
                "splits_manifest_sha256": self.splits_manifest_sha256,
                "feature_contract_sha256": self.feature_contract_sha256,
                "split": self.split_name,
                "episode_steps": self.episode_steps,
                "random_seed": self.random_seed,
                "occupancy_seed": self.occupancy_seed,
                "teachers": self.teachers,
                "collection_configuration": self.collection_configuration,
                "exploration_configuration": self.exploration_configuration,
                "expected_episodes": self.expected_episodes,
                "episodes": {},
                "status": "running",
            }
            _atomic_write_json(self.manifest_path, self.manifest)

    def _validate_resume_compatibility(self, existing: dict[str, Any]) -> None:
        semantic_checks = {
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "dataset_kind": self.dataset_kind,
            "split": self.split_name,
            "simulator_fingerprint": self.simulator_fingerprint,
            "splits_manifest_sha256": self.splits_manifest_sha256,
            "feature_contract_sha256": self.feature_contract_sha256,
            "episode_steps": self.episode_steps,
            "random_seed": self.random_seed,
            "occupancy_seed": self.occupancy_seed,
            "expected_episodes": self.expected_episodes,
            "exploration_configuration": self.exploration_configuration,
        }
        for key, expected_val in semantic_checks.items():
            if existing.get(key) != expected_val:
                raise DatasetStorageError(
                    f"Cannot resume dataset {self.dataset_id!r}: semantic mismatch on {key!r} "
                    f"(existing={existing.get(key)!r}, requested={expected_val!r})"
                )

        # Exclude purely operational RAM override from collection_configuration check
        def _sem(cfg: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in cfg.items() if k not in {"min_available_ram_mb"}}

        if _sem(existing.get("collection_configuration", {})) != _sem(self.collection_configuration):
            raise DatasetStorageError(
                f"Cannot resume dataset {self.dataset_id!r}: collection_configuration changed."
            )

        prev_teachers = existing.get("teachers", {})
        for tid, tinfo in self.teachers.items():
            if tid not in prev_teachers:
                raise DatasetStorageError(
                    f"Cannot resume dataset {self.dataset_id!r}: teacher {tid!r} not in original manifest."
                )
            pt = prev_teachers[tid]
            if pt.get("source_sha256") != tinfo.get("source_sha256"):
                raise DatasetStorageError(
                    f"Cannot resume dataset {self.dataset_id!r}: teacher {tid!r} source SHA-256 changed."
                )
            prev_cfg_sha = pt.get(
                "policy_config_sha256", canonical_config_sha256(pt.get("policy_config", {}))
            )
            curr_cfg_sha = tinfo.get(
                "policy_config_sha256", canonical_config_sha256(tinfo.get("policy_config", {}))
            )
            if prev_cfg_sha != curr_cfg_sha:
                raise DatasetStorageError(
                    f"Cannot resume dataset {self.dataset_id!r}: teacher {tid!r} configuration changed."
                )

    def episode_npz_path(self, episode_id: str) -> Path:
        return self.episodes_dir / f"{episode_id}.npz"

    def episode_record_path(self, episode_id: str) -> Path:
        return self.records_dir / f"{episode_id}.json"

    def load_verified_completed_record(self, episode_id: str) -> dict[str, Any] | None:
        """Return existing completed episode record ONLY if its provenance & NPZ SHA-256 verify."""
        rec_path = self.episode_record_path(episode_id)
        if not rec_path.is_file():
            return None
        record = json.loads(rec_path.read_text(encoding="utf-8"))
        if record.get("status") != "completed":
            return None
        expected = next((ep for ep in self.expected_episodes if ep["episode_id"] == episode_id), None)
        if expected is None or any(record.get(key) != value for key, value in expected.items()):
            raise DatasetStorageError(f"Completed episode {episode_id!r} does not match the plan.")

        tid = record.get("teacher_policy_id")
        if tid not in self.teachers:
            return None
        tinfo = self.teachers[tid]

        if (
            record.get("dataset_id") != self.dataset_id
            or record.get("dataset_kind") != self.dataset_kind
            or record.get("episode_steps") != self.episode_steps
            or record.get("simulator_fingerprint") != self.simulator_fingerprint
            or record.get("splits_manifest_sha256") != self.splits_manifest_sha256
            or record.get("feature_contract_sha256") != self.feature_contract_sha256
            or record.get("teacher_source_sha256") != tinfo["source_sha256"]
            or record.get("teacher_configuration_sha256") != tinfo["policy_config_sha256"]
            or record.get("exploration_configuration") != self.exploration_configuration
        ):
            return None

        npz_path = self.episode_npz_path(episode_id)
        if record.get("artifact_relpath") != npz_path.relative_to(self.output_dir).as_posix():
            raise DatasetStorageError(f"Unexpected artifact path for episode {episode_id!r}.")
        if not npz_path.is_file():
            raise DatasetStorageError(
                f"Episode {episode_id!r} marked completed in record, but artifact missing: {npz_path}"
            )
        actual_sha = compute_file_sha256(npz_path)
        if actual_sha != record.get("trajectory_sha256"):
            raise DatasetStorageError(
                f"Episode {episode_id!r} artifact corrupted: SHA-256 mismatch "
                f"(manifest={record.get('trajectory_sha256')}, disk={actual_sha})"
            )
        return record

    def record_episode(self, record: dict[str, Any]) -> Path:
        """Validate schema and atomically persist an episode manifest record."""
        missing = REQUIRED_EPISODE_MANIFEST_FIELDS - set(record.keys())
        if missing:
            raise DatasetStorageError(f"Episode manifest missing required fields: {sorted(missing)}")
        if record["status"] not in VALID_EPISODE_STATUSES:
            raise DatasetStorageError(f"Invalid episode status {record['status']!r}")

        episode_id = str(record["episode_id"])
        if record["status"] == "completed":
            npz_path = self.output_dir / str(record["artifact_relpath"])
            if not npz_path.is_file():
                raise DatasetStorageError(
                    f"Cannot mark episode {episode_id!r} completed before artifact exists at {npz_path}"
                )
            if compute_file_sha256(npz_path) != record["trajectory_sha256"]:
                raise DatasetStorageError(
                    f"Cannot mark episode {episode_id!r} completed: SHA-256 does not match disk file."
                )

        enriched = {**record, "logged_utc": utc_now_iso()}
        rec_path = self.episode_record_path(episode_id)
        _atomic_write_json(rec_path, enriched)
        self.manifest.setdefault("episodes", {})[episode_id] = enriched
        self.manifest["updated_utc"] = enriched["logged_utc"]
        _atomic_write_json(self.manifest_path, self.manifest)
        return rec_path

    def finalize(self, *, status: str) -> dict[str, Any]:
        """Finalize dataset manifest status based on actual completed episodes."""
        if status not in VALID_EPISODE_STATUSES:
            raise DatasetStorageError(f"Invalid final status {status!r}")
        expected_ids = [e["episode_id"] for e in self.expected_episodes]
        completed_ids = [
            eid
            for eid in expected_ids
            if self.manifest.get("episodes", {}).get(eid, {}).get("status") == "completed"
        ]
        missing_ids = [eid for eid in expected_ids if eid not in set(completed_ids)]
        all_complete = len(missing_ids) == 0
        effective_status = status
        if status == "completed" and not all_complete:
            effective_status = "interrupted"
        if effective_status == "completed" and self.manifest.get("status") == "completed":
            return self.manifest

        self.manifest["completed_episodes"] = len(completed_ids)
        self.manifest["expected_episode_count"] = len(expected_ids)
        self.manifest["missing_episodes"] = missing_ids
        self.manifest["all_episodes_complete"] = all_complete
        self.manifest["status"] = effective_status
        self.manifest["updated_utc"] = utc_now_iso()
        _atomic_write_json(self.manifest_path, self.manifest)
        return self.manifest
