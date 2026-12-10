"""Grouped building/episode splits and training-subset-only statistics for BC training."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl.data.dataset import OfflineTrajectoryDataset
from ml_rl.data.storage import compute_file_sha256
from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE
from ml_rl.experiments.logger import utc_now_iso

SPLIT_SCHEMA_VERSION = 1
DEFAULT_INTERNAL_VAL_BUILDING = "building_train_4"


class TrainingSplitError(ValueError):
    """Raised when an internal training/validation split leaks buildings or episodes."""


def _canonical_sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class _StreamingMoments:
    """Exact Welford/sum-of-squares streaming moments per feature channel."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.count = 0
        self.sum = np.zeros(self.dim, dtype=np.float64)
        self.sum_sq = np.zeros(self.dim, dtype=np.float64)

    def add(self, arr: np.ndarray) -> None:
        flat = np.asarray(arr, dtype=np.float64).reshape(-1, self.dim)
        if flat.shape[0] == 0:
            return
        self.count += int(flat.shape[0])
        self.sum += np.sum(flat, axis=0)
        self.sum_sq += np.sum(flat * flat, axis=0)

    def summarize(self) -> dict[str, Any]:
        if self.count == 0:
            return {
                "count": 0,
                "mean": [0.0] * self.dim,
                "std": [1.0] * self.dim,
            }
        mean = self.sum / self.count
        var = np.maximum(self.sum_sq / self.count - mean * mean, 0.0)
        std = np.sqrt(var)
        return {
            "count": int(self.count),
            "mean": [round(float(x), 6) for x in mean.tolist()],
            "std": [round(float(x), 6) for x in std.tolist()],
        }


def compute_training_subset_statistics(
    dataset_dir: Path,
    train_episode_ids: list[str],
    *,
    pos_weight_cap: float = 20.0,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Stream ONLY the training subset episodes to compute feature stats & class weights.

    Strictly never touches internal_val, fast_dev, validation_set, dev_ood, or strict_final_ood.
    """
    if not train_episode_ids:
        raise TrainingSplitError("train_episode_ids must be non-empty.")

    ds = OfflineTrajectoryDataset(
        dataset_dir,
        episode_ids=train_episode_ids,
        verify_sha256=verify_sha256,
    )

    m_global = _StreamingMoments(D_GLOBAL)
    m_plant = _StreamingMoments(D_PLANT)
    m_ahu = _StreamingMoments(D_AHU)
    m_zone = _StreamingMoments(D_ZONE)

    total_transitions = 0
    plant_on = 0
    plant_total = 0
    ahu_on = 0
    ahu_total = 0
    zone_damper_active = 0
    zone_reheat_active = 0
    zone_total = 0

    for _, traj in ds.iter_episodes(shuffle=False):
        T = traj.num_transitions
        K = traj.num_ahus
        V = traj.num_zones

        # Use ONLY o_t (0..T-1), strictly matching model inputs during BC training
        m_global.add(traj.global_features[:-1])
        m_plant.add(traj.plant_features[:-1])
        m_ahu.add(traj.ahu_features[:-1])
        m_zone.add(traj.zone_features[:-1])

        total_transitions += T
        plant_on += int(np.sum(traj.plant_discrete == 1))
        plant_total += T
        ahu_on += int(np.sum(traj.ahu_discrete == 1))
        ahu_total += T * K

        z_ahu_on = traj.ahu_discrete[:, traj.zone_to_ahu] == 1  # (T, V)
        p_on = (traj.plant_discrete == 1)[:, None]  # (T, 1)
        zone_damper_active += int(np.sum(z_ahu_on))
        zone_reheat_active += int(np.sum(z_ahu_on & p_on))
        zone_total += T * V

    plant_off = plant_total - plant_on
    ahu_off = ahu_total - ahu_on

    raw_plant_pw = plant_off / max(plant_on, 1)
    raw_ahu_pw = ahu_off / max(ahu_on, 1)

    return {
        "computed_strictly_on_train_episodes": len(train_episode_ids),
        "train_transitions": total_transitions,
        "train_ahu_samples": ahu_total,
        "train_zone_samples": zone_total,
        "discrete_class_balance": {
            "plant": {
                "on_count": plant_on,
                "off_count": plant_off,
                "on_rate": round(plant_on / max(plant_total, 1), 6),
                "pos_weight_raw": round(float(raw_plant_pw), 6),
                "pos_weight_capped": round(float(min(raw_plant_pw, pos_weight_cap)), 6),
            },
            "ahu": {
                "on_count": ahu_on,
                "off_count": ahu_off,
                "on_rate": round(ahu_on / max(ahu_total, 1), 6),
                "pos_weight_raw": round(float(raw_ahu_pw), 6),
                "pos_weight_capped": round(float(min(raw_ahu_pw, pos_weight_cap)), 6),
            },
        },
        "continuous_activity_rates": {
            "plant_active_rate": round(plant_on / max(plant_total, 1), 6),
            "ahu_active_rate": round(ahu_on / max(ahu_total, 1), 6),
            "zone_damper_active_rate": round(zone_damper_active / max(zone_total, 1), 6),
            "zone_reheat_active_rate": round(zone_reheat_active / max(zone_total, 1), 6),
        },
        "feature_moments": {
            "global": m_global.summarize(),
            "plant": m_plant.summarize(),
            "ahu": m_ahu.summarize(),
            "zone": m_zone.summarize(),
        },
    }


def build_grouped_bc_split_manifest(
    dataset_dir: Path,
    *,
    val_building: str = DEFAULT_INTERNAL_VAL_BUILDING,
    split_seed: int = 42,
    pos_weight_cap: float = 20.0,
    verify_sha256: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Create a strictly grouped-by-building internal train/val split manifest + LOBO folds.

    Guarantees:
    - Zero shared buildings or episodes between ``train`` and ``internal_val``.
    - No random transition-level splitting (prevents temporal autocorrelation leakage).
    - Feature stats & discrete class weights computed strictly on ``train`` subset only.
    - Explicitly distinguishes ``internal_val`` (imitation diagnostics on a held-out training
      building) from ``fast_dev`` / ``validation_set`` (closed-loop evaluation on b7, b8).
    """
    ds_dir = Path(dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    ds = OfflineTrajectoryDataset(ds_dir, verify_sha256=verify_sha256)
    if len(ds) == 0:
        raise TrainingSplitError(f"Dataset {ds_dir} has zero completed episodes.")

    by_building: dict[str, list[dict[str, Any]]] = {}
    for rec in ds.episode_records:
        by_building.setdefault(str(rec["building"]), []).append(rec)

    buildings = sorted(by_building.keys())
    if len(buildings) < 2:
        raise TrainingSplitError(
            f"Grouped building split requires >= 2 buildings, found {buildings}"
        )
    if val_building not in by_building:
        raise TrainingSplitError(
            f"Requested val_building={val_building!r} not present in dataset buildings {buildings}"
        )

    def _make_fold(heldout_b: str) -> dict[str, Any]:
        train_recs = [r for b in buildings if b != heldout_b for r in by_building[b]]
        val_recs = list(by_building[heldout_b])
        train_b = sorted({str(r["building"]) for r in train_recs})
        val_b = sorted({str(r["building"]) for r in val_recs})
        if set(train_b) & set(val_b):
            raise TrainingSplitError("Building overlap between train and internal_val.")
        train_eids = [str(r["episode_id"]) for r in train_recs]
        val_eids = [str(r["episode_id"]) for r in val_recs]
        if set(train_eids) & set(val_eids):
            raise TrainingSplitError("Episode overlap between train and internal_val.")
        return {
            "val_building": heldout_b,
            "train_buildings": train_b,
            "val_buildings": val_b,
            "train_episode_ids": train_eids,
            "val_episode_ids": val_eids,
            "train_episodes": len(train_eids),
            "val_episodes": len(val_eids),
            "train_transitions": sum(int(r["episode_steps"]) for r in train_recs),
            "val_transitions": sum(int(r["episode_steps"]) for r in val_recs),
            "train_climates": sorted({str(r.get("climate") or "unspecified") for r in train_recs}),
            "val_climates": sorted({str(r.get("climate") or "unspecified") for r in val_recs}),
        }

    primary_split = _make_fold(val_building)
    lobo_folds = {f"lobo_{b}": _make_fold(b) for b in buildings}

    # Compute normalization moments & class weights STRICTLY on primary train subset
    train_stats = compute_training_subset_statistics(
        ds_dir,
        primary_split["train_episode_ids"],
        pos_weight_cap=pos_weight_cap,
        verify_sha256=verify_sha256,
    )

    core_payload = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "dataset_id": ds.dataset_id,
        "dataset_kind": ds.dataset_kind,
        "dataset_manifest_sha256": compute_file_sha256(manifest_path),
        "feature_contract_sha256": ds.feature_contract_sha256,
        "simulator_fingerprint": ds.manifest.get("simulator_fingerprint"),
        "splits_manifest_sha256": ds.manifest.get("splits_manifest_sha256"),
        "split_strategy": "grouped_by_building",
        "split_seed": int(split_seed),
        "evaluation_boundary": {
            "internal_imitation_val": (
                f"Held-out training building ({val_building}) used strictly for early stopping "
                "and offline imitation diagnostics inside training_set."
            ),
            "closed_loop_fast_dev": (
                "Held-out unseen buildings (building_train_7, building_train_8) in fast_dev (4x2016) "
                "used for closed-loop control screening; never present in train_bc_v9_7d."
            ),
            "strict_final_ood": "LOCKED; never accessed in training or tuning.",
        },
        "primary_split": primary_split,
        "lobo_folds": lobo_folds,
        "training_subset_statistics": train_stats,
    }
    split_sha = _canonical_sha256(core_payload)
    manifest_out = {
        **core_payload,
        "split_manifest_sha256": split_sha,
        "created_utc": utc_now_iso(),
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out)

    return manifest_out


def verify_split_manifest_isolation(split_manifest: dict[str, Any]) -> None:
    """Assert zero building/episode overlap and valid checksum in a BC split manifest."""
    primary = split_manifest["primary_split"]
    tb = set(primary["train_buildings"])
    vb = set(primary["val_buildings"])
    if tb & vb:
        raise TrainingSplitError(f"Train/val share buildings: {sorted(tb & vb)}")
    te = set(primary["train_episode_ids"])
    ve = set(primary["val_episode_ids"])
    if te & ve:
        raise TrainingSplitError(f"Train/val share episodes: {sorted(te & ve)}")

    forbidden = {"building_train_7", "building_train_8", "building_ood_5101", "building_ood_5102",
                 "building_ood_9502", "building_ood_9504", "building_ood_9505", "building_ood_9506"}
    leaked = (tb | vb) & forbidden
    if leaked:
        raise TrainingSplitError(f"Holdout/OOD buildings leaked into BC split: {sorted(leaked)}")

    # Verify manifest hash
    check_copy = {
        k: v
        for k, v in split_manifest.items()
        if k not in {"split_manifest_sha256", "created_utc"}
    }
    expected_sha = _canonical_sha256(check_copy)
    if split_manifest.get("split_manifest_sha256") != expected_sha:
        raise TrainingSplitError(
            f"Split manifest SHA-256 mismatch: stored={split_manifest.get('split_manifest_sha256')} "
            f"!= computed={expected_sha}"
        )
