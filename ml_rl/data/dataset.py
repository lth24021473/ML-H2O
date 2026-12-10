"""Lazy, streaming offline trajectory dataset reader with padded and graph batch collators.

Never loads the entire dataset into RAM: reads episode NPZ files on demand while keeping
only lightweight manifest metadata resident in memory.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl.data.schema import EpisodeTrajectory
from ml_rl.data.storage import DatasetStorageError, load_episode_npz
from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE


class OfflineTrajectoryDataset:
    """Lazy episode-indexed reader over a collected offline dataset directory."""

    def __init__(
        self,
        dataset_dir: Path,
        *,
        teachers: Sequence[str] | None = None,
        episode_ids: Sequence[str] | None = None,
        verify_sha256: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise DatasetStorageError(f"Dataset manifest not found: {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.dataset_id: str = str(self.manifest["dataset_id"])
        self.dataset_kind: str = str(self.manifest["dataset_kind"])
        self.feature_contract_sha256: str = str(self.manifest["feature_contract_sha256"])
        self.verify_sha256 = bool(verify_sha256)

        teacher_filter = set(teachers) if teachers is not None else None
        episode_filter = set(episode_ids) if episode_ids is not None else None
        self.episode_records: list[dict[str, Any]] = []
        for exp in self.manifest.get("expected_episodes", []):
            eid = exp["episode_id"]
            if episode_filter is not None and eid not in episode_filter:
                continue
            rec = self.manifest.get("episodes", {}).get(eid)
            if rec is None or rec.get("status") != "completed":
                continue
            if teacher_filter is not None and rec["teacher_policy_id"] not in teacher_filter:
                continue
            self.episode_records.append(rec)

        if episode_filter is not None:
            found_ids = {r["episode_id"] for r in self.episode_records}
            missing_ids = sorted(episode_filter - found_ids)
            if missing_ids:
                raise DatasetStorageError(
                    f"Requested episode_ids not found/completed in {self.dataset_dir}: {missing_ids}"
                )

        self.total_transitions: int = sum(int(r["episode_steps"]) for r in self.episode_records)

    def __len__(self) -> int:
        return len(self.episode_records)

    def get_episode(self, index: int) -> EpisodeTrajectory:
        """Load one episode from disk on demand (with optional SHA-256 verification)."""
        rec = self.episode_records[index]
        npz_path = self.dataset_dir / str(rec["artifact_relpath"])
        return load_episode_npz(
            npz_path,
            expected_sha256=str(rec["trajectory_sha256"]) if self.verify_sha256 else None,
            expected_contract_sha256=self.feature_contract_sha256,
            validate=False,
        )

    def iter_episodes(
        self,
        *,
        shuffle: bool = False,
        seed: int = 0,
    ) -> Iterator[tuple[dict[str, Any], EpisodeTrajectory]]:
        """Stream episodes one at a time without retaining previous episodes in RAM."""
        order = np.arange(len(self.episode_records))
        if shuffle:
            rng = np.random.default_rng(int(seed))
            rng.shuffle(order)
        for idx in order.tolist():
            yield self.episode_records[idx], self.get_episode(idx)

    def iter_transition_batches(
        self,
        *,
        batch_size: int,
        collate: str = "padded",
        shuffle_episodes: bool = False,
        shuffle_within_episode: bool = False,
        seed: int = 0,
        use_teacher_action: bool = False,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Stream transition batches across variable-size buildings with constant memory footprint.

        Args:
            batch_size: Number of transitions per yielded batch.
            collate: ``"padded"`` (masks for DeepSets/Attention) or ``"graph"`` (disjoint union for GNNs).
            use_teacher_action: If True and trajectory is exploratory, expose unperturbed ``teacher_*``
                as the target action (required if ever training BC on exploratory data).
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if collate not in {"padded", "graph"}:
            raise ValueError(f"collate must be 'padded' or 'graph', got {collate!r}")

        collate_fn = collate_padded_batch if collate == "padded" else collate_graph_batch
        rng = np.random.default_rng(int(seed))
        buffer: list[dict[str, np.ndarray]] = []

        for _, traj in self.iter_episodes(shuffle=shuffle_episodes, seed=seed):
            T = traj.num_transitions
            t_order = np.arange(T)
            if shuffle_within_episode:
                rng.shuffle(t_order)

            if use_teacher_action and traj.teacher_ahu_discrete is not None:
                a_disc = traj.teacher_ahu_discrete
                p_disc = traj.teacher_plant_discrete
                a_cont = traj.teacher_ahu_continuous
                p_cont = traj.teacher_plant_continuous
                z_cont = traj.teacher_zone_continuous
            else:
                a_disc = traj.ahu_discrete
                p_disc = traj.plant_discrete
                a_cont = traj.ahu_continuous
                p_cont = traj.plant_continuous
                z_cont = traj.zone_continuous

            for t in t_order.tolist():
                buffer.append(
                    {
                        "obs_global": traj.global_features[t],
                        "obs_plant": traj.plant_features[t],
                        "obs_ahu": traj.ahu_features[t],
                        "obs_zone": traj.zone_features[t],
                        "next_obs_global": traj.global_features[t + 1],
                        "next_obs_plant": traj.plant_features[t + 1],
                        "next_obs_ahu": traj.ahu_features[t + 1],
                        "next_obs_zone": traj.zone_features[t + 1],
                        "zone_to_ahu": traj.zone_to_ahu,
                        "zone_edge_index": traj.zone_edge_index,
                        "zone_edge_weight": traj.zone_edge_weight,
                        "ahu_discrete": a_disc[t],
                        "plant_discrete": p_disc[t],
                        "ahu_continuous": a_cont[t],
                        "plant_continuous": p_cont[t],
                        "zone_continuous": z_cont[t],
                        "reward": traj.reward[t],
                        "comfort_loss": traj.comfort_loss[t],
                        "energy_cost": traj.energy_cost[t],
                        "carbon_cost": traj.carbon_cost[t],
                        "terminated": traj.terminated[t],
                        "truncated": traj.truncated[t],
                    }
                )
                if len(buffer) == batch_size:
                    yield collate_fn(buffer)
                    buffer.clear()

        if buffer:
            yield collate_fn(buffer)
            buffer.clear()


def collate_padded_batch(samples: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Collate variable-(K, V) transitions into padded NumPy tensors with explicit boolean masks."""
    B = len(samples)
    k_max = max(int(s["obs_ahu"].shape[0]) for s in samples)
    v_max = max(int(s["obs_zone"].shape[0]) for s in samples)

    obs_global = np.stack([s["obs_global"] for s in samples], axis=0).astype(np.float32)
    obs_plant = np.stack([s["obs_plant"] for s in samples], axis=0).astype(np.float32)
    next_obs_global = np.stack([s["next_obs_global"] for s in samples], axis=0).astype(np.float32)
    next_obs_plant = np.stack([s["next_obs_plant"] for s in samples], axis=0).astype(np.float32)

    obs_ahu = np.zeros((B, k_max, D_AHU), dtype=np.float32)
    next_obs_ahu = np.zeros((B, k_max, D_AHU), dtype=np.float32)
    ahu_mask = np.zeros((B, k_max), dtype=np.bool_)
    ahu_discrete = np.zeros((B, k_max), dtype=np.int32)
    ahu_continuous = np.zeros((B, k_max, 3), dtype=np.float32)

    obs_zone = np.zeros((B, v_max, D_ZONE), dtype=np.float32)
    next_obs_zone = np.zeros((B, v_max, D_ZONE), dtype=np.float32)
    zone_mask = np.zeros((B, v_max), dtype=np.bool_)
    zone_to_ahu = np.full((B, v_max), -1, dtype=np.int32)
    zone_continuous = np.zeros((B, v_max, 2), dtype=np.float32)

    for i, s in enumerate(samples):
        k = int(s["obs_ahu"].shape[0])
        v = int(s["obs_zone"].shape[0])
        obs_ahu[i, :k] = s["obs_ahu"]
        next_obs_ahu[i, :k] = s["next_obs_ahu"]
        ahu_mask[i, :k] = True
        ahu_discrete[i, :k] = s["ahu_discrete"]
        ahu_continuous[i, :k] = s["ahu_continuous"]

        obs_zone[i, :v] = s["obs_zone"]
        next_obs_zone[i, :v] = s["next_obs_zone"]
        zone_mask[i, :v] = True
        zone_to_ahu[i, :v] = s["zone_to_ahu"]
        zone_continuous[i, :v] = s["zone_continuous"]

    return {
        "obs_global": obs_global,
        "obs_plant": obs_plant,
        "obs_ahu": obs_ahu,
        "obs_zone": obs_zone,
        "next_obs_global": next_obs_global,
        "next_obs_plant": next_obs_plant,
        "next_obs_ahu": next_obs_ahu,
        "next_obs_zone": next_obs_zone,
        "ahu_mask": ahu_mask,
        "zone_mask": zone_mask,
        "zone_to_ahu": zone_to_ahu,
        "ahu_discrete": ahu_discrete,
        "plant_discrete": np.asarray([s["plant_discrete"] for s in samples], dtype=np.int32),
        "ahu_continuous": ahu_continuous,
        "plant_continuous": np.stack([s["plant_continuous"] for s in samples], axis=0).astype(np.float32),
        "zone_continuous": zone_continuous,
        "reward": np.asarray([s["reward"] for s in samples], dtype=np.float32),
        "comfort_loss": np.asarray([s["comfort_loss"] for s in samples], dtype=np.float32),
        "energy_cost": np.asarray([s["energy_cost"] for s in samples], dtype=np.float32),
        "carbon_cost": np.asarray([s["carbon_cost"] for s in samples], dtype=np.float32),
        "terminated": np.asarray([s["terminated"] for s in samples], dtype=np.bool_),
        "truncated": np.asarray([s["truncated"] for s in samples], dtype=np.bool_),
    }


def collate_graph_batch(samples: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Collate variable-(K, V, E) transitions into disjoint-union graph tensors (zero padding)."""
    ahu_batch_idx = []
    zone_batch_idx = []
    z2a_shifted = []
    edge_idx_shifted = []
    edge_w_list = []

    k_offset = 0
    v_offset = 0
    for i, s in enumerate(samples):
        k = int(s["obs_ahu"].shape[0])
        v = int(s["obs_zone"].shape[0])
        ahu_batch_idx.append(np.full(k, i, dtype=np.int32))
        zone_batch_idx.append(np.full(v, i, dtype=np.int32))
        z2a_shifted.append(s["zone_to_ahu"].astype(np.int32) + k_offset)
        if s["zone_edge_index"].shape[1] > 0:
            edge_idx_shifted.append(s["zone_edge_index"].astype(np.int32) + v_offset)
            edge_w_list.append(s["zone_edge_weight"].astype(np.float32))
        k_offset += k
        v_offset += v

    if edge_idx_shifted:
        edge_index = np.concatenate(edge_idx_shifted, axis=1)
        edge_weight = np.concatenate(edge_w_list, axis=0)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int32)
        edge_weight = np.zeros((0,), dtype=np.float32)

    return {
        "obs_global": np.stack([s["obs_global"] for s in samples], axis=0).astype(np.float32),
        "obs_plant": np.stack([s["obs_plant"] for s in samples], axis=0).astype(np.float32),
        "obs_ahu": np.concatenate([s["obs_ahu"] for s in samples], axis=0).astype(np.float32),
        "obs_zone": np.concatenate([s["obs_zone"] for s in samples], axis=0).astype(np.float32),
        "next_obs_global": np.stack([s["next_obs_global"] for s in samples], axis=0).astype(np.float32),
        "next_obs_plant": np.stack([s["next_obs_plant"] for s in samples], axis=0).astype(np.float32),
        "next_obs_ahu": np.concatenate([s["next_obs_ahu"] for s in samples], axis=0).astype(np.float32),
        "next_obs_zone": np.concatenate([s["next_obs_zone"] for s in samples], axis=0).astype(np.float32),
        "ahu_batch_idx": np.concatenate(ahu_batch_idx, axis=0),
        "zone_batch_idx": np.concatenate(zone_batch_idx, axis=0),
        "zone_to_ahu": np.concatenate(z2a_shifted, axis=0),
        "zone_edge_index": edge_index,
        "zone_edge_weight": edge_weight,
        "ahu_discrete": np.concatenate([s["ahu_discrete"] for s in samples], axis=0).astype(np.int32),
        "plant_discrete": np.asarray([s["plant_discrete"] for s in samples], dtype=np.int32),
        "ahu_continuous": np.concatenate([s["ahu_continuous"] for s in samples], axis=0).astype(np.float32),
        "plant_continuous": np.stack([s["plant_continuous"] for s in samples], axis=0).astype(np.float32),
        "zone_continuous": np.concatenate([s["zone_continuous"] for s in samples], axis=0).astype(np.float32),
        "reward": np.asarray([s["reward"] for s in samples], dtype=np.float32),
        "comfort_loss": np.asarray([s["comfort_loss"] for s in samples], dtype=np.float32),
        "energy_cost": np.asarray([s["energy_cost"] for s in samples], dtype=np.float32),
        "carbon_cost": np.asarray([s["carbon_cost"] for s in samples], dtype=np.float32),
        "terminated": np.asarray([s["terminated"] for s in samples], dtype=np.bool_),
        "truncated": np.asarray([s["truncated"] for s in samples], dtype=np.bool_),
    }
