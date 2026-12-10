"""Episode-aware, lazy, leak-proof BC DataLoader built directly on OfflineTrajectoryDataset.

Guarantees:
- Never loads the full dataset into RAM (streams at most ``episode_window_size`` episodes).
- Deterministic shuffling controlled strictly by ``(seed, epoch)``.
- Strict separation between model ``inputs`` (strictly causal ``o_t`` and static topology)
  and ``targets`` (``a_t`` + device activity masks + transition flags).
- Never exposes ``reward_t``, ``action_t``, or ``o_{t+1}`` inside ``inputs``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl.data.dataset import OfflineTrajectoryDataset, collate_graph_batch, collate_padded_batch
from ml_rl.envs.representation import (
    AHU_FEATURE_NAMES,
    GLOBAL_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
)

FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "reward",
        "comfort_loss",
        "energy_cost",
        "carbon_cost",
        "terminated",
        "truncated",
        "next_obs_global",
        "next_obs_plant",
        "next_obs_ahu",
        "next_obs_zone",
        "ahu_discrete",
        "plant_discrete",
        "ahu_continuous",
        "plant_continuous",
        "zone_continuous",
    }
)

_IDX_HAS_PREV = GLOBAL_FEATURE_NAMES.index("has_prev_action")
_IDX_COMFORT_NOW = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
_IDX_OCC_PER_ZONE = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
_IDX_PLANT_PREV_DISC = PLANT_FEATURE_NAMES.index("hws_prev_discrete_cmd")
_IDX_AHU_PREV_DISC = AHU_FEATURE_NAMES.index("ahu_prev_discrete_cmd")


@dataclass(frozen=True)
class BCBatch:
    """Strictly partitioned Behavior Cloning mini-batch."""

    inputs: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    meta: dict[str, Any]

    @property
    def batch_size(self) -> int:
        return int(self.inputs["obs_global"].shape[0])


def _build_bc_batch_from_samples(
    samples: Sequence[dict[str, Any]],
    *,
    collate: str,
) -> BCBatch:
    if collate == "padded":
        collated = collate_padded_batch(samples)
        inputs: dict[str, np.ndarray] = {
            "obs_global": collated["obs_global"],
            "obs_plant": collated["obs_plant"],
            "obs_ahu": collated["obs_ahu"],
            "obs_zone": collated["obs_zone"],
            "ahu_mask": collated["ahu_mask"],
            "zone_mask": collated["zone_mask"],
            "zone_to_ahu": collated["zone_to_ahu"],
        }
        B, V_max = collated["zone_mask"].shape
        ahu_disc = collated["ahu_discrete"]  # (B, K_max)
        plant_disc = collated["plant_discrete"]  # (B,)
        ahu_mask = collated["ahu_mask"]  # (B, K_max)
        zone_mask = collated["zone_mask"]  # (B, V_max)
        z2a = collated["zone_to_ahu"]  # (B, V_max), -1 on padding

        safe_z2a = np.where(zone_mask, z2a, 0)
        batch_arange = np.arange(B)[:, None]
        zone_ahu_on = ahu_disc[batch_arange, safe_z2a] == 1  # (B, V_max)

        plant_active = plant_disc == 1  # (B,)
        ahu_active = (ahu_disc == 1) & ahu_mask  # (B, K_max)
        zone_damper_active = zone_ahu_on & zone_mask  # (B, V_max)
        zone_reheat_active = zone_ahu_on & plant_active[:, None] & zone_mask  # (B, V_max)

        # Discrete state transition flags (vs prev_action inside o_t, only valid when has_prev==1)
        has_prev = collated["obs_global"][:, _IDX_HAS_PREV] > 0.5  # (B,)
        prev_plant_disc = np.rint(collated["obs_plant"][:, _IDX_PLANT_PREV_DISC]).astype(np.int32)
        prev_ahu_disc = np.rint(collated["obs_ahu"][:, :, _IDX_AHU_PREV_DISC]).astype(np.int32)
        plant_transition = has_prev & (plant_disc != prev_plant_disc)  # (B,)
        ahu_transition = has_prev[:, None] & ahu_mask & (ahu_disc != prev_ahu_disc)  # (B, K_max)

    elif collate == "graph":
        collated = collate_graph_batch(samples)
        inputs = {
            "obs_global": collated["obs_global"],
            "obs_plant": collated["obs_plant"],
            "obs_ahu": collated["obs_ahu"],
            "obs_zone": collated["obs_zone"],
            "ahu_batch_idx": collated["ahu_batch_idx"],
            "zone_batch_idx": collated["zone_batch_idx"],
            "zone_to_ahu": collated["zone_to_ahu"],
            "zone_edge_index": collated["zone_edge_index"],
            "zone_edge_weight": collated["zone_edge_weight"],
        }
        ahu_disc = collated["ahu_discrete"]
        plant_disc = collated["plant_discrete"]
        plant_active = plant_disc == 1
        ahu_active = ahu_disc == 1
        zone_ahu_on = ahu_disc[collated["zone_to_ahu"]] == 1
        zone_damper_active = zone_ahu_on
        zone_reheat_active = zone_ahu_on & plant_active[collated["zone_batch_idx"]]

        has_prev = collated["obs_global"][:, _IDX_HAS_PREV] > 0.5
        prev_plant_disc = np.rint(collated["obs_plant"][:, _IDX_PLANT_PREV_DISC]).astype(np.int32)
        prev_ahu_disc = np.rint(collated["obs_ahu"][:, _IDX_AHU_PREV_DISC]).astype(np.int32)
        plant_transition = has_prev & (plant_disc != prev_plant_disc)
        ahu_transition = has_prev[collated["ahu_batch_idx"]] & (ahu_disc != prev_ahu_disc)
    else:
        raise ValueError(f"Unsupported collate mode: {collate!r}")

    # Defensive assertion: never leak targets or future states into inputs
    leaked_keys = set(inputs.keys()) & FORBIDDEN_INPUT_KEYS
    if leaked_keys:
        raise RuntimeError(f"Target leakage detected in BCBatch.inputs: {sorted(leaked_keys)}")

    targets = {
        "ahu_discrete": collated["ahu_discrete"],
        "plant_discrete": collated["plant_discrete"],
        "ahu_continuous": collated["ahu_continuous"],
        "plant_continuous": collated["plant_continuous"],
        "zone_continuous": collated["zone_continuous"],
        "plant_active_mask": plant_active.astype(np.bool_),
        "ahu_active_mask": ahu_active.astype(np.bool_),
        "zone_damper_active_mask": zone_damper_active.astype(np.bool_),
        "zone_reheat_active_mask": zone_reheat_active.astype(np.bool_),
        "plant_transition_mask": plant_transition.astype(np.bool_),
        "ahu_transition_mask": ahu_transition.astype(np.bool_),
    }
    meta = {
        "building": [str(s["building"]) for s in samples],
        "climate": [str(s["climate"]) for s in samples],
        "episode_id": [str(s["episode_id"]) for s in samples],
        "timestep": np.asarray([int(s["timestep"]) for s in samples], dtype=np.int32),
        "comfort_mode_now": (collated["obs_global"][:, _IDX_COMFORT_NOW] > 0.5),
        "occupied": (collated["obs_global"][:, _IDX_OCC_PER_ZONE] > 1e-6),
    }
    return BCBatch(inputs=inputs, targets=targets, meta=meta)


class BCDataLoader:
    """Bounded-RAM, episode-aware, deterministic Behavior Cloning DataLoader."""

    def __init__(
        self,
        dataset_dir: Path,
        *,
        episode_ids: Sequence[str] | None = None,
        teachers: Sequence[str] | None = None,
        batch_size: int = 64,
        collate: str = "padded",
        shuffle: bool = True,
        episode_window_size: int = 2,
        drop_last: bool = False,
        seed: int = 42,
        use_teacher_action: bool = True,
        verify_sha256: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if episode_window_size <= 0:
            raise ValueError(f"episode_window_size must be positive, got {episode_window_size}")
        if collate not in {"padded", "graph"}:
            raise ValueError(f"collate must be 'padded' or 'graph', got {collate!r}")

        self.dataset = OfflineTrajectoryDataset(
            dataset_dir,
            teachers=teachers,
            episode_ids=episode_ids,
            verify_sha256=verify_sha256,
        )
        self.batch_size = int(batch_size)
        self.collate = collate
        self.shuffle = bool(shuffle)
        self.episode_window_size = int(episode_window_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.use_teacher_action = bool(use_teacher_action)

    @property
    def num_episodes(self) -> int:
        return len(self.dataset)

    @property
    def total_transitions(self) -> int:
        return self.dataset.total_transitions

    def __len__(self) -> int:
        if self.drop_last:
            return self.total_transitions // self.batch_size
        return (self.total_transitions + self.batch_size - 1) // self.batch_size

    def _extract_episode_samples(
        self, rec: dict[str, Any], traj: Any
    ) -> list[dict[str, Any]]:
        T = traj.num_transitions
        if self.use_teacher_action and traj.teacher_ahu_discrete is not None:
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

        building = str(rec["building"])
        climate = str(rec.get("climate") or "unspecified")
        eid = str(rec["episode_id"])

        out: list[dict[str, Any]] = []
        for t in range(T):
            out.append(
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
                    "building": building,
                    "climate": climate,
                    "episode_id": eid,
                    "timestep": int(traj.timestep[t]),
                }
            )
        return out

    def iter_batches(self, *, epoch: int = 0) -> Iterator[BCBatch]:
        """Yield deterministic, bounded-RAM mini-batches for a given epoch."""
        rng = np.random.default_rng(self.seed + 100_003 * int(epoch))
        ep_indices = np.arange(self.num_episodes, dtype=np.int32)
        if self.shuffle:
            rng.shuffle(ep_indices)

        carry: list[dict[str, Any]] = []
        win = self.episode_window_size
        for start in range(0, len(ep_indices), win):
            chunk_ids = ep_indices[start : start + win]
            pool: list[dict[str, Any]] = list(carry)
            carry.clear()

            for idx in chunk_ids.tolist():
                rec = self.dataset.episode_records[idx]
                traj = self.dataset.get_episode(idx)
                pool.extend(self._extract_episode_samples(rec, traj))
                del traj

            if self.shuffle and len(pool) > 1:
                perm = rng.permutation(len(pool))
                pool = [pool[i] for i in perm.tolist()]

            n_full = len(pool) // self.batch_size
            for b_idx in range(n_full):
                batch_slice = pool[b_idx * self.batch_size : (b_idx + 1) * self.batch_size]
                yield _build_bc_batch_from_samples(batch_slice, collate=self.collate)

            carry = pool[n_full * self.batch_size :]

        if carry and not self.drop_last:
            yield _build_bc_batch_from_samples(carry, collate=self.collate)


class MixedBCDataLoader:
    """Lazy, deterministic multi-dataset BC DataLoader combining expert + DAgger recovery datasets.

    Guarantees:
    - Bounded RAM (streams ``episode_window_size`` episodes per source).
    - Explicit, reproducible sampling ratio between expert and recovery transitions.
    - Strictly enforces ``use_teacher_action=True`` on recovery trajectories so BC targets are
      always synchronized expert labels (never learner actions).
    """

    def __init__(
        self,
        expert_loader: BCDataLoader,
        recovery_loader: BCDataLoader,
        *,
        recovery_sampling_ratio: float = 0.5,
        seed: int = 42,
    ) -> None:
        if not (0.0 < recovery_sampling_ratio < 1.0):
            raise ValueError(
                f"recovery_sampling_ratio must be in (0, 1), got {recovery_sampling_ratio}"
            )
        if not recovery_loader.use_teacher_action:
            raise ValueError("recovery_loader MUST have use_teacher_action=True for DAgger BC.")
        if expert_loader.collate != recovery_loader.collate:
            raise ValueError("expert_loader and recovery_loader must share the same collate mode.")
        if expert_loader.batch_size != recovery_loader.batch_size:
            raise ValueError("expert_loader and recovery_loader must share the same batch_size.")

        self.expert_loader = expert_loader
        self.recovery_loader = recovery_loader
        self.recovery_sampling_ratio = float(recovery_sampling_ratio)
        self.batch_size = expert_loader.batch_size
        self.collate = expert_loader.collate
        self.seed = int(seed)

    @property
    def expert_transitions(self) -> int:
        return self.expert_loader.total_transitions

    @property
    def recovery_transitions(self) -> int:
        return self.recovery_loader.total_transitions

    @property
    def total_transitions(self) -> int:
        # One full pass of expert + proportional recovery samples
        n_rec = int(
            round(
                self.expert_transitions
                * (self.recovery_sampling_ratio / (1.0 - self.recovery_sampling_ratio))
            )
        )
        return self.expert_transitions + n_rec

    def iter_batches(self, *, epoch: int = 0) -> Iterator[BCBatch]:
        """Lazily interleave expert and recovery mini-batches without buffering an epoch in RAM."""
        rng = np.random.default_rng(self.seed + 7919 * int(epoch) + 17)
        n_exp = len(self.expert_loader)
        n_rec = max(
            1,
            int(
                round(
                    n_exp * (self.recovery_sampling_ratio / (1.0 - self.recovery_sampling_ratio))
                )
            ),
        )
        tags = np.array([0] * n_exp + [1] * n_rec, dtype=np.int32)
        rng.shuffle(tags)

        exp_iter = iter(self.expert_loader.iter_batches(epoch=epoch))

        def _rec_stream() -> Iterator[BCBatch]:
            cycle = 0
            while True:
                for b in self.recovery_loader.iter_batches(epoch=epoch * 13 + cycle):
                    yield b
                cycle += 1

        rec_iter = _rec_stream()
        for tag in tags.tolist():
            if tag == 0:
                try:
                    yield next(exp_iter)
                except StopIteration:
                    continue
            else:
                yield next(rec_iter)
        # Drain any residual expert batch if rounding differed by 1
        for rem in exp_iter:
            yield rem

