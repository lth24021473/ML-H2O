"""Unit tests for EpisodeTrajectory schema, alignment, bounds, and physics invariants."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.schema import (
    DatasetSchemaError,
    EpisodeTrajectory,
    validate_episode_trajectory,
)
from ml_rl.envs.representation import (
    AHU_FEATURE_NAMES,
    D_AHU,
    D_GLOBAL,
    D_PLANT,
    D_ZONE,
    GLOBAL_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
)


def make_valid_trajectory(
    *,
    T: int = 8,
    K: int = 3,
    V: int = 7,
    is_exploratory: bool = False,
    seed: int = 0,
) -> EpisodeTrajectory:
    rng = np.random.default_rng(seed)
    g = np.zeros((T + 1, D_GLOBAL), dtype=np.float32)
    p = np.zeros((T + 1, D_PLANT), dtype=np.float32)
    a = np.zeros((T + 1, K, D_AHU), dtype=np.float32)
    z = np.zeros((T + 1, V, D_ZONE), dtype=np.float32)

    ahu_disc = rng.integers(0, 2, size=(T, K), dtype=np.int32)
    plant_disc = rng.integers(0, 2, size=(T,), dtype=np.int32)
    ahu_cont = rng.uniform(-1.0, 1.0, size=(T, K, 3)).astype(np.float32)
    plant_cont = rng.uniform(-1.0, 1.0, size=(T, 2)).astype(np.float32)
    zone_cont = rng.uniform(-1.0, 1.0, size=(T, V, 2)).astype(np.float32)

    # Enforce causal prev_action alignment in o_{t+1}
    idx_has_prev = GLOBAL_FEATURE_NAMES.index("has_prev_action")
    idx_p_disc = PLANT_FEATURE_NAMES.index("hws_prev_discrete_cmd")
    idx_p_w = PLANT_FEATURE_NAMES.index("hws_prev_water_temp_cmd")
    idx_a_disc = AHU_FEATURE_NAMES.index("ahu_prev_discrete_cmd")
    idx_a_t = AHU_FEATURE_NAMES.index("ahu_prev_temp_cmd")
    idx_z_d = ZONE_FEATURE_NAMES.index("zone_prev_damper_cmd")

    g[0, idx_has_prev] = 0.0
    g[1:, idx_has_prev] = 1.0
    p[1:, idx_p_disc] = plant_disc.astype(np.float32)
    p[1:, idx_p_w : idx_p_w + 2] = plant_cont
    a[1:, :, idx_a_disc] = ahu_disc.astype(np.float32)
    a[1:, :, idx_a_t : idx_a_t + 3] = ahu_cont
    z[1:, :, idx_z_d : idx_z_d + 2] = zone_cont

    c_loss = rng.uniform(0.0, 0.01, size=(T,)).astype(np.float32)
    e_cost = rng.uniform(0.0, 0.01, size=(T,)).astype(np.float32)
    g_cost = rng.uniform(0.0, 0.01, size=(T,)).astype(np.float32)
    reward = -(c_loss + e_cost + g_cost).astype(np.float32)

    terminated = np.zeros(T, dtype=np.bool_)
    truncated = np.zeros(T, dtype=np.bool_)
    truncated[-1] = True

    zone_to_ahu = np.asarray([i % K for i in range(V)], dtype=np.int32)
    edges = np.array([[0, 1], [1, 0]], dtype=np.int32) if V >= 2 else np.zeros((2, 0), dtype=np.int32)
    weights = np.ones(edges.shape[1], dtype=np.float32)

    t_kwargs = {}
    if is_exploratory:
        t_kwargs = {
            "teacher_ahu_discrete": ahu_disc.copy(),
            "teacher_plant_discrete": plant_disc.copy(),
            "teacher_ahu_continuous": np.clip(ahu_cont - 0.05, -1.0, 1.0).astype(np.float32),
            "teacher_plant_continuous": np.clip(plant_cont - 0.05, -1.0, 1.0).astype(np.float32),
            "teacher_zone_continuous": np.clip(zone_cont - 0.05, -1.0, 1.0).astype(np.float32),
        }

    return EpisodeTrajectory(
        global_features=g,
        plant_features=p,
        ahu_features=a,
        zone_features=z,
        zone_to_ahu=zone_to_ahu,
        zone_edge_index=edges,
        zone_edge_weight=weights,
        ahu_ids=tuple(f"ahu_{i + 1}" for i in range(K)),
        zone_ids=tuple(f"room_{i + 1}" for i in range(V)),
        ahu_discrete=ahu_disc,
        plant_discrete=plant_disc,
        ahu_continuous=ahu_cont,
        plant_continuous=plant_cont,
        zone_continuous=zone_cont,
        reward=reward,
        comfort_loss=c_loss,
        energy_cost=e_cost,
        carbon_cost=g_cost,
        terminated=terminated,
        truncated=truncated,
        timestep=np.arange(T, dtype=np.int32),
        is_exploratory=is_exploratory,
        **t_kwargs,
    )


class DatasetSchemaTests(unittest.TestCase):
    def test_valid_expert_and_exploratory_trajectories_pass(self):
        validate_episode_trajectory(make_valid_trajectory(T=10, K=3, V=7, is_exploratory=False))
        validate_episode_trajectory(make_valid_trajectory(T=6, K=5, V=14, is_exploratory=True))

    def test_rejects_obs_length_mismatch_nan_bounds_and_discrete(self):
        base = make_valid_trajectory(T=6, K=2, V=4)

        # T instead of T+1 observations
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, global_features=base.global_features[:-1]))

        # NaN in observations
        bad_g = base.global_features.copy()
        bad_g[2, 0] = np.nan
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, global_features=bad_g))

        # Action out of bounds
        bad_ac = base.ahu_continuous.copy()
        bad_ac[0, 0, 0] = 1.5
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, ahu_continuous=bad_ac))

        # Invalid discrete action
        bad_ad = base.ahu_discrete.copy()
        bad_ad[0, 0] = 2
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, ahu_discrete=bad_ad))

    def test_rejects_alignment_reward_termination_and_missing_teacher_for_exploratory(self):
        base = make_valid_trajectory(T=6, K=2, V=4)

        # Reward decomposition mismatch
        bad_r = base.reward.copy()
        bad_r[0] -= 0.05
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, reward=bad_r))

        # Previous action misalignment (shifted by 1 step)
        bad_p = base.plant_features.copy()
        bad_p[1, PLANT_FEATURE_NAMES.index("hws_prev_water_temp_cmd")] += 0.25
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, plant_features=bad_p))

        # Terminated=True is forbidden for finite-horizon HVAC
        bad_term = base.terminated.copy()
        bad_term[-1] = True
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, terminated=bad_term))

        # Exploratory flag without separate teacher_* actions must fail
        with self.assertRaises(DatasetSchemaError):
            validate_episode_trajectory(replace(base, is_exploratory=True))


if __name__ == "__main__":
    unittest.main()
