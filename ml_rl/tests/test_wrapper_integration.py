"""Integration tests for SmartBuildingMLRLEnv across all 6 public buildings,
a dev_ood procedural building, and frozen policies V7, V9, V10.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE
from ml_rl.envs.wrapper import SmartBuildingMLRLEnv, WrapperError, _equipment_energy_for_audit
from submissions.registry import load_policy_class

ALL_PUBLIC_BUILDINGS = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "phoenix_1"),
    ("building_train_7", "singapore_6"),
    ("building_train_8", "fairbanks_8"),
)


class WrapperIntegrationTests(unittest.TestCase):
    def test_equipment_audit_counts_signed_cooling_as_energy_consumption(self):
        from smart_buildings.smart_control.proto.smart_control_reward_pb2 import RewardInfo

        reward_info = RewardInfo()
        reward_info.air_handler_reward_infos["ahu1"].air_conditioning_electrical_energy_rate = -320.0
        reward_info.air_handler_reward_infos["ahu2"].air_conditioning_electrical_energy_rate = -80.0
        reward_info.boiler_reward_infos["boiler"].natural_gas_heating_energy_rate = 500.0
        reward_info.heat_pump_reward_infos["cooler"].electricity_heating_energy_rate = -120.0
        self.assertEqual(_equipment_energy_for_audit(reward_info), {"cooling_w": 400.0, "heating_w": 500.0})

    def test_strict_final_ood_is_refused_by_default(self):
        with self.assertRaises(WrapperError):
            SmartBuildingMLRLEnv(building="building_ood_9502", weather="fairbanks_3")

    def test_direct_config_dir_alias_cannot_bypass_strict_final_ood(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: Renamed directory carrying a locked strict_final_ood weather window (fairbanks_3: 2023-03-26)
            alias_dir_1 = Path(tmp) / "fake_train_building" / "fake_weather"
            alias_dir_1.mkdir(parents=True)
            (alias_dir_1 / "config.gin").write_text(
                "weather_csv_path = 'smart_buildings/weather/csv/fairbanks.csv'\n"
                "start_timestamp = '2023-03-26 06:00'\n"
                "num_days_in_episode = 30\n",
                encoding="utf-8",
            )
            with self.assertRaises(WrapperError):
                SmartBuildingMLRLEnv(config_dir=alias_dir_1)

            # Case 2: Renamed directory carrying a locked strict_final_ood building seed (9502)
            alias_dir_2 = Path(tmp) / "fake_train_building_2" / "fairbanks_1"
            alias_dir_2.mkdir(parents=True)
            (alias_dir_2 / "config.gin").write_text(
                "weather_csv_path = 'smart_buildings/weather/csv/fairbanks.csv'\n"
                "start_timestamp = '2023-01-01 06:00'\n"
                "num_days_in_episode = 30\n",
                encoding="utf-8",
            )
            (alias_dir_2 / "config.yaml").write_text("seed: 9502\n", encoding="utf-8")
            with self.assertRaises(WrapperError):
                SmartBuildingMLRLEnv(config_dir=alias_dir_2)

    def test_reset_recreate_env_false_rejects_seed_change_and_post_step_reset(self):
        with SmartBuildingMLRLEnv(
            building="building_train_8",
            weather="fairbanks_8",
            max_steps=4,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            # Changing occupancy_seed with recreate_env=False must raise (never silently ignored)
            with self.assertRaises(WrapperError):
                env.reset(occupancy_seed=99999, recreate_env=False)

            env.reset(occupancy_seed=17321, recreate_env=False)  # allowed on fresh env with same seed
            act = env.action_codec.zero_action(ahu_on=1, plant_on=1)
            env.step(act)
            # Re-resetting after stepping with recreate_env=False must raise
            with self.assertRaises(WrapperError):
                env.reset(recreate_env=False)

            # recreate_env=True cleanly applies new occupancy_seed
            env.reset(occupancy_seed=99999, recreate_env=True)
            self.assertEqual(env.occupancy_seed, 99999)

    def test_all_six_public_buildings_shape_mapping_and_finite_features(self):
        for building, weather in ALL_PUBLIC_BUILDINGS:
            with self.subTest(building=building):
                with SmartBuildingMLRLEnv(
                    building=building,
                    weather=weather,
                    max_steps=3,
                    occupancy_seed=17321,
                    random_seed=42,
                ) as env:
                    obs0, info0 = env.reset()
                    K = env.action_codec.num_ahus
                    V = env.action_codec.num_zones
                    self.assertEqual(obs0.global_features.shape, (D_GLOBAL,))
                    self.assertEqual(obs0.plant_features.shape, (D_PLANT,))
                    self.assertEqual(obs0.ahu_features.shape, (K, D_AHU))
                    self.assertEqual(obs0.zone_features.shape, (V, D_ZONE))
                    self.assertEqual(obs0.zone_to_ahu.shape, (V,))
                    self.assertTrue(np.all((obs0.zone_to_ahu >= 0) & (obs0.zone_to_ahu < K)))
                    self.assertEqual(obs0.zone_edge_index.shape[0], 2)
                    if obs0.zone_edge_index.shape[1] > 0:
                        self.assertTrue(np.all((obs0.zone_edge_index >= 0) & (obs0.zone_edge_index < V)))
                    self.assertEqual(obs0.global_features[-1], 0.0)  # has_prev_action == 0 at t=0
                    self.assertAlmostEqual(
                        float(obs0.global_features[20]),
                        min(5.0, env._env.building.num_occupants / V),
                    )

                    act = env.action_codec.zero_action(ahu_on=1, plant_on=1)
                    obs1, rew, term, trunc, info1 = env.step(act)
                    self.assertEqual(obs1.global_features[-1], 1.0)  # has_prev_action == 1 at t=1
                    self.assertFalse(term)
                    self.assertFalse(trunc)
                    self.assertTrue(np.isfinite(rew))
                    self.assertEqual(info1["step_index"], 1)
                    rd = info1["reward_decomposition"]
                    self.assertIsNotNone(rd)
                    self.assertAlmostEqual(rd["total_cost"], -rew, places=6)
                    for arr in (
                        obs1.global_features,
                        obs1.plant_features,
                        obs1.ahu_features,
                        obs1.zone_features,
                    ):
                        self.assertTrue(np.all(np.isfinite(arr)))

    def test_dev_ood_procedural_building_runs_cleanly_in_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen_dir = Path(tmp) / "proc_gen"
            with SmartBuildingMLRLEnv(
                building="building_ood_5101",
                weather="denver_1",
                max_steps=4,
                occupancy_seed=17321,
                random_seed=42,
                generated_scenarios_dir=gen_dir,
            ) as env:
                obs, _ = env.reset()
                K = env.action_codec.num_ahus
                V = env.action_codec.num_zones
                self.assertGreaterEqual(K, 5)
                self.assertGreater(V, 10)
                self.assertEqual(obs.ahu_features.shape, (K, D_AHU))
                self.assertEqual(obs.zone_features.shape, (V, D_ZONE))
                act = env.action_codec.zero_action(ahu_on=1, plant_on=1)
                for step_i in range(1, 5):
                    obs, rew, term, trunc, info = env.step(act)
                    self.assertTrue(np.isfinite(rew))
                    self.assertFalse(term)
                    self.assertEqual(trunc, step_i == 4)
                    self.assertEqual(info["step_index"], step_i)
                # Must refuse stepping after truncation (never auto-resets)
                with self.assertRaises(WrapperError):
                    env.step(act)

    def test_seed_reproducibility_reset_consistency_and_exact_simulator_parity(self):
        os.environ["MPLBACKEND"] = "Agg"
        from absl import logging
        import gin
        from smart_buildings import evaluate

        logging.set_verbosity(logging.ERROR)

        building, weather = "building_train_8", "fairbanks_8"
        n_steps = 8
        seed = 17321

        # 1. Run unmodified official simulator directly with deterministic actions
        cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / building / weather
        random.seed(42)
        np.random.seed(42)
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(cfg_dir / "config.gin"))
            gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", seed)
        raw_env = evaluate.hybrid_action_environment.HybridActionEnvironment()
        raw_env.metrics_path = None
        raw_env._occupancy_normalization_constant = 125.0
        raw_meta = evaluate.create_building_meta_data(raw_env, cfg_dir)
        raw_spec = raw_env.action_spec()

        rng = np.random.default_rng(2026)
        actions = [
            {
                "continuous_action": rng.uniform(-0.8, 0.8, size=raw_spec["continuous_action"].shape).astype(
                    np.float32
                ),
                "discrete_action": rng.integers(0, 2, size=raw_spec["discrete_action"].shape, dtype=np.int32),
            }
            for _ in range(n_steps)
        ]

        ref_obs_list = []
        ref_rewards = []
        ref_o, _ = raw_env.reset()
        ref_obs_list.append(np.asarray(ref_o, dtype=np.float32).copy())
        for a in actions:
            ref_o, ref_r, _, _, _ = raw_env.step(a)
            ref_obs_list.append(np.asarray(ref_o, dtype=np.float32).copy())
            ref_rewards.append(float(ref_r))
        del raw_env, raw_meta
        gc.collect()

        # 2. Run SmartBuildingMLRLEnv twice (via reset()) and check exact parity + reproducibility
        with SmartBuildingMLRLEnv(
            building=building,
            weather=weather,
            max_steps=n_steps,
            occupancy_seed=seed,
            random_seed=42,
        ) as env:
            run_trajectories = []
            for _ in range(2):
                s_obs, info0 = env.reset(occupancy_seed=seed, random_seed=42)
                np.testing.assert_array_equal(info0["raw_obs"], ref_obs_list[0])
                traj_s = [s_obs]
                traj_r = []
                for idx, a in enumerate(actions):
                    s_next, r, term, trunc, info = env.step(a)
                    self.assertFalse(term)
                    self.assertEqual(trunc, idx == n_steps - 1)
                    np.testing.assert_array_equal(info["raw_obs"], ref_obs_list[idx + 1])
                    self.assertEqual(r, ref_rewards[idx])
                    traj_s.append(s_next)
                    traj_r.append(r)
                run_trajectories.append((traj_s, traj_r))

            # Run 1 and Run 2 after reset() must be bit-for-bit identical
            self.assertEqual(run_trajectories[0][1], run_trajectories[1][1])
            for o1, o2 in zip(run_trajectories[0][0], run_trajectories[1][0]):
                np.testing.assert_array_equal(o1.global_features, o2.global_features)
                np.testing.assert_array_equal(o1.plant_features, o2.plant_features)
                np.testing.assert_array_equal(o1.ahu_features, o2.ahu_features)
                np.testing.assert_array_equal(o1.zone_features, o2.zone_features)

    def test_smoke_with_frozen_policies_v7_v9_v10(self):
        building, weather = "building_train_8", "phoenix_4"
        for pid in ("v_7", "v_9", "v_10"):
            with self.subTest(policy=pid):
                with SmartBuildingMLRLEnv(
                    building=building,
                    weather=weather,
                    max_steps=6,
                    occupancy_seed=17321,
                    random_seed=42,
                ) as env:
                    cls = load_policy_class(pid, repo_root=ROOT, verify_interface=True)
                    policy = cls(env.building_meta_data, env.action_spec)
                    _, info = env.reset()
                    raw_obs = info["raw_obs"]
                    for step_i in range(6):
                        raw_act = policy.get_action(raw_obs)
                        # Verify round-trip encode -> decode preserves frozen policy action exactly
                        encoded = env.action_codec.encode(raw_act)
                        decoded = env.action_codec.decode(encoded)
                        np.testing.assert_allclose(
                            decoded["continuous_action"],
                            np.asarray(raw_act["continuous_action"], dtype=np.float32),
                            atol=1e-6,
                        )
                        np.testing.assert_array_equal(
                            decoded["discrete_action"],
                            np.asarray(raw_act["discrete_action"], dtype=np.int32),
                        )
                        s_next, rew, term, trunc, info = env.step(encoded)
                        self.assertTrue(np.isfinite(rew))
                        self.assertFalse(term)
                        self.assertEqual(trunc, step_i == 5)
                        for arr in (
                            s_next.global_features,
                            s_next.plant_features,
                            s_next.ahu_features,
                            s_next.zone_features,
                        ):
                            self.assertTrue(np.all(np.isfinite(arr)))
                        raw_obs = info["raw_obs"]

    def test_kaggle_transfer_policy_occupancy_parity_with_wrapper(self):
        """Verify TransferPolicy using raw evaluate.create_building_meta_data matches wrapper features."""
        os.environ["MPLBACKEND"] = "Agg"
        from absl import logging
        import gin
        from smart_buildings import evaluate
        from ml_rl.envs.action_codec import HybridActionCodec
        from ml_rl.envs.representation import CausalObservationExtractor

        logging.set_verbosity(logging.ERROR)
        cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"

        # 1. Official evaluate.py / Kaggle TransferPolicy path (metadata lacks occupancy_normalization_constant)
        random.seed(42)
        np.random.seed(42)
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(cfg_dir / "config.gin"))
            gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", 17321)
        raw_env = evaluate.hybrid_action_environment.HybridActionEnvironment()
        raw_env.metrics_path = None
        raw_env._occupancy_normalization_constant = 125.0  # mirrors evaluate.py:731
        raw_meta = evaluate.create_building_meta_data(raw_env, cfg_dir)
        self.assertNotIn("occupancy_normalization_constant", raw_meta)
        kaggle_codec = HybridActionCodec(raw_meta, raw_env.action_spec())
        kaggle_ext = CausalObservationExtractor(raw_meta, action_codec=kaggle_codec)

        raw_o0, _ = raw_env.reset()
        k_obs0 = kaggle_ext.extract(np.asarray(raw_o0, dtype=np.float32), prev_action=None)
        zero_raw = kaggle_codec.decode(kaggle_codec.zero_action(ahu_on=1, plant_on=1))
        raw_o1, _, _, _, _ = raw_env.step(zero_raw)
        k_obs1 = kaggle_ext.extract(np.asarray(raw_o1, dtype=np.float32), prev_action=zero_raw)
        del raw_env, raw_meta
        gc.collect()

        # 2. Training wrapper path
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="atlanta_2",
            max_steps=2,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            w_obs0, _ = env.reset()
            w_obs1, _, _, _, _ = env.step(zero_raw)
            np.testing.assert_array_equal(w_obs0.global_features, k_obs0.global_features)
            np.testing.assert_array_equal(w_obs1.global_features, k_obs1.global_features)
            np.testing.assert_array_equal(w_obs1.zone_features, k_obs1.zone_features)


if __name__ == "__main__":
    unittest.main()
