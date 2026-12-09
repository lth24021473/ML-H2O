"""Live-simulator integration tests for offline trajectory collection, parity, and exploration."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.collector import ExplorationConfig, collect_dataset
from ml_rl.data.dataset import OfflineTrajectoryDataset
from ml_rl.data.validator import validate_and_summarize_dataset
from ml_rl.eval.benchmark import evaluate_single_scenario


class DatasetIntegrationTests(unittest.TestCase):
    def test_live_expert_collection_matches_official_evaluator_reward_parity(self):
        steps = 6
        plan = [
            {"building": "building_train_1", "weather": "fairbanks_1", "teacher": "v_9", "climate": "cold"},
            {"building": "building_train_4", "weather": "singapore_3", "teacher": "v_9", "climate": "hot_humid"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live_expert"
            manifest = collect_dataset(
                dataset_id="live_expert_parity",
                episodes_plan=plan,
                output_dir=out_dir,
                episode_steps=steps,
                occupancy_seed=17321,
                random_seed=42,
                min_available_ram_mb=100.0,
            )
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["completed_episodes"], 2)

            report = validate_and_summarize_dataset(out_dir)
            self.assertTrue(report["passed"])
            self.assertEqual(report["total_transitions"], 12)

            # Verify exact reward parity with official single-scenario evaluator on building_train_1
            ref = evaluate_single_scenario(
                policy_id="v_9",
                building="building_train_1",
                weather="fairbanks_1",
                steps=steps,
                occupancy_seed=17321,
                random_seed=42,
            )
            ds = OfflineTrajectoryDataset(out_dir)
            ep0 = ds.get_episode(0)
            self.assertAlmostEqual(
                float(np.sum(ep0.reward)), float(ref["total_reward"]), places=5
            )
            self.assertAlmostEqual(
                float(np.mean(ep0.comfort_loss)), float(ref["comfort_loss"]), places=6
            )
            self.assertAlmostEqual(
                float(np.mean(ep0.energy_cost)), float(ref["energy_cost"]), places=6
            )
            self.assertAlmostEqual(
                float(np.mean(ep0.carbon_cost)), float(ref["carbon_cost"]), places=6
            )

            # Verify streaming padded & graph batches across variable sizes (K=4,V=39 and K=6,V=54)
            pb = next(ds.iter_transition_batches(batch_size=12, collate="padded"))
            self.assertEqual(pb["obs_ahu"].shape, (12, 6, 22))
            self.assertEqual(pb["obs_zone"].shape, (12, 54, 20))
            gb = next(ds.iter_transition_batches(batch_size=12, collate="graph"))
            self.assertEqual(gb["obs_ahu"].shape[0], 6 * 4 + 6 * 6)
            self.assertEqual(gb["obs_zone"].shape[0], 6 * 39 + 6 * 54)

    def test_live_controlled_exploration_separates_teacher_and_executed_actions(self):
        steps = 6
        exp_cfg = ExplorationConfig(
            enabled=True,
            ou_theta=0.25,
            max_action_delta=0.30,
            discrete_flip_prob=0.0,
            ahu_temp_std=0.08,
            ahu_pressure_std=0.08,
            ahu_recirc_std=0.05,
            plant_water_std=0.08,
            plant_dp_std=0.05,
            zone_damper_std=0.08,
            zone_reheat_std=0.05,
        )
        plan = [
            {"building": "building_train_1", "weather": "phoenix_5", "teacher": "v_9", "climate": "hot_dry"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live_explore"
            manifest = collect_dataset(
                dataset_id="live_explore_check",
                episodes_plan=plan,
                output_dir=out_dir,
                episode_steps=steps,
                occupancy_seed=17321,
                random_seed=42,
                exploration=exp_cfg,
                min_available_ram_mb=100.0,
            )
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["dataset_kind"], "exploratory")

            report = validate_and_summarize_dataset(out_dir)
            self.assertTrue(report["passed"])
            self.assertEqual(report["dataset_kind"], "exploratory")

            ds = OfflineTrajectoryDataset(out_dir)
            ep = ds.get_episode(0)
            self.assertTrue(ep.is_exploratory)
            self.assertIsNotNone(ep.teacher_zone_continuous)
            # Executed continuous actions differ from unperturbed teacher actions
            self.assertFalse(np.allclose(ep.zone_continuous, ep.teacher_zone_continuous))


if __name__ == "__main__":
    unittest.main()
