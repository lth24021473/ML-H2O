"""Unit tests for teacher governance, exploration interface, resume collection, and streaming reader."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.collector import (
    ActionExplorer,
    CollectionError,
    ExplorationConfig,
    collect_dataset,
    main,
    official_expert_plan,
    resolve_verified_teacher,
)
from ml_rl.data.dataset import OfflineTrajectoryDataset
from ml_rl.data.validator import validate_and_summarize_dataset
from ml_rl.envs.action_codec import StructuredAction
from ml_rl.eval.splits import get_split_scenarios
from ml_rl.tests.test_dataset_schema import make_valid_trajectory


class DatasetCollectorTests(unittest.TestCase):
    def test_official_preset_uses_the_training_split_and_fixed_protocol(self):
        spec, plan = official_expert_plan()
        self.assertEqual(len(plan), 20)
        self.assertEqual(
            [{k: v for k, v in row.items() if k != "teacher"} for row in plan],
            get_split_scenarios("training_set"),
        )
        self.assertEqual({row["teacher"] for row in plan}, {"v_9"})
        self.assertEqual(spec["episode_steps"] * len(plan), 40320)
        with mock.patch(
            "ml_rl.data.collector.collect_dataset",
            return_value={"status": "completed", "completed_episodes": 20, "expected_episode_count": 20},
        ) as collect:
            self.assertEqual(main(["--preset", "expert_7d", "--resume"]), 0)
            args = collect.call_args.kwargs
            self.assertEqual(args["dataset_id"], "train_bc_v9_7d")
            self.assertEqual((args["workers"], args["occupancy_seed"], args["random_seed"]), (1, 17321, 42))
            self.assertFalse(args["exploration"].enabled)
            self.assertTrue(args["resume"])
        with self.assertRaises(SystemExit):
            main(["--dataset-id", "train_bc_v9_7d"])
        with self.assertRaises(SystemExit):
            main(["--preset", "expert_7d", "--steps", "288"])

    def test_teacher_governance_allows_frozen_physics_and_rejects_legacy_ml(self):
        for ok_tid in ("v_9", "v_7", "pid_water"):
            meta = resolve_verified_teacher(ok_tid)
            self.assertEqual(meta["policy_id"], ok_tid)
            self.assertTrue(len(meta["source_sha256"]) == 64)

        for bad_tid in ("v_8", "v_10", "v10_all", "v8_ml", "unknown_policy"):
            with self.subTest(bad_teacher=bad_tid):
                with self.assertRaises(CollectionError):
                    resolve_verified_teacher(bad_tid)

    def test_controlled_exploration_bounds_slew_limit_and_teacher_preservation(self):
        cfg = ExplorationConfig(
            enabled=True,
            ou_theta=0.3,
            max_action_delta=0.2,
            discrete_flip_prob=0.0,
            ahu_temp_std=0.1,
            ahu_pressure_std=0.1,
            ahu_recirc_std=0.05,
            plant_water_std=0.1,
            plant_dp_std=0.05,
            zone_damper_std=0.1,
            zone_reheat_std=0.05,
        )
        explorer = ActionExplorer(cfg, seed=123)
        teacher = StructuredAction(
            ahu_discrete=np.array([1, 1], dtype=np.int32),
            plant_discrete=1,
            ahu_continuous=np.zeros((2, 3), dtype=np.float32),
            plant_continuous=np.array([0.8, -0.8], dtype=np.float32),
            zone_continuous=np.zeros((4, 2), dtype=np.float32),
        )
        teacher_copy_ahu = teacher.ahu_continuous.copy()
        prev = None
        any_diff = False
        for _ in range(15):
            executed = explorer.perturb(teacher)
            # Teacher action is never mutated
            np.testing.assert_array_equal(teacher.ahu_continuous, teacher_copy_ahu)
            # Executed action remains strictly bounded and discrete unchanged
            np.testing.assert_array_equal(executed.ahu_discrete, teacher.ahu_discrete)
            self.assertEqual(executed.plant_discrete, teacher.plant_discrete)
            self.assertTrue(np.all(np.abs(executed.ahu_continuous) <= 1.0))
            self.assertTrue(np.all(np.abs(executed.plant_continuous) <= 1.0))
            self.assertTrue(np.all(np.abs(executed.zone_continuous) <= 1.0))
            if not np.allclose(executed.ahu_continuous, teacher.ahu_continuous):
                any_diff = True
            if prev is not None:
                self.assertLessEqual(
                    float(np.max(np.abs(executed.ahu_continuous - prev.ahu_continuous))),
                    0.2 + 1e-5,
                )
            prev = executed
        self.assertTrue(any_diff)

    def test_interrupted_collection_resumes_and_streams_variable_size_batches(self):
        plan = [
            {"building": "building_train_1", "weather": "fairbanks_1", "teacher": "v_9", "climate": "cold"},
            {"building": "building_train_4", "weather": "singapore_3", "teacher": "v_9", "climate": "hot_humid"},
            {"building": "building_train_5", "weather": "denver_3", "teacher": "v_7", "climate": "transitional"},
        ]
        dims = {
            "building_train_1": (4, 10, 0),
            "building_train_4": (6, 14, 3001),
            "building_train_5": (8, 18, 4007),
        }
        calls: list[tuple[str, str, str]] = []

        def fake_runner(
            *,
            building,
            weather,
            teacher_policy_id,
            steps,
            occupancy_seed,
            random_seed,
            exploration,
            **kwargs,
        ):
            calls.append((building, weather, teacher_policy_id))
            K, V, b_seed = dims[building]
            traj = make_valid_trajectory(
                T=steps, K=K, V=V, is_exploratory=exploration.enabled, seed=b_seed + steps
            )
            return traj, {
                "split": "training_set",
                "building_seed": b_seed,
                "num_ahus": K,
                "num_zones": V,
                "runtime_seconds": 0.2,
                "peak_ram_mb": 420.0,
                "mean_benchmark_score": float(-np.mean(traj.reward)),
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ds_resume"
            # Reject multi-worker
            with self.assertRaises(CollectionError):
                collect_dataset(
                    dataset_id="ds_resume",
                    episodes_plan=plan,
                    output_dir=out_dir,
                    episode_steps=10,
                    workers=2,
                    episode_runner_fn=fake_runner,
                )

            # Simulate RAM drop before episode 2 -> interrupts cleanly after episode 1
            mem_seq = [
                {"system_avail_ram_mb": 3000.0, "peak_ram_mb": 420.0},
                {"system_avail_ram_mb": 100.0, "peak_ram_mb": 420.0},
            ]
            with mock.patch("ml_rl.data.collector.get_memory_stats_mb", side_effect=mem_seq):
                m1 = collect_dataset(
                    dataset_id="ds_resume",
                    episodes_plan=plan,
                    output_dir=out_dir,
                    episode_steps=10,
                    episode_runner_fn=fake_runner,
                )
            self.assertEqual(m1["status"], "interrupted")
            self.assertEqual(m1["completed_episodes"], 1)
            self.assertEqual(len(calls), 1)

            # Simulate interruption after record.json is committed but before
            # the top-level manifest incorporates it. Resume must repair it.
            m1["episodes"].clear()
            (out_dir / "manifest.json").write_text(json.dumps(m1), encoding="utf-8")

            # Resume with ample RAM -> skips episode 1 and finishes episodes 2 & 3
            with mock.patch(
                "ml_rl.data.collector.get_memory_stats_mb",
                return_value={"system_avail_ram_mb": 4000.0, "peak_ram_mb": 450.0},
            ):
                m2 = collect_dataset(
                    dataset_id="ds_resume",
                    episodes_plan=plan,
                    output_dir=out_dir,
                    episode_steps=10,
                    resume=True,
                    episode_runner_fn=fake_runner,
                )
            self.assertEqual(m2["status"], "completed")
            self.assertEqual(m2["completed_episodes"], 3)
            self.assertEqual(len(calls), 3)

            # A verified, completed resume is a no-op, including manifest SHA.
            complete_manifest = (out_dir / "manifest.json").read_bytes()
            m3 = collect_dataset(
                dataset_id="ds_resume",
                episodes_plan=plan,
                output_dir=out_dir,
                episode_steps=10,
                resume=True,
                episode_runner_fn=fake_runner,
            )
            self.assertEqual(m3["status"], "completed")
            self.assertEqual(len(calls), 3)
            self.assertEqual((out_dir / "manifest.json").read_bytes(), complete_manifest)

            # Full dataset validator passes and produces statistics
            report = validate_and_summarize_dataset(out_dir)
            self.assertTrue(report["passed"])
            self.assertEqual(report["total_transitions"], 30)
            self.assertEqual(report["total_ahu_samples"], 10 * (4 + 6 + 8))
            self.assertEqual(report["total_zone_samples"], 10 * (10 + 14 + 18))

            # Streaming reader produces both padded & graph batches across variable (K, V)
            ds = OfflineTrajectoryDataset(out_dir)
            self.assertEqual(len(ds), 3)
            self.assertEqual(ds.total_transitions, 30)

            padded_batches = list(ds.iter_transition_batches(batch_size=12, collate="padded"))
            self.assertEqual(sum(b["reward"].shape[0] for b in padded_batches), 30)
            # First batch spans ep1 (K=4,V=10) + 2 samples of ep2 (K=6,V=14) -> padded to K=6, V=14
            b0 = padded_batches[0]
            self.assertEqual(b0["obs_ahu"].shape, (12, 6, 22))
            self.assertEqual(b0["obs_zone"].shape, (12, 14, 20))
            self.assertEqual(int(b0["ahu_mask"][0].sum()), 4)
            self.assertEqual(int(b0["ahu_mask"][11].sum()), 6)

            graph_batches = list(ds.iter_transition_batches(batch_size=12, collate="graph"))
            self.assertEqual(sum(b["reward"].shape[0] for b in graph_batches), 30)
            g0 = graph_batches[0]
            self.assertEqual(g0["obs_ahu"].shape[0], 10 * 4 + 2 * 6)
            self.assertEqual(g0["obs_zone"].shape[0], 10 * 10 + 2 * 14)
            self.assertTrue(np.all(g0["zone_to_ahu"] < g0["obs_ahu"].shape[0]))


if __name__ == "__main__":
    unittest.main()
