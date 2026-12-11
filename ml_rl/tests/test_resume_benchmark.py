"""Unit tests for resumable benchmark execution, RAM guards, and lock enforcement."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.eval.benchmark import run_benchmark
from ml_rl.experiments.logger import ExperimentError


class ResumeBenchmarkTests(unittest.TestCase):
    def test_scenario_selection_rejects_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split_name in ("training_set", "fast_dev"):
                with self.subTest(split_name=split_name), self.assertRaisesRegex(
                    ExperimentError, "subset of training_set"
                ):
                    run_benchmark(
                        experiment_id="training_selection",
                        split_name=split_name,
                        training_scenarios=["building_train_8/phoenix_4"],
                        policy_ids=["v_11_physics"],
                        output_dir=Path(tmp),
                        steps=288,
                    )

    def test_validation_selection_excludes_fast_dev_and_logs_manifest_order(self):
        cold = "building_train_7/fairbanks_7"
        hot = "building_train_8/singapore_7"
        with tempfile.TemporaryDirectory() as tmp:
            common = {
                "experiment_id": "validation_selection",
                "policy_ids": ["v_7"],
                "output_dir": Path(tmp),
                "steps": 288,
            }
            for split, selected, error in (
                ("validation_set", [cold, "building_train_8/phoenix_4"], "outside fast_dev"),
                ("validation_set", ["building_train_1/phoenix_5"], "outside fast_dev"),
                ("validation_set", [], "outside fast_dev"),
                ("training_set", [cold], "requires split validation_set"),
                ("fast_dev", [cold], "requires split validation_set"),
                ("strict_final_ood", [cold], "LOCKED"),
            ):
                with self.subTest(split=split, selected=selected), self.assertRaisesRegex(
                    ExperimentError, error
                ):
                    run_benchmark(split_name=split, validation_scenarios=selected, **common)

            policy_meta = {"source_sha256": "source", "policy_config_sha256": "config"}
            with patch("ml_rl.eval.benchmark.ExperimentLogger") as logger_type, patch(
                "ml_rl.eval.benchmark.resolve_policy_metadata", return_value=policy_meta
            ):
                logger_type.return_value.load_completed_record.return_value = {"benchmark_score": 0.0}
                run_benchmark(split_name="validation_set", validation_scenarios=[hot, cold], **common)
                self.assertEqual(
                    logger_type.call_args.kwargs["expected_scenarios"],
                    [("building_train_7", "fairbanks_7"), ("building_train_8", "singapore_7")],
                )

    def test_resume_skips_completed_and_finishes_remaining_scenarios(self):
        calls: list[tuple[str, str, str]] = []

        def fake_eval(*, policy_id, building, weather, steps, occupancy_seed, random_seed, scenarios_dir):
            calls.append((policy_id, building, weather))
            return {
                "episode_steps": steps,
                "total_reward": -10.0,
                "comfort_loss": 0.001,
                "energy_cost": 0.002,
                "carbon_cost": 0.002,
                "mean_per_step_reward": -0.005,
                "benchmark_score": 0.005,
                "wall_clock_runtime_s": 0.1,
                "policy_inference_ms": 0.2,
                "policy_inference_p95_ms": 0.3,
                "simulation_ms": 0.4,
                "peak_ram_mb": 250.0,
                "system_avail_ram_mb": 2000.0,
                "num_zones": 30,
                "num_ahus": 3,
            }

        # Simulate RAM dropping below threshold after 2 completed scenarios
        ram_readings = [
            {"peak_ram_mb": 200.0, "system_avail_ram_mb": 1000.0},
            {"peak_ram_mb": 210.0, "system_avail_ram_mb": 1000.0},
            {"peak_ram_mb": 220.0, "system_avail_ram_mb": 100.0},  # triggers safe stop
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "resume_exp"
            with patch("ml_rl.eval.benchmark.get_memory_stats_mb", side_effect=ram_readings):
                first = run_benchmark(
                    experiment_id="resume_exp",
                    split_name="fast_dev",
                    policy_ids=["v_7"],
                    output_dir=out,
                    steps=288,
                    workers=1,
                    resume=False,
                    min_available_ram_mb=250.0,
                    evaluator_fn=fake_eval,
                )
            self.assertEqual(first["status"], "interrupted")
            self.assertEqual(first["policies"]["v_7"]["completed_scenarios"], 2)
            self.assertEqual(len(calls), 2)

            # Resume with plenty of RAM -> only remaining 2 scenarios run
            with patch(
                "ml_rl.eval.benchmark.get_memory_stats_mb",
                return_value={"peak_ram_mb": 250.0, "system_avail_ram_mb": 2000.0},
            ):
                second = run_benchmark(
                    experiment_id="resume_exp",
                    split_name="fast_dev",
                    policy_ids=["v_7"],
                    output_dir=out,
                    steps=288,
                    workers=1,
                    resume=True,
                    min_available_ram_mb=250.0,
                    evaluator_fn=fake_eval,
                )
            self.assertEqual(second["status"], "completed")
            self.assertEqual(second["policies"]["v_7"]["completed_scenarios"], 4)
            self.assertEqual(len(calls), 4)
            self.assertFalse(second["is_valid_full_official_benchmark"])

            # Resume with mismatched steps must fail loudly
            with self.assertRaises(ExperimentError):
                run_benchmark(
                    experiment_id="resume_exp",
                    split_name="fast_dev",
                    policy_ids=["v_7"],
                    output_dir=out,
                    steps=2016,
                    workers=1,
                    resume=True,
                    evaluator_fn=fake_eval,
                )

    def test_strict_final_ood_is_locked_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ExperimentError):
                run_benchmark(
                    experiment_id="ood_lock_test",
                    split_name="strict_final_ood",
                    policy_ids=["v_7"],
                    output_dir=Path(tmp) / "ood",
                    steps=288,
                    workers=1,
                )

    def test_multi_worker_is_rejected_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ExperimentError):
                run_benchmark(
                    experiment_id="mw_test",
                    split_name="fast_dev",
                    policy_ids=["v_7"],
                    output_dir=Path(tmp) / "mw",
                    steps=288,
                    workers=4,
                )


if __name__ == "__main__":
    unittest.main()
