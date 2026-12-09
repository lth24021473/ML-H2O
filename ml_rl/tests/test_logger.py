"""Unit tests for ExperimentLogger reproducibility, non-overwrite, and validity rules."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.experiments.logger import ExperimentError, ExperimentLogger


def _sample_record(
    *,
    exp_id: str,
    pid: str,
    sha: str,
    manifest_sha: str,
    building: str,
    weather: str,
    steps: int,
    status: str = "completed",
) -> dict:
    return {
        "experiment_id": exp_id,
        "git_commit": "deadbeef",
        "policy_id": pid,
        "policy_source_sha256": sha,
        "dataset_manifest_sha256": manifest_sha,
        "configuration": {"workers": 1},
        "random_seed": 42,
        "occupancy_seed": 17321,
        "building": building,
        "weather": weather,
        "episode_steps": steps,
        "total_reward": -10.0,
        "comfort_loss": 0.001,
        "energy_cost": 0.002,
        "carbon_cost": 0.002,
        "mean_per_step_reward": -0.005,
        "benchmark_score": 0.005,
        "wall_clock_runtime_s": 1.2,
        "policy_inference_ms": 0.5,
        "peak_ram_mb": 300.0,
        "status": status,
        "conclusion": None,
    }


class ExperimentLoggerTests(unittest.TestCase):
    def test_refuses_to_overwrite_existing_experiment_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "exp1"
            kwargs = dict(
                experiment_id="exp1",
                output_dir=out,
                split_name="fast_dev",
                dataset_manifest_sha256="abc",
                expected_scenarios=[("b8", "atlanta_1")],
                policies={"v_7": {"source_sha256": "sha7"}},
                episode_steps=2016,
                random_seed=42,
                occupancy_seed=17321,
            )
            ExperimentLogger(**kwargs)
            with self.assertRaises(ExperimentError):
                ExperimentLogger(**kwargs, resume=False)

    def test_rejects_incomplete_record_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = ExperimentLogger(
                experiment_id="exp_bad_rec",
                output_dir=Path(tmp) / "exp",
                split_name="fast_dev",
                dataset_manifest_sha256="abc",
                expected_scenarios=[("b8", "atlanta_1")],
                policies={"v_7": {"source_sha256": "sha7"}},
                episode_steps=2016,
                random_seed=42,
                occupancy_seed=17321,
            )
            with self.assertRaises(ExperimentError):
                logger.log_scenario_result({"experiment_id": "exp_bad_rec", "status": "completed"})

    def test_partial_or_short_run_is_never_valid_full_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenarios = [(f"b{i}", f"w{i}") for i in range(30)]
            # 1. Wrong step count (2016 instead of 8640)
            logger_short = ExperimentLogger(
                experiment_id="exp_short",
                output_dir=Path(tmp) / "short",
                split_name="full_official_training_benchmark",
                dataset_manifest_sha256="msha",
                expected_scenarios=scenarios,
                policies={"v_7": {"source_sha256": "sha7"}},
                episode_steps=2016,
                random_seed=42,
                occupancy_seed=17321,
            )
            for b, w in scenarios:
                logger_short.log_scenario_result(
                    _sample_record(
                        exp_id="exp_short",
                        pid="v_7",
                        sha="sha7",
                        manifest_sha="msha",
                        building=b,
                        weather=w,
                        steps=2016,
                    )
                )
            s_short = logger_short.build_summary(status="completed")
            self.assertFalse(s_short["is_valid_full_official_benchmark"])

            # 2. Missing 1 scenario at 8640 steps -> marked interrupted & not valid full benchmark
            logger_partial = ExperimentLogger(
                experiment_id="exp_partial",
                output_dir=Path(tmp) / "partial",
                split_name="full_official_training_benchmark",
                dataset_manifest_sha256="msha",
                expected_scenarios=scenarios,
                policies={"v_7": {"source_sha256": "sha7"}},
                episode_steps=8640,
                random_seed=42,
                occupancy_seed=17321,
            )
            for b, w in scenarios[:29]:
                logger_partial.log_scenario_result(
                    _sample_record(
                        exp_id="exp_partial",
                        pid="v_7",
                        sha="sha7",
                        manifest_sha="msha",
                        building=b,
                        weather=w,
                        steps=8640,
                    )
                )
            s_partial = logger_partial.build_summary(status="completed")
            self.assertFalse(s_partial["is_valid_full_official_benchmark"])
            self.assertEqual(s_partial["status"], "interrupted")

            # 3. Complete 30/30 at 8640 steps -> valid full benchmark
            b_last, w_last = scenarios[29]
            logger_partial.log_scenario_result(
                _sample_record(
                    exp_id="exp_partial",
                    pid="v_7",
                    sha="sha7",
                    manifest_sha="msha",
                    building=b_last,
                    weather=w_last,
                    steps=8640,
                )
            )
            s_full = logger_partial.build_summary(status="completed")
            self.assertTrue(s_full["is_valid_full_official_benchmark"])
            self.assertEqual(s_full["status"], "completed")

    def test_resume_rejects_changes_in_policy_config_simulator_seed_dataset_or_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "exp_strict_resume"
            base = dict(
                experiment_id="exp_strict_resume",
                output_dir=out,
                split_name="fast_dev",
                dataset_manifest_sha256="manifest_v1",
                expected_scenarios=[("b8", "fairbanks_8")],
                policies={
                    "v_10": {
                        "source_sha256": "sha_v10",
                        "policy_config": {"use_ml_oat": 1, "use_ml_res": 0},
                    }
                },
                episode_steps=2016,
                random_seed=42,
                occupancy_seed=17321,
                configuration={"workers": 1, "min_available_ram_mb": 250, "splits_path": "a.yaml"},
                simulator_fingerprint="sim_fp_v1",
            )
            logger = ExperimentLogger(**base)
            logger.log_scenario_result(
                {
                    **_sample_record(
                        exp_id="exp_strict_resume",
                        pid="v_10",
                        sha="sha_v10",
                        manifest_sha="manifest_v1",
                        building="b8",
                        weather="fairbanks_8",
                        steps=2016,
                    ),
                    "policy_config_sha256": logger.policies["v_10"]["policy_config_sha256"],
                    "configuration": {"workers": 1, "min_available_ram_mb": 250, "splits_path": "a.yaml"},
                }
            )
            # Operational-only change (min_available_ram_mb) IS allowed and reuses completed record
            resumed_ok = ExperimentLogger(
                **{
                    **base,
                    "configuration": {
                        "workers": 1,
                        "min_available_ram_mb": 300,
                        "splits_path": "a.yaml",
                    },
                },
                resume=True,
            )
            self.assertIsNotNone(resumed_ok.load_completed_record("v_10", "b8", "fairbanks_8"))

            # Every semantic change MUST reject resume
            mutations = [
                ("policy_config", {"policies": {"v_10": {"source_sha256": "sha_v10", "policy_config": {"use_ml_oat": 1, "use_ml_res": 1}}}}),
                ("simulator_fingerprint", {"simulator_fingerprint": "sim_fp_v2"}),
                ("random_seed", {"random_seed": 99}),
                ("occupancy_seed", {"occupancy_seed": 99999}),
                ("dataset_manifest_sha256", {"dataset_manifest_sha256": "manifest_v2"}),
                ("episode_steps", {"episode_steps": 8640}),
                ("semantic_configuration", {"configuration": {"workers": 1, "min_available_ram_mb": 250, "splits_path": "b.yaml"}}),
            ]
            for label, override in mutations:
                with self.subTest(change=label):
                    with self.assertRaises(ExperimentError):
                        ExperimentLogger(**{**base, **override}, resume=True)


if __name__ == "__main__":
    unittest.main()
