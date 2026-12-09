"""Unit tests for 6-tier data splits and multi-dimensional leakage detection."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl import DEFAULT_SPLITS_PATH
from ml_rl.eval.splits import (
    LeakageError,
    get_procedural_building_status,
    load_splits_manifest,
    materialize_scenario,
    verify_no_data_leakage,
    verify_procedural_floor_areas,
)


class SplitLeakageTests(unittest.TestCase):
    def test_live_splits_manifest_passes_all_leakage_checks(self):
        report = verify_no_data_leakage(DEFAULT_SPLITS_PATH)
        self.assertTrue(report["passed"])
        self.assertEqual(report["split_counts"]["training_set"], 20)
        self.assertEqual(report["split_counts"]["fast_dev"], 4)
        self.assertEqual(report["split_counts"]["validation_set"], 10)
        self.assertEqual(report["split_counts"]["dev_ood"], 6)
        self.assertEqual(report["split_counts"]["strict_final_ood"], 8)
        self.assertEqual(report["split_counts"]["full_official_training_benchmark"], 30)
        self.assertEqual(report["unique_building_seeds"], report["building_count"])
        self.assertEqual(report["unique_building_geometries"], report["building_count"])

    def _write_mutated(self, mutator) -> Path:
        raw = yaml.safe_load(DEFAULT_SPLITS_PATH.read_text(encoding="utf-8"))
        mutator(raw)
        tmp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in tmp_dir.glob("*")] and tmp_dir.rmdir())
        out = tmp_dir / "splits.yaml"
        out.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return out

    def test_detects_building_overlap_between_train_and_val(self):
        def mutate(d):
            d["splits"]["validation_set"]["scenarios"][0]["building"] = "building_train_1"

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError):
            verify_no_data_leakage(bad)

    def test_all_declared_procedural_buildings_pass_floor_area_check(self):
        report = verify_procedural_floor_areas(DEFAULT_SPLITS_PATH)
        self.assertEqual(
            set(report.keys()),
            {
                "building_ood_5101",
                "building_ood_5102",
                "building_ood_9502",
                "building_ood_9504",
                "building_ood_9505",
                "building_ood_9506",
            },
        )
        for info in report.values():
            self.assertTrue(info["floor_area_valid"])

    def test_dev_ood_procedural_materialization_reproduces_on_clean_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen_root = Path(tmp) / "gen"
            cfg_dir = materialize_scenario(
                "building_ood_5101",
                "denver_1",
                generated_scenarios_dir=gen_root,
                splits_path=DEFAULT_SPLITS_PATH,
            )
            self.assertTrue((cfg_dir / "config.gin").is_file())
            self.assertTrue((cfg_dir / "floor_plan.npy").is_file())
            self.assertTrue((cfg_dir / "zone_map.npy").is_file())
            status = get_procedural_building_status(
                splits_path=DEFAULT_SPLITS_PATH,
                generated_scenarios_dir=gen_root,
            )
            self.assertTrue(status["building_ood_5101"]["generated_on_disk"])
            self.assertFalse(status["building_ood_9502"]["generated_on_disk"])

    def test_detects_weather_time_window_leakage_between_splits(self):
        def mutate(d):
            # Reuse a training weather strip inside strict_final_ood
            d["splits"]["strict_final_ood"]["scenarios"][0]["weather"] = "fairbanks_1"

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError) as ctx:
            verify_no_data_leakage(bad)
        self.assertIn("Weather time-window leakage", str(ctx.exception))

    def test_detects_duplicate_procedural_building_seed(self):
        def mutate(d):
            d["procedural_buildings"]["building_ood_9502"]["seed"] = 5101

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError) as ctx:
            verify_no_data_leakage(bad)
        self.assertIn("Duplicate building seed", str(ctx.exception))

    def test_detects_ood_seed_inside_procedural_training_range(self):
        def mutate(d):
            d["procedural_buildings"]["building_ood_9502"]["seed"] = 1234

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError) as ctx:
            verify_no_data_leakage(bad)
        self.assertIn("procedural_training_range", str(ctx.exception))

    def test_detects_unlocked_strict_final_ood(self):
        def mutate(d):
            d["splits"]["strict_final_ood"]["allowed_for_tuning"] = True

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError):
            verify_no_data_leakage(bad)

    def test_all_declared_procedural_buildings_pass_floor_area_check(self):
        report = verify_procedural_floor_areas(DEFAULT_SPLITS_PATH)
        self.assertEqual(
            set(report.keys()),
            {
                "building_ood_5101",
                "building_ood_5102",
                "building_ood_9502",
                "building_ood_9504",
                "building_ood_9505",
                "building_ood_9506",
            },
        )
        for info in report.values():
            self.assertTrue(info["floor_area_valid"])

    def test_dev_ood_procedural_materialization_reproduces_on_clean_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen_root = Path(tmp) / "gen"
            cfg_dir = materialize_scenario(
                "building_ood_5101",
                "denver_1",
                generated_scenarios_dir=gen_root,
                splits_path=DEFAULT_SPLITS_PATH,
            )
            self.assertTrue((cfg_dir / "config.gin").is_file())
            self.assertTrue((cfg_dir / "floor_plan.npy").is_file())
            self.assertTrue((cfg_dir / "zone_map.npy").is_file())
            status = get_procedural_building_status(
                splits_path=DEFAULT_SPLITS_PATH,
                generated_scenarios_dir=gen_root,
            )
            self.assertTrue(status["building_ood_5101"]["generated_on_disk"])
            self.assertFalse(status["building_ood_9502"]["generated_on_disk"])

    def test_detects_fast_dev_outside_validation_set(self):
        def mutate(d):
            d["splits"]["fast_dev"]["scenarios"][0] = {
                "building": "building_train_1",
                "weather": "fairbanks_1",
                "climate": "cold",
            }

        bad = self._write_mutated(mutate)
        with self.assertRaises(LeakageError):
            verify_no_data_leakage(bad)

    def test_all_declared_procedural_buildings_pass_floor_area_check(self):
        report = verify_procedural_floor_areas(DEFAULT_SPLITS_PATH)
        self.assertEqual(
            set(report.keys()),
            {
                "building_ood_5101",
                "building_ood_5102",
                "building_ood_9502",
                "building_ood_9504",
                "building_ood_9505",
                "building_ood_9506",
            },
        )
        for info in report.values():
            self.assertTrue(info["floor_area_valid"])

    def test_dev_ood_procedural_materialization_reproduces_on_clean_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen_root = Path(tmp) / "gen"
            cfg_dir = materialize_scenario(
                "building_ood_5101",
                "denver_1",
                generated_scenarios_dir=gen_root,
                splits_path=DEFAULT_SPLITS_PATH,
            )
            self.assertTrue((cfg_dir / "config.gin").is_file())
            self.assertTrue((cfg_dir / "floor_plan.npy").is_file())
            self.assertTrue((cfg_dir / "zone_map.npy").is_file())
            status = get_procedural_building_status(
                splits_path=DEFAULT_SPLITS_PATH,
                generated_scenarios_dir=gen_root,
            )
            self.assertTrue(status["building_ood_5101"]["generated_on_disk"])
            self.assertFalse(status["building_ood_9502"]["generated_on_disk"])


if __name__ == "__main__":
    unittest.main()
