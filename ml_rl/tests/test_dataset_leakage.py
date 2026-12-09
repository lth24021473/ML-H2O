"""Unit tests for strict training-only data leakage protection in offline collection."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.collector import assert_allowed_training_scenario
from ml_rl.eval.splits import LeakageError


class DatasetLeakageTests(unittest.TestCase):
    def test_accepts_valid_training_set_scenarios(self):
        info = assert_allowed_training_scenario("building_train_1", "fairbanks_1")
        self.assertEqual(info["split"], "training_set")
        self.assertEqual(info["building_seed"], 0)

        info2 = assert_allowed_training_scenario("building_train_5", "denver_3")
        self.assertEqual(info2["split"], "training_set")
        self.assertEqual(info2["building_seed"], 4007)

    def test_rejects_fast_dev_validation_dev_ood_and_strict_final_ood(self):
        forbidden = [
            ("building_train_8", "fairbanks_8"),   # fast_dev & validation_set
            ("building_train_7", "singapore_6"),   # fast_dev & validation_set
            ("building_train_7", "denver_5"),      # validation_set
            ("building_ood_5101", "denver_1"),     # dev_ood
            ("building_ood_5102", "minneapolis_6"),  # dev_ood
            ("building_ood_9502", "fairbanks_3"),  # strict_final_ood
            ("building_ood_9505", "singapore_5"),  # strict_final_ood
        ]
        for b, w in forbidden:
            with self.subTest(building=b, weather=w):
                with self.assertRaises(LeakageError):
                    assert_allowed_training_scenario(b, w)

    def test_rejects_ad_hoc_cross_product_and_holdout_weather_reuse(self):
        # Training building paired with a validation weather strip -> MUST fail
        with self.assertRaises(LeakageError):
            assert_allowed_training_scenario("building_train_1", "fairbanks_8")

        # Training building paired with a strict_final_ood weather strip -> MUST fail
        with self.assertRaises(LeakageError):
            assert_allowed_training_scenario("building_train_1", "fairbanks_3")

        # Validation building paired with a training weather strip -> MUST fail
        with self.assertRaises(LeakageError):
            assert_allowed_training_scenario("building_train_7", "fairbanks_1")

        # Unregistered procedural building -> MUST fail
        with self.assertRaises(LeakageError):
            assert_allowed_training_scenario("building_proc_1001", "fairbanks_1")

    def test_rejects_aliased_config_dir_with_holdout_weather_or_mismatched_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Alias folder claiming to be building_train_1/fairbanks_1 but containing fairbanks_8 (2023-10-22)
            bad_w_dir = Path(tmp) / "building_train_1" / "fairbanks_1"
            bad_w_dir.mkdir(parents=True)
            (bad_w_dir / "config.gin").write_text(
                "weather_csv_path = 'smart_buildings/weather/csv/fairbanks.csv'\n"
                "start_timestamp = '2023-10-22 06:00'\n"
                "num_days_in_episode = 30\n",
                encoding="utf-8",
            )
            with self.assertRaises(LeakageError):
                assert_allowed_training_scenario(
                    "building_train_1", "fairbanks_1", config_dir=bad_w_dir
                )

            # Alias folder with wrong building seed in config.yaml
            bad_s_dir = Path(tmp) / "seed_mismatch" / "fairbanks_1"
            bad_s_dir.mkdir(parents=True)
            (bad_s_dir / "config.gin").write_text(
                "weather_csv_path = 'smart_buildings/weather/csv/fairbanks.csv'\n"
                "start_timestamp = '2023-01-01 06:00'\n"
                "num_days_in_episode = 30\n",
                encoding="utf-8",
            )
            (bad_s_dir / "config.yaml").write_text("seed: 9502\n", encoding="utf-8")
            with self.assertRaises(LeakageError):
                assert_allowed_training_scenario(
                    "building_train_1", "fairbanks_1", config_dir=bad_s_dir
                )


if __name__ == "__main__":
    unittest.main()
