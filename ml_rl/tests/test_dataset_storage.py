"""Unit tests for zero-pickle atomic NPZ storage, checksum integrity, and manifest resume."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.schema import DATASET_KIND_EXPERT, TRAJECTORY_SCHEMA_VERSION
from ml_rl.data.storage import (
    DatasetManifestStore,
    DatasetStorageError,
    compute_file_sha256,
    load_episode_npz,
    save_episode_npz,
)
from ml_rl.envs.representation import feature_contract_sha256
from ml_rl.tests.test_dataset_schema import make_valid_trajectory


class DatasetStorageTests(unittest.TestCase):
    def test_npz_round_trip_zero_pickle_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for is_exp in (False, True):
                traj = make_valid_trajectory(T=12, K=4, V=9, is_exploratory=is_exp, seed=5)
                out_path = Path(tmp) / f"ep_exp_{int(is_exp)}.npz"
                sha, size = save_episode_npz(out_path, traj)
                self.assertTrue(out_path.is_file())
                self.assertFalse(out_path.with_name(out_path.name + ".tmp").exists())
                self.assertEqual(size, out_path.stat().st_size)
                self.assertEqual(sha, compute_file_sha256(out_path))

                loaded = load_episode_npz(
                    out_path,
                    expected_sha256=sha,
                    expected_contract_sha256=feature_contract_sha256(),
                )
                np.testing.assert_array_equal(loaded.global_features, traj.global_features)
                np.testing.assert_array_equal(loaded.ahu_features, traj.ahu_features)
                np.testing.assert_array_equal(loaded.zone_features, traj.zone_features)
                np.testing.assert_array_equal(loaded.zone_to_ahu, traj.zone_to_ahu)
                np.testing.assert_array_equal(loaded.zone_edge_index, traj.zone_edge_index)
                np.testing.assert_array_equal(loaded.ahu_discrete, traj.ahu_discrete)
                np.testing.assert_array_equal(loaded.zone_continuous, traj.zone_continuous)
                np.testing.assert_array_equal(loaded.reward, traj.reward)
                self.assertEqual(loaded.is_exploratory, is_exp)
                self.assertEqual(loaded.ahu_ids, traj.ahu_ids)
                self.assertEqual(loaded.zone_ids, traj.zone_ids)
                if is_exp:
                    np.testing.assert_array_equal(
                        loaded.teacher_zone_continuous, traj.teacher_zone_continuous
                    )

            # Corrupt 1 byte -> SHA-256 mismatch must raise DatasetStorageError
            corrupt_path = Path(tmp) / "ep_exp_0.npz"
            raw = bytearray(corrupt_path.read_bytes())
            raw[-1] ^= 0xFF
            corrupt_path.write_bytes(bytes(raw))
            with self.assertRaises(DatasetStorageError):
                load_episode_npz(corrupt_path, expected_sha256=sha)

    def test_manifest_store_non_overwrite_and_strict_resume_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ds_test"
            base = dict(
                dataset_id="ds_test",
                output_dir=out_dir,
                dataset_kind=DATASET_KIND_EXPERT,
                split_name="training_set",
                splits_manifest_sha256="splits_sha_1",
                episode_steps=288,
                random_seed=42,
                occupancy_seed=17321,
                expected_episodes=[
                    {
                        "episode_id": "ep_1",
                        "building": "building_train_1",
                        "weather": "fairbanks_1",
                        "teacher_policy_id": "v_9",
                    }
                ],
                teachers={
                    "v_9": {
                        "source_sha256": "sha_v9",
                        "policy_config": {"horizon": 5},
                        "policy_config_sha256": "cfg_sha_v9",
                    }
                },
                collection_configuration={"workers": 1, "min_available_ram_mb": 700},
                exploration_configuration={"enabled": False},
                simulator_fingerprint="sim_fp_1",
                contract_sha256="contract_1",
            )
            store = DatasetManifestStore(**base)

            # Refuses overwrite without resume=True
            with self.assertRaises(DatasetStorageError):
                DatasetManifestStore(**base, resume=False)

            # Refuses marking completed before artifact exists on disk
            bad_rec = {
                "schema_version": TRAJECTORY_SCHEMA_VERSION,
                "dataset_id": "ds_test",
                "dataset_kind": DATASET_KIND_EXPERT,
                "episode_id": "ep_1",
                "split": "training_set",
                "building": "building_train_1",
                "weather": "fairbanks_1",
                "building_seed": 0,
                "occupancy_seed": 17321,
                "random_seed": 42,
                "episode_steps": 288,
                "num_ahus": 4,
                "num_zones": 39,
                "teacher_policy_id": "v_9",
                "teacher_source_sha256": "sha_v9",
                "teacher_configuration": {"horizon": 5},
                "teacher_configuration_sha256": "cfg_sha_v9",
                "git_commit": "abc",
                "simulator_fingerprint": "sim_fp_1",
                "splits_manifest_sha256": "splits_sha_1",
                "feature_contract_sha256": "contract_1",
                "collection_configuration": base["collection_configuration"],
                "exploration_configuration": base["exploration_configuration"],
                "trajectory_sha256": "fake_sha",
                "artifact_relpath": "episodes/ep_1.npz",
                "runtime_seconds": 1.0,
                "peak_ram_mb": 400.0,
                "artifact_size_bytes": 100,
                "status": "completed",
            }
            with self.assertRaises(DatasetStorageError):
                store.record_episode(bad_rec)

            # Operational RAM threshold change IS allowed on resume
            DatasetManifestStore(
                **{**base, "collection_configuration": {"workers": 1, "min_available_ram_mb": 900}},
                resume=True,
            )

            # Every semantic mutation MUST reject resume
            mutations = [
                ("episode_steps", {"episode_steps": 576}),
                ("simulator_fingerprint", {"simulator_fingerprint": "sim_fp_2"}),
                ("splits_manifest_sha256", {"splits_manifest_sha256": "splits_sha_2"}),
                ("contract_sha256", {"contract_sha256": "contract_2"}),
                ("exploration_configuration", {"exploration_configuration": {"enabled": True}}),
                (
                    "teacher_config",
                    {
                        "teachers": {
                            "v_9": {
                                "source_sha256": "sha_v9",
                                "policy_config": {"horizon": 6},
                                "policy_config_sha256": "cfg_sha_v9_changed",
                            }
                        }
                    },
                ),
            ]
            for label, override in mutations:
                with self.subTest(mutation=label):
                    with self.assertRaises(DatasetStorageError):
                        DatasetManifestStore(**{**base, **override}, resume=True)


if __name__ == "__main__":
    unittest.main()
