"""Unit & integration tests for Task 1.2: grouped splits, lazy BCDataLoader, losses, and metrics."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.collector import collect_dataset
from ml_rl.envs.representation import (
    AHU_FEATURE_NAMES,
    D_AHU,
    D_GLOBAL,
    D_PLANT,
    D_ZONE,
    GLOBAL_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
)
from ml_rl.experiments.logger import get_memory_stats_mb
from ml_rl.tests.test_dataset_schema import make_valid_trajectory
from ml_rl.training.dataloader import BCDataLoader, FORBIDDEN_INPUT_KEYS
from ml_rl.training.losses import BCLossConfig, compute_bc_loss_numpy
from ml_rl.training.metrics import BCMetricsAccumulator
from ml_rl.training.splits import (
    TrainingSplitError,
    build_grouped_bc_split_manifest,
    verify_split_manifest_isolation,
)


def _create_synthetic_multi_building_dataset(root: Path, steps: int = 16) -> Path:
    """Build a small 4-building synthetic dataset mirroring train_bc_v9_7d structure."""
    plan = [
        {"building": "building_train_1", "weather": "fairbanks_1", "teacher": "v_9", "climate": "cold"},
        {"building": "building_train_1", "weather": "phoenix_5", "teacher": "v_9", "climate": "hot_dry"},
        {"building": "building_train_2", "weather": "fairbanks_2", "teacher": "v_9", "climate": "cold"},
        {"building": "building_train_4", "weather": "singapore_3", "teacher": "v_9", "climate": "hot_humid"},
        {"building": "building_train_5", "weather": "denver_3", "teacher": "v_9", "climate": "transitional"},
    ]
    dims = {
        "building_train_1": (4, 8, 0),
        "building_train_2": (9, 20, 1),
        "building_train_4": (6, 12, 3001),
        "building_train_5": (8, 16, 4007),
    }

    def fake_runner(*, building, weather, teacher_policy_id, steps, occupancy_seed, random_seed, exploration, **kwargs):
        K, V, b_seed = dims[building]
        traj = make_valid_trajectory(
            T=steps, K=K, V=V, is_exploratory=exploration.enabled, seed=b_seed + len(weather)
        )
        # Ensure distinct occupancy/comfort patterns for stratified metric coverage
        idx_cm = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
        idx_occ = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
        traj.global_features[: steps // 2, idx_cm] = 1.0
        traj.global_features[: steps // 2, idx_occ] = 1.2
        return traj, {
            "split": "training_set",
            "building_seed": b_seed,
            "num_ahus": K,
            "num_zones": V,
            "runtime_seconds": 0.1,
            "peak_ram_mb": 300.0,
            "mean_benchmark_score": float(-np.mean(traj.reward)),
        }

    out_dir = root / "synth_ds"
    collect_dataset(
        dataset_id="synth_ds",
        episodes_plan=plan,
        output_dir=out_dir,
        episode_steps=steps,
        min_available_ram_mb=0.0,
        episode_runner_fn=fake_runner,
    )
    return out_dir


class TrainingPreparationTests(unittest.TestCase):
    def test_grouped_split_isolation_checksum_and_train_only_class_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            split_path = Path(tmp) / "split_manifest.json"
            sm = build_grouped_bc_split_manifest(
                ds_dir,
                val_building="building_train_4",
                split_seed=42,
                output_path=split_path,
            )
            self.assertTrue(split_path.is_file())
            verify_split_manifest_isolation(sm)

            primary = sm["primary_split"]
            self.assertEqual(primary["val_buildings"], ["building_train_4"])
            self.assertEqual(
                primary["train_buildings"],
                ["building_train_1", "building_train_2", "building_train_5"],
            )
            self.assertEqual(primary["train_episodes"], 4)
            self.assertEqual(primary["val_episodes"], 1)
            self.assertEqual(len(sm["lobo_folds"]), 4)

            # Verify training-only stats exclude building_train_4 (4 * 16 = 64 train transitions)
            stats = sm["training_subset_statistics"]
            self.assertEqual(stats["train_transitions"], 64)
            plant_bal = stats["discrete_class_balance"]["plant"]
            self.assertEqual(plant_bal["on_count"] + plant_bal["off_count"], 64)
            expected_pw = plant_bal["off_count"] / max(plant_bal["on_count"], 1)
            self.assertAlmostEqual(plant_bal["pos_weight_raw"], expected_pw, places=5)

            # Tampering with split buildings or checksum must raise TrainingSplitError
            bad_overlap = copy.deepcopy(sm)
            bad_overlap["primary_split"]["train_buildings"].append("building_train_4")
            with self.assertRaises(TrainingSplitError):
                verify_split_manifest_isolation(bad_overlap)

            bad_hash = copy.deepcopy(sm)
            bad_hash["split_manifest_sha256"] = "0" * 64
            with self.assertRaises(TrainingSplitError):
                verify_split_manifest_isolation(bad_hash)

    def test_dataloader_batch_contract_no_target_leakage_and_deterministic_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            train_ids = sm["primary_split"]["train_episode_ids"]

            loader_a = BCDataLoader(
                ds_dir,
                episode_ids=train_ids,
                batch_size=12,
                collate="padded",
                shuffle=True,
                episode_window_size=2,
                seed=77,
            )
            loader_b = BCDataLoader(
                ds_dir,
                episode_ids=train_ids,
                batch_size=12,
                collate="padded",
                shuffle=True,
                episode_window_size=2,
                seed=77,
            )

            batches_a = list(loader_a.iter_batches(epoch=0))
            batches_b = list(loader_b.iter_batches(epoch=0))
            batches_ep1 = list(loader_a.iter_batches(epoch=1))

            self.assertEqual(len(batches_a), len(batches_b))
            self.assertEqual(sum(b.batch_size for b in batches_a), 64)

            # Bit-for-bit deterministic for identical (seed, epoch)
            for ba, bb in zip(batches_a, batches_b):
                for k in ba.inputs:
                    np.testing.assert_array_equal(ba.inputs[k], bb.inputs[k])
                for k in ba.targets:
                    np.testing.assert_array_equal(ba.targets[k], bb.targets[k])

            # Different epoch yields different shuffle order
            self.assertFalse(
                np.array_equal(batches_a[0].meta["timestep"], batches_ep1[0].meta["timestep"])
                and batches_a[0].meta["episode_id"] == batches_ep1[0].meta["episode_id"]
            )

            # Strict target-leakage & timestep alignment checks
            idx_has_prev = GLOBAL_FEATURE_NAMES.index("has_prev_action")
            idx_p_prev = PLANT_FEATURE_NAMES.index("hws_prev_discrete_cmd")
            idx_a_prev = AHU_FEATURE_NAMES.index("ahu_prev_discrete_cmd")
            for b in batches_a:
                self.assertEqual(set(b.inputs.keys()) & FORBIDDEN_INPUT_KEYS, set())
                B = b.batch_size
                self.assertEqual(b.inputs["obs_global"].shape, (B, D_GLOBAL))
                self.assertEqual(b.inputs["obs_plant"].shape, (B, D_PLANT))
                self.assertEqual(b.inputs["obs_ahu"].shape[2], D_AHU)
                self.assertEqual(b.inputs["obs_zone"].shape[2], D_ZONE)
                # At timestep 0, has_prev_action must be 0.0; at t>0, must be 1.0
                ts = b.meta["timestep"]
                has_prev = b.inputs["obs_global"][:, idx_has_prev]
                self.assertTrue(np.all(has_prev[ts == 0] == 0.0))
                self.assertTrue(np.all(has_prev[ts > 0] == 1.0))
                # Verify transition masks match discrete state flips vs prev_action in o_t
                prev_p = np.rint(b.inputs["obs_plant"][:, idx_p_prev]).astype(np.int32)
                expected_p_tr = (has_prev > 0.5) & (b.targets["plant_discrete"] != prev_p)
                np.testing.assert_array_equal(b.targets["plant_transition_mask"], expected_p_tr)
                prev_a = np.rint(b.inputs["obs_ahu"][:, :, idx_a_prev]).astype(np.int32)
                expected_a_tr = (
                    (has_prev > 0.5)[:, None]
                    & b.inputs["ahu_mask"]
                    & (b.targets["ahu_discrete"] != prev_a)
                )
                np.testing.assert_array_equal(b.targets["ahu_transition_mask"], expected_a_tr)

            # Graph collation mode also works cleanly across variable sizes
            g_loader = BCDataLoader(
                ds_dir, episode_ids=train_ids, batch_size=20, collate="graph", shuffle=True, seed=77
            )
            g_batches = list(g_loader.iter_batches(epoch=0))
            self.assertEqual(sum(b.batch_size for b in g_batches), 64)
            self.assertIn("zone_edge_index", g_batches[0].inputs)
            self.assertEqual(set(g_batches[0].inputs.keys()) & FORBIDDEN_INPUT_KEYS, set())

    def test_loss_zero_padding_leakage_active_inactive_supervision_and_size_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            loss_cfg = BCLossConfig.from_split_manifest(sm)

            # Mix small (b1: K=4,V=8) and large (b2: K=9,V=20) in one batch so padding is non-empty
            loader = BCDataLoader(
                ds_dir,
                episode_ids=sm["primary_split"]["train_episode_ids"],
                batch_size=32,
                collate="padded",
                shuffle=True,
                episode_window_size=4,
                seed=11,
            )
            batch = next(loader.iter_batches(epoch=0))
            self.assertFalse(bool(np.all(batch.inputs["ahu_mask"])))
            self.assertFalse(bool(np.all(batch.inputs["zone_mask"])))

            B, K_max = batch.inputs["ahu_mask"].shape
            V_max = batch.inputs["zone_mask"].shape[1]
            rng = np.random.default_rng(5)
            preds = {
                "plant_discrete_logits": rng.normal(0.0, 1.0, size=(B,)).astype(np.float32),
                "ahu_discrete_logits": rng.normal(0.0, 1.0, size=(B, K_max)).astype(np.float32),
                "plant_continuous": rng.uniform(-1.0, 1.0, size=(B, 2)).astype(np.float32),
                "ahu_continuous": rng.uniform(-1.0, 1.0, size=(B, K_max, 3)).astype(np.float32),
                "zone_continuous": rng.uniform(-1.0, 1.0, size=(B, V_max, 2)).astype(np.float32),
            }
            loss_clean = compute_bc_loss_numpy(preds, batch, loss_cfg)

            # Corrupt EVERY padded position with extreme values -> loss MUST remain identical
            preds_pad_corrupt = {k: v.copy() for k, v in preds.items()}
            pad_a = ~batch.inputs["ahu_mask"]
            pad_z = ~batch.inputs["zone_mask"]
            preds_pad_corrupt["ahu_discrete_logits"][pad_a] = 1e4
            preds_pad_corrupt["ahu_continuous"][pad_a] = -1e4
            preds_pad_corrupt["zone_continuous"][pad_z] = 1e4
            loss_corrupt = compute_bc_loss_numpy(preds_pad_corrupt, batch, loss_cfg)
            for k in loss_clean:
                self.assertAlmostEqual(loss_clean[k], loss_corrupt[k], places=10)

            # Non-zero inactive supervision: perturbing an OFF continuous prediction changes loss
            off_mask = ~batch.targets["plant_active_mask"]
            if np.any(off_mask):
                preds_off = {k: v.copy() for k, v in preds.items()}
                preds_off["plant_continuous"][off_mask] = -preds_off["plant_continuous"][off_mask] + 0.5
                loss_off = compute_bc_loss_numpy(preds_off, batch, loss_cfg)
                self.assertNotAlmostEqual(
                    loss_clean["plant_continuous_loss"], loss_off["plant_continuous_loss"], places=6
                )

            # Active vs inactive weighting: identical error MUST scale strictly by active/inactive weights
            # (valid_count normalization, never cancelling inactive_weight when all elements in a sample are OFF)
            huber_02 = 0.5 * (0.2 ** 2)  # delta=0.25 -> quadratic region -> 0.02
            preds_err = {
                "plant_discrete_logits": np.where(batch.targets["plant_discrete"] == 1, 10.0, -10.0).astype(np.float32),
                "ahu_discrete_logits": np.where(batch.targets["ahu_discrete"] == 1, 10.0, -10.0).astype(np.float32),
                "plant_continuous": batch.targets["plant_continuous"] + 0.2,
                "ahu_continuous": batch.targets["ahu_continuous"] + 0.2,
                "zone_continuous": batch.targets["zone_continuous"] + 0.2,
            }
            all_on_batch = copy.deepcopy(batch)
            all_on_batch.targets["plant_active_mask"][:] = True
            all_on_batch.targets["ahu_active_mask"][:] = batch.inputs["ahu_mask"]
            all_on_batch.targets["zone_damper_active_mask"][:] = batch.inputs["zone_mask"]
            all_on_batch.targets["zone_reheat_active_mask"][:] = batch.inputs["zone_mask"]
            loss_all_active = compute_bc_loss_numpy(preds_err, all_on_batch, loss_cfg)

            all_off_batch = copy.deepcopy(batch)
            all_off_batch.targets["plant_active_mask"][:] = False
            all_off_batch.targets["ahu_active_mask"][:] = False
            all_off_batch.targets["zone_damper_active_mask"][:] = False
            all_off_batch.targets["zone_reheat_active_mask"][:] = False
            loss_all_inactive = compute_bc_loss_numpy(preds_err, all_off_batch, loss_cfg)

            ratio = loss_cfg.inactive_weight / loss_cfg.active_weight  # 0.10
            for key in ("plant_continuous_loss", "ahu_continuous_loss", "zone_continuous_loss"):
                self.assertAlmostEqual(loss_all_active[key], huber_02 * loss_cfg.active_weight, places=6)
                self.assertAlmostEqual(loss_all_inactive[key], huber_02 * loss_cfg.inactive_weight, places=6)
                self.assertAlmostEqual(loss_all_inactive[key] / loss_all_active[key], ratio, places=6)

            # Building-size invariance: small building (V=8) vs large building (V=20) with same error
            # and active fraction yield identical per-sample zone_continuous_loss
            small_mask = batch.inputs["zone_mask"].sum(axis=1) == 8
            large_mask = batch.inputs["zone_mask"].sum(axis=1) == 20
            if np.any(small_mask) and np.any(large_mask):
                for sub_idx in (small_mask, large_mask):
                    sub_b = copy.deepcopy(all_on_batch)
                    for k, v in sub_b.inputs.items():
                        sub_b.inputs[k] = v[sub_idx]
                    for k, v in sub_b.targets.items():
                        sub_b.targets[k] = v[sub_idx]
                    sub_p = {k: v[sub_idx] for k, v in preds_err.items()}
                    sub_loss = compute_bc_loss_numpy(sub_p, sub_b, loss_cfg)
                    self.assertAlmostEqual(sub_loss["zone_continuous_loss"], huber_02, places=6)

            # Division-by-zero safety when valid masks are completely empty
            empty_mask_batch = copy.deepcopy(batch)
            empty_mask_batch.inputs["ahu_mask"][:] = False
            empty_mask_batch.inputs["zone_mask"][:] = False
            loss_empty = compute_bc_loss_numpy(preds_err, empty_mask_batch, loss_cfg)
            self.assertEqual(loss_empty["ahu_discrete_loss"], 0.0)
            self.assertEqual(loss_empty["ahu_continuous_loss"], 0.0)
            self.assertEqual(loss_empty["zone_continuous_loss"], 0.0)

    def test_metrics_accumulator_perfect_and_invalid_predictions_and_padding_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            loader = BCDataLoader(
                ds_dir,
                episode_ids=sm["primary_split"]["train_episode_ids"],
                batch_size=32,
                collate="padded",
                shuffle=False,
            )

            acc_perfect = BCMetricsAccumulator()
            acc_invalid = BCMetricsAccumulator()
            for batch in loader.iter_batches(epoch=0):
                t = batch.targets
                preds_perf = {
                    "plant_discrete_logits": np.where(t["plant_discrete"] == 1, 5.0, -5.0).astype(np.float32),
                    "ahu_discrete_logits": np.where(t["ahu_discrete"] == 1, 5.0, -5.0).astype(np.float32),
                    "plant_continuous": t["plant_continuous"].copy(),
                    "ahu_continuous": t["ahu_continuous"].copy(),
                    "zone_continuous": t["zone_continuous"].copy(),
                }
                # Put huge garbage in padding -> metrics must ignore padding completely
                preds_perf["ahu_continuous"][~batch.inputs["ahu_mask"]] = 999.0
                preds_perf["zone_continuous"][~batch.inputs["zone_mask"]] = -999.0
                acc_perfect.update(preds_perf, batch)

                preds_bad = {k: v.copy() for k, v in preds_perf.items()}
                preds_bad["plant_continuous"][0, 0] = 2.5  # out of [-1, 1]
                preds_bad["zone_continuous"][0, 0, 0] = np.nan
                acc_invalid.update(preds_bad, batch)

            rep = acc_perfect.summarize()
            self.assertEqual(rep["invalid_action_rate"], 0.0)
            self.assertAlmostEqual(rep["discrete"]["plant"]["balanced_accuracy"], 1.0, places=6)
            self.assertAlmostEqual(rep["discrete"]["ahu"]["balanced_accuracy"], 1.0, places=6)
            self.assertAlmostEqual(rep["discrete"]["ahu"]["f1"], 1.0, places=6)
            for head_stats in rep["continuous_heads"].values():
                self.assertAlmostEqual(head_stats["mae"], 0.0, places=6)
                self.assertAlmostEqual(head_stats["active_mae"], 0.0, places=6)
            self.assertEqual(
                set(rep["by_building"].keys()),
                {"building_train_1", "building_train_2", "building_train_5"},
            )
            self.assertGreater(rep["by_occupancy"]["occupied"]["transitions"], 0)
            self.assertGreater(rep["by_occupancy"]["unoccupied"]["transitions"], 0)

            rep_bad = acc_invalid.summarize()
            self.assertGreater(rep_bad["invalid_action_rate"], 0.0)

    def test_live_train_bc_v9_7d_streaming_ram_and_split_if_present(self):
        live_dir = ROOT / "results" / "ml_rl_datasets" / "train_bc_v9_7d"
        if not (live_dir / "manifest.json").is_file():
            self.skipTest("Local train_bc_v9_7d dataset not present on disk.")
        sm = build_grouped_bc_split_manifest(
            live_dir, val_building="building_train_4", verify_sha256=False
        )
        verify_split_manifest_isolation(sm)
        self.assertEqual(sm["primary_split"]["train_transitions"], 30240)
        self.assertEqual(sm["primary_split"]["val_transitions"], 10080)

        # Stream entire internal_val split (10,080 transitions) lazily and verify bounded RAM
        val_loader = BCDataLoader(
            live_dir,
            episode_ids=sm["primary_split"]["val_episode_ids"],
            batch_size=64,
            collate="padded",
            shuffle=False,
            episode_window_size=2,
            verify_sha256=False,
        )
        total_seen = 0
        for batch in val_loader.iter_batches(epoch=0):
            total_seen += batch.batch_size
        self.assertEqual(total_seen, 10080)
        mem = get_memory_stats_mb()
        if mem["rss_mb"] is not None:
            self.assertLess(mem["rss_mb"], 800.0)


if __name__ == "__main__":
    unittest.main()
