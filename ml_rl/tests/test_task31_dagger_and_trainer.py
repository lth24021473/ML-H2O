"""Unit & integration tests for Task 3.1:
- V9ExpertTeacherAdapter exact parity when executed==expert and state sync when executed!=expert.
- DAgger collector building/split leakage guards (rejects b4, b7, b8, OOD).
- Learner/expert/executed action separation, prev_action alignment, checksum & resume.
- Gradient head norm diagnostics, composite_bc_v2 validation selection, MixedBCDataLoader.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.dagger_collector import (
    DAggerRolloutConfig,
    assert_allowed_dagger_building,
    collect_dagger_dataset,
    run_dagger_episode,
)
from ml_rl.data.storage import load_episode_npz
from ml_rl.data.v9_teacher import V9ExpertTeacherAdapter
from ml_rl.envs.representation import AHU_FEATURE_NAMES, PLANT_FEATURE_NAMES
from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.eval.splits import LeakageError
from ml_rl.tests.test_training_prep import _create_synthetic_multi_building_dataset
from ml_rl.training.dataloader import BCDataLoader, MixedBCDataLoader
from ml_rl.training.losses import BCLossConfig
from ml_rl.training.model_bc_v1 import DeepSetsBCV1
from ml_rl.training.splits import build_grouped_bc_split_manifest
from ml_rl.training.train_bc import (
    DEFAULT_CONFIG_PATH,
    compute_composite_bc_v2_metric,
    measure_head_gradient_norms,
    train_bc_model,
)
from submissions.registry import load_policy_class

SUBMISSION_V1 = ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v1.py"


class Task31DAggerAndTrainerTests(unittest.TestCase):
    def test_dagger_building_leakage_guards_reject_val_and_ood(self):
        for ok_b in ("building_train_1", "building_train_2", "building_train_5"):
            assert_allowed_dagger_building(ok_b)
        for bad_b in (
            "building_train_4",  # internal_val MUST NEVER be collected for DAgger training
            "building_train_7",  # validation / fast_dev
            "building_train_8",  # validation / fast_dev
            "building_ood_5101",
            "building_ood_9502",
        ):
            with self.assertRaises(LeakageError):
                assert_allowed_dagger_building(bad_b)

    def test_v9_teacher_adapter_exact_parity_and_divergent_execution_sync(self):
        v9_cls = load_policy_class("v_9", repo_root=ROOT, verify_interface=True)
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=8,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            # 1. Exact parity when executed_action == expert_action
            raw_v9 = v9_cls(env.building_meta_data, env.action_spec)
            adapter = V9ExpertTeacherAdapter(env.building_meta_data, env.action_spec)
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            raw_obs = info["raw_obs"]
            for _ in range(6):
                a_raw = raw_v9.get_action(raw_obs)
                a_adp = adapter.label_state(raw_obs)
                np.testing.assert_array_equal(a_raw["discrete_action"], a_adp["discrete_action"])
                np.testing.assert_array_equal(a_raw["continuous_action"], a_adp["continuous_action"])
                synced = adapter.sync_executed_action(raw_obs, a_adp)
                self.assertFalse(synced)
                _, _, _, _, info = env.step(a_adp)
                raw_obs = info["raw_obs"]
            self.assertEqual(adapter.exact_match_steps, 6)
            self.assertEqual(adapter.synced_divergent_steps, 0)

            # 2. Divergent execution: learner executes opposite discrete/continuous action -> V9 state syncs
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            raw_obs = info["raw_obs"]
            adapter2 = V9ExpertTeacherAdapter(env.building_meta_data, env.action_spec)
            exp_act = adapter2.label_state(raw_obs)
            # Construct intentionally divergent executed action: force all AHUs & Plant ON with max water/dampers
            div_exec = {
                "discrete_action": np.ones_like(exp_act["discrete_action"], dtype=np.int32),
                "continuous_action": np.full_like(exp_act["continuous_action"], 0.8, dtype=np.float32),
            }
            synced = adapter2.sync_executed_action(raw_obs, div_exec)
            self.assertTrue(synced)
            self.assertEqual(adapter2.synced_divergent_steps, 1)
            # V9 internal state MUST reflect the executed ON action, NOT unexecuted OFF proposal
            self.assertTrue(np.all(adapter2.v9.prev_ahu_on == 1))
            self.assertIsNotNone(adapter2.v9.last_water_sp_cmd)
            self.assertTrue(np.all(adapter2.v9.prev_zone_f_act > 0.0))
            self.assertTrue(np.all(adapter2.v9.hist_km1["g_air"] > 0.0))

            # Now execute all OFF -> prev_ahu_on must become 0, last_water_sp_cmd None, airflow/reheat 0
            _, _, _, _, info = env.step(div_exec)
            raw_obs = info["raw_obs"]
            _ = adapter2.label_state(raw_obs)
            off_exec = {
                "discrete_action": np.zeros_like(exp_act["discrete_action"], dtype=np.int32),
                "continuous_action": np.full_like(exp_act["continuous_action"], -1.0, dtype=np.float32),
            }
            adapter2.sync_executed_action(raw_obs, off_exec)
            self.assertTrue(np.all(adapter2.v9.prev_ahu_on == 0))
            self.assertIsNone(adapter2.v9.last_water_sp_cmd)
            self.assertTrue(np.all(adapter2.v9.prev_zone_f_act == 0.0))
            self.assertTrue(np.all(adapter2.v9.hist_km1["g_air"] == 0.0))
            self.assertTrue(np.all(adapter2.v9.hist_km1["q_rh"] == 0.0))

    def test_dagger_collection_action_separation_checksum_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dagger_test_ds"
            scenarios = [{"building": "building_train_1", "weather": "fairbanks_1", "climate": "cold"}]
            manifest = collect_dagger_dataset(
                dataset_id="dagger_unit_test",
                scenarios=scenarios,
                learner_id="ml_bc_v1",
                learner_submission_path=SUBMISSION_V1,
                output_dir=out_dir,
                episode_steps=6,
                dagger_cfg=DAggerRolloutConfig(beta_expert=0.0, mixture_seed=7),
                resume=False,
                min_available_ram_mb=0.0,
            )
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["dataset_kind"], "exploratory")
            self.assertEqual(manifest["collection_configuration"]["collection_mode"], "dagger_recovery")
            eid = manifest["expected_episodes"][0]["episode_id"]
            rec = manifest["episodes"][eid]
            traj = load_episode_npz(
                out_dir / rec["artifact_relpath"],
                expected_sha256=rec["trajectory_sha256"],
                validate=True,
            )
            self.assertTrue(traj.is_exploratory)
            self.assertIsNotNone(traj.teacher_plant_discrete)
            self.assertIsNotNone(traj.teacher_zone_continuous)

            # Verify obs_{t+1}'s prev_action matches executed_action_t (NOT unexecuted expert_action_t)
            idx_p_prev = PLANT_FEATURE_NAMES.index("hws_prev_discrete_cmd")
            idx_a_prev = AHU_FEATURE_NAMES.index("ahu_prev_discrete_cmd")
            for t in range(traj.num_transitions):
                self.assertEqual(
                    int(round(float(traj.plant_features[t + 1, idx_p_prev]))),
                    int(traj.plant_discrete[t]),
                )
                np.testing.assert_array_equal(
                    np.rint(traj.ahu_features[t + 1, :, idx_a_prev]).astype(np.int32),
                    traj.ahu_discrete[t],
                )

            # BCDataLoader(use_teacher_action=True) MUST return expert_action_t as BC targets
            loader = BCDataLoader(out_dir, batch_size=6, shuffle=False, use_teacher_action=True)
            batch = next(loader.iter_batches(epoch=0))
            np.testing.assert_array_equal(batch.targets["plant_discrete"], traj.teacher_plant_discrete)
            np.testing.assert_allclose(batch.targets["zone_continuous"], traj.teacher_zone_continuous)

            # Resume on completed dataset skips cleanly without re-running
            manifest2 = collect_dagger_dataset(
                dataset_id="dagger_unit_test",
                scenarios=scenarios,
                learner_id="ml_bc_v1",
                learner_submission_path=SUBMISSION_V1,
                output_dir=out_dir,
                episode_steps=6,
                dagger_cfg=DAggerRolloutConfig(beta_expert=0.0, mixture_seed=7),
                resume=True,
                min_available_ram_mb=0.0,
            )
            self.assertEqual(
                manifest2["episodes"][eid]["trajectory_sha256"],
                rec["trajectory_sha256"],
            )

    def test_gradient_contributions_composite_selection_and_mixed_dataloader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = _create_synthetic_multi_building_dataset(tmp_path, steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            train_ids = sm["primary_split"]["train_episode_ids"]

            # 1. Measure head gradient norms: 5x continuous weights MUST increase continuous/discrete grad ratio
            loader = BCDataLoader(ds_dir, episode_ids=train_ids, batch_size=16, shuffle=False)
            batch = next(loader.iter_batches(epoch=0))
            model = DeepSetsBCV1()
            cfg_1x = BCLossConfig.from_split_manifest(sm)
            cfg_5x = BCLossConfig.from_split_manifest(
                sm, w_plant_continuous=5.0, w_ahu_continuous=5.0, w_zone_continuous=7.5
            )
            g1 = measure_head_gradient_norms(model, batch, cfg_1x)
            g5 = measure_head_gradient_norms(model, batch, cfg_5x)
            self.assertGreater(g5["continuous_to_discrete_ratio"], 3.0 * g1["continuous_to_discrete_ratio"])

            # 2. MixedBCDataLoader deterministic & bounded-RAM streaming
            exp_l = BCDataLoader(ds_dir, episode_ids=train_ids, batch_size=16, shuffle=True, seed=42)
            rec_l = BCDataLoader(ds_dir, episode_ids=train_ids[:2], batch_size=16, shuffle=True, seed=99)
            mix_a = MixedBCDataLoader(exp_l, rec_l, recovery_sampling_ratio=0.5, seed=42)
            mix_b = MixedBCDataLoader(exp_l, rec_l, recovery_sampling_ratio=0.5, seed=42)
            ba = list(mix_a.iter_batches(epoch=0))
            bb = list(mix_b.iter_batches(epoch=0))
            self.assertEqual(len(ba), len(bb))
            for x, y in zip(ba, bb):
                np.testing.assert_array_equal(x.inputs["obs_global"], y.inputs["obs_global"])

            # 3. Trainer with composite_bc_v2 selection metric runs cleanly and logs head_grad_norms
            cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg["training"]["batch_size"] = 16
            cfg["training"]["max_epochs"] = 2
            cfg["training"]["selection_metric_internal"] = "composite_bc_v2"
            summary = train_bc_model(
                cfg,
                run_id="composite_smoke",
                output_root=tmp_path / "runs",
                dataset_dir_override=ds_dir,
                quiet=True,
            )
            self.assertEqual(summary["selection_metric_internal"], "composite_bc_v2")
            self.assertIsNotNone(summary["epoch_curves"][0]["composite_val_score"])
            self.assertIn("continuous_to_discrete_ratio", summary["epoch_curves"][0]["head_grad_norms"])
            self.assertEqual(
                summary["best_val_loss"],
                min(c["composite_val_score"] for c in summary["epoch_curves"]),
            )

    def test_ml_bc_v2_standalone_submission_isolation_and_registry(self):
        import subprocess
        from submissions.registry import compute_sha256, load_policy_class, verify_registry_hashes

        v1_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v1.py"
        v2_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v2.py"
        self.assertTrue(v1_path.is_file())
        self.assertTrue(v2_path.is_file())

        # Frozen ml_bc_v1 must remain byte-for-byte unchanged
        self.assertEqual(
            compute_sha256(v1_path, normalize_eol=True),
            "32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2",
        )
        hashes = verify_registry_hashes()
        self.assertIn("ml_bc_v1", hashes)
        self.assertIn("ml_bc_v2", hashes)
        self.assertEqual(hashes["ml_bc_v2"], compute_sha256(v2_path, normalize_eol=True))

        # Standalone python -I isolation (zero torch, zero ml_rl, variable building sizes + empty pooling)
        probe = (
            "import importlib.util, sys, numpy as np; "
            f"spec=importlib.util.spec_from_file_location('iso_v2', r'{v2_path}'); "
            "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'ml_rl' not in sys.modules; "
            "eng=mod._get_engine(); "
            "o1=eng.forward(np.zeros(25,np.float32),np.zeros(12,np.float32),np.zeros((3,22),np.float32),np.zeros((30,20),np.float32),np.arange(30,dtype=np.int64)%3); "
            "o2=eng.forward(np.zeros(25,np.float32),np.zeros(12,np.float32),np.zeros((11,22),np.float32),np.zeros((101,20),np.float32),np.zeros(101,dtype=np.int64)); "
            "assert all(np.all(np.isfinite(v)) for v in o1.values()) and all(np.all(np.isfinite(v)) for v in o2.values()); "
            "print('ISO_V2_OK', mod.EMBEDDED_WEIGHTS_SHA256)"
        )
        res = subprocess.run(
            [sys.executable, "-I", "-c", probe],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ISO_V2_OK 5c753453c404b130219dd084ffc7254a8cea6d38147015bc87ae1836ae99fbb7", res.stdout)

        # Official simulator interface & action bounds/dtypes/shapes check
        v2_cls = load_policy_class("ml_bc_v2", repo_root=ROOT, verify_interface=True)
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=8,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            pol = v2_cls(env.building_meta_data, env.action_spec)
            raw_obs = info["raw_obs"]
            act1 = pol.get_action(raw_obs)
            self.assertEqual(act1["continuous_action"].dtype, np.float32)
            self.assertEqual(act1["discrete_action"].dtype, np.int32)
            self.assertEqual(act1["continuous_action"].shape, env.action_spec["continuous_action"].shape)
            self.assertEqual(act1["discrete_action"].shape, env.action_spec["discrete_action"].shape)
            self.assertTrue(np.all(np.isfinite(act1["continuous_action"])))
            self.assertTrue(np.all(np.abs(act1["continuous_action"]) <= 1.0 + 1e-6))
            self.assertTrue(np.all((act1["discrete_action"] == 0) | (act1["discrete_action"] == 1)))
            # Episode reset determinism
            pol2 = v2_cls(env.building_meta_data, env.action_spec)
            act2 = pol2.get_action(raw_obs)
            np.testing.assert_array_equal(act1["discrete_action"], act2["discrete_action"])
            np.testing.assert_allclose(act1["continuous_action"], act2["continuous_action"], atol=0.0)


if __name__ == "__main__":
    unittest.main()
