"""Unit & integration tests for Task 3.2:
- Baseline evidence consistency across task02, task22, task31, and registry.json.
- Unclipped raw Kelvin thermal margin extraction from raw_obs + metadata.
- Safe-intervention DAgger pre-occupancy / boiler / hysteresis logic.
- V9ExpertTeacherAdapter Plant/AHU ON<->OFF switching and consecutive intervention sync.
- Causal, bounded, padding-invariant comfort-aware sample weights & NumPy/PyTorch parity.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.dagger_collector import (
    DAggerRolloutConfig,
    SafeInterventionController,
    compute_raw_thermal_state,
)
from ml_rl.data.v9_teacher import V9ExpertTeacherAdapter
from ml_rl.envs.representation import GLOBAL_FEATURE_NAMES, ZONE_FEATURE_NAMES
from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.training.dataloader import BCBatch
from ml_rl.training.losses import (
    BCLossConfig,
    compute_bc_loss_numpy,
    compute_comfort_sample_weights_numpy,
)
from ml_rl.training.losses_torch import (
    compute_bc_loss_torch,
    compute_comfort_sample_weights_torch,
)
from submissions.registry import compute_sha256, load_registry


class Task32BaselineEvidenceTests(unittest.TestCase):
    def test_baseline_evidence_consistency_across_tasks_and_registry(self):
        t02 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task02_fast_dev_baselines.json").read_text(encoding="utf-8")
        )
        t22 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task22_ml_bc_v1_export_and_eval.json").read_text(encoding="utf-8")
        )
        t31 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task31_ml_bc_v2_recovery_and_eval.json").read_text(encoding="utf-8")
        )
        reg = load_registry(repo_root=ROOT)

        sim_fp = t02["provenance"]["simulator_fingerprint"]
        ref = t31["frozen_baselines_fast_dev_4x2016_reference"]
        self.assertEqual(ref["simulator_fingerprint"], sim_fp)

        for pid in ("v_9", "v_7", "v_10", "pid_water"):
            p02 = t02["policies"][pid]
            p31 = ref[pid]
            self.assertEqual(p31["mean_benchmark_score"], p02["mean_benchmark_score"])
            self.assertEqual(p31["mean_comfort_loss"], p02["mean_comfort_loss"])
            self.assertEqual(p31["mean_energy_cost"], p02["mean_energy_cost"])
            self.assertEqual(p31["mean_carbon_cost"], p02["mean_carbon_cost"])
            for sk, sv in p02["per_scenario"].items():
                self.assertEqual(p31["per_scenario"][sk]["benchmark_score"], sv["benchmark_score"])
                self.assertEqual(p31["per_scenario"][sk]["comfort_loss"], sv["comfort_loss"])

        self.assertEqual(
            compute_sha256(ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v1.py", normalize_eol=True),
            "32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2",
        )
        self.assertEqual(
            compute_sha256(ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v2.py", normalize_eol=True),
            "b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482",
        )
        self.assertEqual(
            t31["frozen_ml_bc_v1_preserved"]["fast_dev_4x2016_mean_score"],
            t22["fast_dev_4x2016_benchmark"]["ml_bc_v1_aggregate"]["mean_benchmark_score"],
        )
        self.assertIsNone(reg["best_trackers"]["best_ml"]["policy_id"])
        self.assertIn(reg["best_trackers"]["best_ml"]["candidate"], {"ml_bc_v2", "ml_bc_v3"})


class Task32SafeInterventionAndSyncTests(unittest.TestCase):
    def test_safe_intervention_preheat_boiler_and_hysteresis(self):
        cfg = DAggerRolloutConfig(
            beta_expert=0.30,
            intervention_temp_margin_k=3.0,
            preheat_intervention_margin_k=3.0,
            boiler_min_preheat_temp_k=313.15,  # 40 C
            intervention_release_margin_k=1.5,
            intervention_min_steps=3,
            intervention_max_steps=6,
        )
        ctrl = SafeInterventionController(cfg)

        # 1. Pre-occupancy boiler droop triggers BEFORE occupancy arrives!
        act, reason = ctrl.decide(
            occ_now=False, cm_now=False, cm_soon=True,
            raw_max_cold_k=0.0, raw_max_hot_k=0.0, min_zone_temp_k=293.0,
            hws_temp_k=301.15, oat_k=260.0, expert_plant_on=1,
        )
        self.assertTrue(act)
        self.assertEqual(reason, "boiler")

        # 2. Multi-step hysteresis holds for at least min_steps=3 even if temp briefly improves
        act2, r2 = ctrl.decide(
            occ_now=False, cm_now=False, cm_soon=True,
            raw_max_cold_k=0.5, raw_max_hot_k=0.0, min_zone_temp_k=293.5,
            hws_temp_k=318.15, oat_k=260.0, expert_plant_on=1,
        )
        self.assertTrue(act2)
        self.assertEqual(r2, "hold")
        act3, r3 = ctrl.decide(
            occ_now=False, cm_now=False, cm_soon=True,
            raw_max_cold_k=0.5, raw_max_hot_k=0.0, min_zone_temp_k=293.5,
            hws_temp_k=318.15, oat_k=260.0, expert_plant_on=1,
        )
        self.assertTrue(act3)
        self.assertEqual(r3, "hold")

        # 3. Releases cleanly once burst >= min_steps AND both thermal & boiler recovered
        act4, r4 = ctrl.decide(
            occ_now=False, cm_now=False, cm_soon=True,
            raw_max_cold_k=0.5, raw_max_hot_k=0.0, min_zone_temp_k=293.5,
            hws_temp_k=318.15, oat_k=260.0, expert_plant_on=1,
        )
        self.assertFalse(act4)
        self.assertIsNone(r4)
        self.assertEqual(ctrl.burst_durations[-1], 3)

        # 4. Pre-occupancy zone cold gap triggers preheat intervention even if boiler is warm
        act_pre, r_pre = ctrl.decide(
            occ_now=False, cm_now=False, cm_soon=True,
            raw_max_cold_k=0.0, raw_max_hot_k=0.0, min_zone_temp_k=289.5,  # 4.65K below 294.15K
            hws_temp_k=325.0, oat_k=270.0, expert_plant_on=1,
        )
        self.assertTrue(act_pre)
        self.assertEqual(r_pre, "preheat")

        # 5. Caps burst at max_steps=6 so expert cannot hijack episode forever
        for _ in range(5):
            still_on, _ = ctrl.decide(
                occ_now=True, cm_now=True, cm_soon=True,
                raw_max_cold_k=4.0, raw_max_hot_k=0.0, min_zone_temp_k=289.0,
                hws_temp_k=300.0, oat_k=260.0, expert_plant_on=1,
            )
            self.assertTrue(still_on)
        capped, _ = ctrl.decide(
            occ_now=True, cm_now=True, cm_soon=True,
            raw_max_cold_k=4.0, raw_max_hot_k=0.0, min_zone_temp_k=289.0,
            hws_temp_k=300.0, oat_k=260.0, expert_plant_on=1,
        )
        self.assertFalse(capped)
        self.assertEqual(ctrl.burst_durations[-1], 6)

    def test_raw_thermal_margin_unclipped_and_v9_on_off_consecutive_intervention_sync(self):
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=8,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            raw_obs = info["raw_obs"].copy()
            ext = env.obs_extractor

            # Inject an extreme -18 K cold zone into a synthetic copy of raw_obs to prove NO feature clipping
            extreme_obs = raw_obs.copy()
            z0_idx = int(ext._z_temp_idx[0])
            hsp0_idx = int(ext._z_hsp_idx[0])
            hsp0_k = float(extreme_obs[hsp0_idx]) * ext._z_hsp_s + ext._z_hsp_m
            extreme_obs[z0_idx] = (hsp0_k - 18.0 - ext._z_temp_m) / ext._z_temp_s
            th = compute_raw_thermal_state(extreme_obs, ext)
            self.assertAlmostEqual(th["max_cold_k"], 18.0, places=3)
            self.assertGreater(th["hws_temp_k"], 273.15)

            # Test V9ExpertTeacherAdapter under Plant/AHU ON<->OFF flips + consecutive expert interventions
            teacher = V9ExpertTeacherAdapter(env.building_meta_data, env.action_spec, repo_root=ROOT)
            obs_cur = raw_obs
            for step in range(6):
                exp_act = teacher.label_state(obs_cur)
                if step in (0, 1):
                    # Divergent learner forces Plant & all AHUs ON
                    exec_act = {
                        "continuous_action": np.zeros_like(exp_act["continuous_action"], dtype=np.float32),
                        "discrete_action": np.ones_like(exp_act["discrete_action"], dtype=np.int32),
                    }
                    synced = teacher.sync_executed_action(obs_cur, exec_act)
                    if not (
                        np.array_equal(exec_act["discrete_action"], exp_act["discrete_action"])
                        and np.allclose(exec_act["continuous_action"], exp_act["continuous_action"], atol=1e-6)
                    ):
                        self.assertTrue(synced)
                    self.assertTrue(np.all(teacher.v9.prev_ahu_on == 1))
                    self.assertIsNotNone(teacher.v9.last_water_sp_cmd)
                elif step == 2:
                    # Divergent learner flips Plant & all AHUs OFF
                    exec_act = {
                        "continuous_action": -np.ones_like(exp_act["continuous_action"], dtype=np.float32),
                        "discrete_action": np.zeros_like(exp_act["discrete_action"], dtype=np.int32),
                    }
                    teacher.sync_executed_action(obs_cur, exec_act)
                    self.assertTrue(np.all(teacher.v9.prev_ahu_on == 0))
                    self.assertIsNone(teacher.v9.last_water_sp_cmd)
                    self.assertAlmostEqual(float(np.sum(teacher.v9.prev_zone_f_act)), 0.0, places=6)
                else:
                    # Steps 3, 4, 5: 3 consecutive expert interventions (executed == expert)
                    exec_act = exp_act
                    synced = teacher.sync_executed_action(obs_cur, exec_act)
                    self.assertFalse(synced)
                _, _, _, _, info = env.step(exec_act)
                obs_cur = info["raw_obs"]
            self.assertGreaterEqual(teacher.exact_match_steps, 3)


class Task32ComfortAwareWeightingTests(unittest.TestCase):
    def test_comfort_weights_bounds_causality_padding_and_numpy_torch_parity(self):
        rng = np.random.default_rng(123)
        B, K, V = 4, 3, 5
        obs_g = np.zeros((B, len(GLOBAL_FEATURE_NAMES)), dtype=np.float32)
        obs_z = np.zeros((B, V, len(ZONE_FEATURE_NAMES)), dtype=np.float32)
        zone_mask = np.array(
            [
                [True, True, True, False, False],
                [True, True, True, True, False],
                [True, True, True, True, True],
                [True, True, False, False, False],
            ],
            dtype=np.bool_,
        )
        ahu_mask = np.ones((B, K), dtype=np.bool_)

        idx_occ = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
        idx_cm = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
        idx_cms = GLOBAL_FEATURE_NAMES.index("comfort_mode_soon")
        idx_zt = ZONE_FEATURE_NAMES.index("zone_temp_norm")
        idx_hsp = ZONE_FEATURE_NAMES.index("zone_heat_sp_norm")
        idx_csp = ZONE_FEATURE_NAMES.index("zone_cool_sp_norm")

        # Sample 0: unoccupied eco
        # Sample 1: preheat (comfort_mode_soon only) with 2K cold margin
        obs_g[1, idx_cms] = 1.0
        obs_z[1, :4, idx_hsp] = 0.0
        obs_z[1, 0, idx_zt] = -0.4  # 2K cold
        # Sample 2: occupied with 2K hot margin on zone 0
        obs_g[2, idx_occ] = 0.5
        obs_g[2, idx_cm] = 1.0
        obs_z[2, :5, idx_csp] = 0.2
        obs_z[2, 0, idx_zt] = 0.6  # 2K hot
        # Sample 3: occupied extreme 15K cold (must saturate at max_weight=3.0!)
        obs_g[3, idx_occ] = 0.5
        obs_g[3, idx_cm] = 1.0
        obs_z[3, :2, idx_hsp] = 0.0
        obs_z[3, :2, idx_zt] = -3.0

        cfg_raw = BCLossConfig(
            plant_pos_weight=6.0,
            ahu_pos_weight=1.6,
            w_plant_continuous=10.0,
            w_ahu_continuous=10.0,
            w_zone_continuous=15.0,
            comfort_weight_enabled=True,
            comfort_weight_occ_base=1.25,
            comfort_weight_preheat_base=1.25,
            comfort_weight_margin_slope=0.60,
            comfort_weight_max=3.0,
            comfort_weight_zone_boost=0.50,
            comfort_weight_normalize_batch=False,
        )
        sw_np, zw_np = compute_comfort_sample_weights_numpy(obs_g, obs_z, zone_mask, cfg_raw)
        self.assertAlmostEqual(sw_np[0], 1.0, places=6)
        self.assertGreater(sw_np[1], sw_np[0])
        self.assertGreater(sw_np[2], sw_np[0])
        self.assertAlmostEqual(sw_np[3], 3.0, places=6)  # bounded strictly <= max_weight!
        # Violating zone 0 in sample 2 must get higher zone weight than non-violating zone 1
        self.assertGreater(zw_np[2, 0], zw_np[2, 1])
        # Padded zone slots must get strictly 0.0 zone weight
        self.assertEqual(zw_np[0, 3], 0.0)
        self.assertEqual(zw_np[0, 4], 0.0)

        # Padding invariance: corrupt padded zone slots with extreme values -> weights MUST NOT change
        obs_z_corrupt = obs_z.copy()
        obs_z_corrupt[~zone_mask] = 999.0
        sw_np_c, zw_np_c = compute_comfort_sample_weights_numpy(obs_g, obs_z_corrupt, zone_mask, cfg_raw)
        np.testing.assert_allclose(sw_np, sw_np_c, atol=0.0)
        np.testing.assert_allclose(zw_np, zw_np_c, atol=0.0)

        # Exact NumPy vs PyTorch loss parity with batch normalization enabled
        cfg_norm = BCLossConfig(
            plant_pos_weight=6.0,
            ahu_pos_weight=1.6,
            w_plant_continuous=10.0,
            w_ahu_continuous=10.0,
            w_zone_continuous=15.0,
            comfort_weight_enabled=True,
            comfort_weight_normalize_batch=True,
        )
        sw_t, zw_t = compute_comfort_sample_weights_torch(
            torch.from_numpy(obs_g), torch.from_numpy(obs_z_corrupt), torch.from_numpy(zone_mask), cfg_norm
        )
        sw_n2, zw_n2 = compute_comfort_sample_weights_numpy(obs_g, obs_z, zone_mask, cfg_norm)
        np.testing.assert_allclose(sw_t.numpy(), sw_n2, atol=1e-6)
        np.testing.assert_allclose(zw_t.numpy(), zw_n2, atol=1e-6)
        self.assertAlmostEqual(float(np.mean(sw_n2)), 1.0, places=6)

        preds_np = {
            "plant_discrete_logits": rng.normal(size=(B,)).astype(np.float32),
            "ahu_discrete_logits": rng.normal(size=(B, K)).astype(np.float32),
            "plant_continuous": rng.uniform(-1, 1, size=(B, 2)).astype(np.float32),
            "ahu_continuous": rng.uniform(-1, 1, size=(B, K, 3)).astype(np.float32),
            "zone_continuous": rng.uniform(-1, 1, size=(B, V, 2)).astype(np.float32),
        }
        inputs_np = {
            "obs_global": obs_g,
            "obs_plant": np.zeros((B, 12), dtype=np.float32),
            "obs_ahu": np.zeros((B, K, 22), dtype=np.float32),
            "obs_zone": obs_z_corrupt,
            "zone_to_ahu": np.zeros((B, V), dtype=np.int32),
            "ahu_mask": ahu_mask,
            "zone_mask": zone_mask,
        }
        targets_np = {
            "plant_discrete": np.array([0, 1, 0, 1], dtype=np.int32),
            "ahu_discrete": np.ones((B, K), dtype=np.int32),
            "plant_continuous": rng.uniform(-1, 1, size=(B, 2)).astype(np.float32),
            "ahu_continuous": rng.uniform(-1, 1, size=(B, K, 3)).astype(np.float32),
            "zone_continuous": rng.uniform(-1, 1, size=(B, V, 2)).astype(np.float32),
            "plant_active_mask": np.array([False, True, False, True], dtype=np.bool_),
            "ahu_active_mask": np.ones((B, K), dtype=np.bool_),
            "zone_damper_active_mask": zone_mask.copy(),
            "zone_reheat_active_mask": zone_mask & np.array([False, True, False, True])[:, None],
        }
        batch = BCBatch(
            inputs=inputs_np,
            targets=targets_np,
            meta={"episode_ids": ["e0", "e1", "e2", "e3"]},
        )
        loss_np = compute_bc_loss_numpy(preds_np, batch, cfg_norm)
        loss_t = compute_bc_loss_torch(
            {k: torch.from_numpy(v) for k, v in preds_np.items()},
            {k: torch.from_numpy(v) for k, v in inputs_np.items()},
            {k: torch.from_numpy(v) for k, v in targets_np.items()},
            cfg_norm,
        )
        for k in loss_np:
            self.assertAlmostEqual(float(loss_t[k].item()), loss_np[k], places=5)

    def test_ml_bc_v3_standalone_submission_isolation_and_registry(self):
        import subprocess
        from submissions.registry import load_policy_class, verify_registry_hashes

        v1_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v1.py"
        v2_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v2.py"
        v3_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v3.py"
        self.assertTrue(v3_path.is_file())
        self.assertEqual(
            compute_sha256(v1_path, normalize_eol=True),
            "32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2",
        )
        self.assertEqual(
            compute_sha256(v2_path, normalize_eol=True),
            "b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482",
        )
        hashes = verify_registry_hashes()
        self.assertIn("ml_bc_v3", hashes)
        self.assertEqual(hashes["ml_bc_v3"], compute_sha256(v3_path, normalize_eol=True))

        probe = (
            "import importlib.util, sys, numpy as np; "
            f"spec=importlib.util.spec_from_file_location('iso_v3', r'{v3_path}'); "
            "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'ml_rl' not in sys.modules; "
            "eng=mod._get_engine(); "
            "o1=eng.forward(np.zeros(25,np.float32),np.zeros(12,np.float32),np.zeros((3,22),np.float32),np.zeros((30,20),np.float32),np.arange(30,dtype=np.int64)%3); "
            "o2=eng.forward(np.zeros(25,np.float32),np.zeros(12,np.float32),np.zeros((11,22),np.float32),np.zeros((101,20),np.float32),np.zeros(101,dtype=np.int64)); "
            "assert all(np.all(np.isfinite(v)) for v in o1.values()) and all(np.all(np.isfinite(v)) for v in o2.values()); "
            "print('ISO_V3_OK', mod.EMBEDDED_WEIGHTS_SHA256)"
        )
        res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
        self.assertIn("ISO_V3_OK 9e400779d65aad73b8f6a8f408279b5dc7237523c3736f22c6fa26ad726f72e5", res.stdout)

        v3_cls = load_policy_class("ml_bc_v3", repo_root=ROOT, verify_interface=True)
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=8,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            pol = v3_cls(env.building_meta_data, env.action_spec)
            raw_obs = info["raw_obs"]
            act1 = pol.get_action(raw_obs)
            self.assertEqual(act1["continuous_action"].dtype, np.float32)
            self.assertEqual(act1["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.isfinite(act1["continuous_action"])))
            self.assertTrue(np.all(np.abs(act1["continuous_action"]) <= 1.0 + 1e-6))
            self.assertTrue(np.all((act1["discrete_action"] == 0) | (act1["discrete_action"] == 1)))
            pol2 = v3_cls(env.building_meta_data, env.action_spec)
            act2 = pol2.get_action(raw_obs)
            np.testing.assert_array_equal(act1["discrete_action"], act2["discrete_action"])
            np.testing.assert_allclose(act1["continuous_action"], act2["continuous_action"], atol=0.0)

    def test_ml_bc_v3_kaggle_server_entrypoint_and_edge_case_compatibility(self):
        import copy
        import json
        import subprocess
        import tempfile
        from submissions.registry import load_policy_class

        v3_path = ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v3.py"
        src = v3_path.read_text(encoding="utf-8")
        # 1. Must include Kaggle SmartBuildingsInferenceServer __main__ entrypoint & compile in notebook cell
        self.assertIn("SmartBuildingsInferenceServer", src)
        self.assertIn("smart_buildings_inference_server.Policy", src)
        self.assertNotIn("from __future__ import annotations", src)
        self.assertNotIn("@dataclass", src)
        compile("import os\n" + src, str(v3_path), "exec")

        v3_cls = load_policy_class("ml_bc_v3", repo_root=ROOT, verify_interface=True)
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=4,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            meta = copy.deepcopy(env.building_meta_data)
            spec = env.action_spec
            raw_obs = np.asarray(info["raw_obs"], dtype=np.float32)

            base_act = v3_cls(meta, spec).get_action(raw_obs)

            # JSON dict action_spec (gateway serialization)
            json_spec = {
                "continuous_action": {"shape": [meta["n_continuous_action"]]},
                "discrete_action": {"shape": [meta["n_discrete_action"]]},
            }
            act_json = v3_cls(meta, json_spec).get_action(raw_obs)
            np.testing.assert_array_equal(act_json["continuous_action"], base_act["continuous_action"])
            np.testing.assert_array_equal(act_json["discrete_action"], base_act["discrete_action"])

            # Out-of-order AHU keys (K>=10 lexicographic serialization)
            meta_lex = copy.deepcopy(meta)
            ahu_keys = list(meta["ahu_zone_assignments"].keys())
            meta_lex["ahu_zone_assignments"] = {
                k: meta["ahu_zone_assignments"][k] for k in [ahu_keys[0], ahu_keys[2], ahu_keys[1]] + ahu_keys[3:]
            }
            act_lex = v3_cls(meta_lex, json_spec).get_action(raw_obs)
            np.testing.assert_array_equal(act_lex["continuous_action"], base_act["continuous_action"])
            np.testing.assert_array_equal(act_lex["discrete_action"], base_act["discrete_action"])

            # occupancy_normalization_constant=None + 2D obs
            meta_occ_none = copy.deepcopy(meta)
            meta_occ_none["occupancy_normalization_constant"] = None
            act_occ = v3_cls(meta_occ_none, None).get_action(raw_obs.reshape(1, -1))
            np.testing.assert_array_equal(act_occ["continuous_action"], base_act["continuous_action"])

            # Missing optional sensor + NaN sensor resilience
            meta_miss = copy.deepcopy(meta)
            meta_miss["observation_field_names"] = [
                (n + "_absent" if n == "hws_differential_pressure_sensor" else n)
                for n in meta["observation_field_names"]
            ]
            obs_nan = raw_obs.copy()
            obs_nan[0] = np.nan
            act_miss = v3_cls(meta_miss, json_spec).get_action(obs_nan)
            self.assertTrue(np.all(np.isfinite(act_miss["continuous_action"])))
            self.assertTrue(np.all(np.abs(act_miss["continuous_action"]) <= 1.0))

            # Isolated python -I execution of the __main__ Kaggle inference server block
            def _jsonable(o):
                if isinstance(o, np.ndarray):
                    return o.tolist()
                if isinstance(o, dict):
                    return {str(k): _jsonable(v) for k, v in o.items()}
                if isinstance(o, (list, tuple, set, frozenset)):
                    return [_jsonable(x) for x in o]
                if isinstance(o, np.integer):
                    return int(o)
                if isinstance(o, np.floating):
                    return float(o)
                return o

            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                kdir = tmp_p / "fake_kaggle" / "kaggle_evaluation"
                kdir.mkdir(parents=True)
                (kdir / "__init__.py").write_text("", encoding="utf-8")
                (tmp_p / "meta.json").write_text(json.dumps(_jsonable(meta)), encoding="utf-8")
                (tmp_p / "obs.json").write_text(json.dumps(raw_obs.tolist()), encoding="utf-8")
                (kdir / "smart_buildings_inference_server.py").write_text(
                    "import json, pathlib, numpy as np\n"
                    "class Policy:\n"
                    "    def __init__(self, building_meta_data, action_spec): pass\n"
                    "class SmartBuildingsInferenceServer:\n"
                    "    def __init__(self, policy_cls): self.policy_cls = policy_cls\n"
                    "    def run(self, competition_data_folder):\n"
                    f"        m = json.loads(pathlib.Path({str(tmp_p / 'meta.json')!r}).read_text())\n"
                    f"        o = np.asarray(json.loads(pathlib.Path({str(tmp_p / 'obs.json')!r}).read_text()), dtype=np.float32)\n"
                    "        sp = {'continuous_action': {'shape': [m['n_continuous_action']]}, 'discrete_action': {'shape': [m['n_discrete_action']]}}\n"
                    "        pol = self.policy_cls(m, sp)\n"
                    "        act = pol.get_action(o)\n"
                    "        assert act['continuous_action'].dtype == np.float32\n"
                    "        assert act['discrete_action'].dtype == np.int32\n"
                    "        print('KAGGLE_MOCK_OK')\n",
                    encoding="utf-8",
                )
                harness = tmp_p / "run_sub.py"
                harness.write_text(
                    src.replace(
                        'Path("/kaggle/input/competitions/neurips-2026-smart-buildings")',
                        f'Path({str(tmp_p / "fake_kaggle")!r})',
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [sys.executable, "-I", str(harness)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
                self.assertIn("KAGGLE_MOCK_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
