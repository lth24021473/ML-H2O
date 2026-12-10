"""Essential regression & packaging tests for Task 4 Hybrid Physics (v_9_plus) + Residual RL."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.hybrid.train_coord_residual_rl import _allowed_train_set, eval_scenarios
from ml_rl.hybrid.v9_plus_hybrid import (
    HybridV9PlusResidualPolicy,
    default_zero_hybrid_weights,
    hybrid_weights_sha256,
)
from submissions.registry import load_policy_module

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_V9_PLUS_PATH = REPO_ROOT / "submissions" / "physics" / "adaptive_empc" / "v_9_plus.py"
FROZEN_V9_PLUS_LF_SHA256 = "94a65972f6ef41bf7ab7f174759902358be896033b859da0e61440e132c7eecb"
HYBRID_SUB_PATH = REPO_ROOT / "submissions" / "hybrid" / "physics_rl" / "hybrid_v9_plus_res_v1.py"


class TestTask4HybridV9Plus(unittest.TestCase):
    def test_frozen_v9_plus_sha256_immutable(self) -> None:
        self.assertTrue(FROZEN_V9_PLUS_PATH.exists())
        lf_bytes = FROZEN_V9_PLUS_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
        actual = hashlib.sha256(lf_bytes).hexdigest()
        self.assertEqual(actual, FROZEN_V9_PLUS_LF_SHA256)

    def test_leakage_guard_rejects_val_fast_dev_and_strict_ood(self) -> None:
        allowed = _allowed_train_set()
        zero_w = default_zero_hybrid_weights()
        forbidden = [
            ("building_train_4", "fairbanks_4"),  # internal_val
            ("building_train_8", "fairbanks_8"),  # fast_dev
            ("building_train_7", "singapore_6"),  # fast_dev
            ("building_proc_2101", "seattle_4"),  # strict_final_ood
        ]
        for b, w in forbidden:
            with self.subTest(building=b, weather=w):
                with self.assertRaises((ValueError, RuntimeError)):
                    eval_scenarios(((b, w, 4),), zero_w, allowed)

    def test_zero_residual_exact_identity_and_history_sync(self) -> None:
        v9p_mod = load_policy_module("v_9_plus")
        zero_w = default_zero_hybrid_weights()
        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=16,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            p_base = v9p_mod.TransferPolicy(env.building_meta_data, env.action_spec)
            p_hyb = HybridV9PlusResidualPolicy(
                env.building_meta_data, env.action_spec, hybrid_weights=zero_w
            )
            raw_obs = info["raw_obs"]
            for _ in range(12):
                a_base = p_base.get_action(raw_obs)
                a_hyb = p_hyb.get_action(raw_obs)
                self.assertEqual(
                    float(np.max(np.abs(a_base["continuous_action"] - a_hyb["continuous_action"]))),
                    0.0,
                )
                self.assertEqual(
                    int(np.max(np.abs(a_base["discrete_action"] - a_hyb["discrete_action"]))),
                    0,
                )
                _, _, _, _, s_info = env.step(a_hyb)
                raw_obs = s_info["raw_obs"]
            np.testing.assert_array_equal(p_base.t_air_est, p_hyb.base.t_air_est)
            np.testing.assert_array_equal(p_base.t_mass_est, p_hyb.base.t_mass_est)
            np.testing.assert_array_equal(p_base.prev_ahu_on, p_hyb.base.prev_ahu_on)
            np.testing.assert_array_equal(p_base.prev_zone_f_act, p_hyb.base.prev_zone_f_act)
            self.assertEqual(p_base.last_water_sp_cmd, p_hyb.base.last_water_sp_cmd)
        gc.collect()

    def test_standalone_submission_parity_validity_and_isolated_kaggle_server(self) -> None:
        self.assertTrue(HYBRID_SUB_PATH.exists(), f"Missing exported submission: {HYBRID_SUB_PATH}")
        spec = importlib.util.spec_from_file_location("test_hybrid_sub", str(HYBRID_SUB_PATH))
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Verify embedded weights checksum & provenance
        loaded_w = mod._load_verified_hybrid_weights()
        self.assertEqual(hybrid_weights_sha256(loaded_w), mod._HYBRID_WEIGHTS_SHA256)
        self.assertFalse(mod.HYBRID_PROVENANCE["requires_torch"])
        self.assertTrue(mod.HYBRID_PROVENANCE["kaggle_inference_server_entrypoint"])

        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="fairbanks_1",
            max_steps=16,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            meta = env.building_meta_data
            aspec = env.action_spec
            p_repo = HybridV9PlusResidualPolicy(meta, aspec, hybrid_weights=loaded_w)
            p_exp = mod.TransferPolicy(meta, aspec)
            raw_obs = info["raw_obs"]
            cont_shape = tuple(aspec["continuous_action"].shape)
            disc_shape = tuple(aspec["discrete_action"].shape)

            for _ in range(12):
                a1 = p_repo.get_action(raw_obs)
                a2 = p_exp.get_action(raw_obs)
                self.assertEqual(
                    float(np.max(np.abs(a1["continuous_action"] - a2["continuous_action"]))),
                    0.0,
                )
                self.assertEqual(
                    int(np.max(np.abs(a1["discrete_action"] - a2["discrete_action"]))),
                    0,
                )
                self.assertEqual(a2["continuous_action"].shape, cont_shape)
                self.assertEqual(a2["discrete_action"].shape, disc_shape)
                self.assertEqual(a2["continuous_action"].dtype, np.float32)
                self.assertEqual(a2["discrete_action"].dtype, np.int32)
                self.assertTrue(np.all(np.isfinite(a2["continuous_action"])))
                self.assertTrue(np.all((a2["continuous_action"] >= -1.0) & (a2["continuous_action"] <= 1.0)))
                self.assertTrue(set(np.unique(a2["discrete_action"]).tolist()).issubset({0, 1}))
                _, _, _, _, s_info = env.step(a2)
                raw_obs = s_info["raw_obs"]
            sample_obs = raw_obs.copy()
        gc.collect()

        # Isolated `python -I` mock Kaggle SmartBuildingsInferenceServer test (no ml_rl, no torch)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ke = td_path / "kaggle_evaluation"
            ke.mkdir(parents=True)
            with (td_path / "payload.pkl").open("wb") as f:
                pickle.dump(
                    {
                        "meta": meta,
                        "obs": sample_obs,
                        "cont_shape": cont_shape,
                        "disc_shape": disc_shape,
                    },
                    f,
                )
            (ke / "smart_buildings_inference_server.py").write_text(
                """
import pathlib, pickle, sys
import numpy as np

class Policy:
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec

class SmartBuildingsInferenceServer:
    def __init__(self, policy_cls):
        self.policy_cls = policy_cls
    def run(self, competition_data_folder):
        assert "torch" not in sys.modules
        assert "ml_rl" not in sys.modules
        with (pathlib.Path(competition_data_folder) / "payload.pkl").open("rb") as f:
            d = pickle.load(f)
        aspec = {
            "continuous_action": {"shape": tuple(d["cont_shape"]), "dtype": "float32", "minimum": -1.0, "maximum": 1.0},
            "discrete_action": {"shape": tuple(d["disc_shape"]), "dtype": "int32", "minimum": 0, "maximum": 1},
        }
        pol = self.policy_cls(d["meta"], aspec)
        act = pol.get_action(np.asarray(d["obs"], dtype=np.float32))
        assert act["continuous_action"].shape == tuple(d["cont_shape"])
        assert act["discrete_action"].shape == tuple(d["disc_shape"])
        assert act["continuous_action"].dtype == np.float32
        assert act["discrete_action"].dtype == np.int32
        assert np.all(np.isfinite(act["continuous_action"]))
        assert np.all((act["continuous_action"] >= -1.0) & (act["continuous_action"] <= 1.0))
        assert set(np.unique(act["discrete_action"]).tolist()).issubset({0, 1})
        print("ISOLATED_KAGGLE_MOCK_SERVER_PASS")
""",
                encoding="utf-8",
            )
            src_patched = HYBRID_SUB_PATH.read_text(encoding="utf-8").replace(
                'Path("/kaggle/input/competitions/neurips-2026-smart-buildings")',
                f"Path({str(td_path)!r})",
            )
            sub_iso = td_path / "sub_iso.py"
            sub_iso.write_text(src_patched, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(sub_iso)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ISOLATED_KAGGLE_MOCK_SERVER_PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
