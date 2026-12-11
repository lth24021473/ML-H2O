"""Essential immutability, zero-flag parity, action validity, and Kaggle server tests for v_12_physics.py."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from submissions.registry import load_policy_module

REPO_ROOT = Path(__file__).resolve().parents[2]
V12_PATH = REPO_ROOT / "submissions" / "physics" / "adaptive_empc" / "v_12_physics.py"
FROZEN_SHAS_LF = {
    REPO_ROOT / "submissions" / "physics" / "adaptive_empc" / "v_9_plus.py": "94a65972f6ef41bf7ab7f174759902358be896033b859da0e61440e132c7eecb",
    REPO_ROOT / "submissions" / "physics" / "adaptive_empc" / "v_11_physics.py": "94bf2f9e493f491621cfe8a179dee1d610e03d7b06eabca7eca1431cf15f7e97",
    REPO_ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v1.py": "32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2",
    REPO_ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v2.py": "b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482",
    REPO_ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v3.py": "128f87d646d5cb79a48fbcdec482d0b9ffb8b6219a1d8edeac2963771e15d934",
    REPO_ROOT / "submissions" / "hybrid" / "physics_rl" / "hybrid_v9_plus_res_v1.py": "86dbfcae13abe5d221a9de5b76843c085abe928ac6cc958012da32a887092c4a",
}


class TestV12Physics(unittest.TestCase):
    def test_frozen_v11_v9p_ml_hybrid_unchanged(self) -> None:
        for path, expected in FROZEN_SHAS_LF.items():
            with self.subTest(path=str(path.name)):
                self.assertTrue(path.exists())
                actual = hashlib.sha256(
                    path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
                ).hexdigest()
                self.assertEqual(actual, expected)

    def test_v12_zero_flag_exact_parity_with_v11(self) -> None:
        v11_mod = load_policy_module("v_11_physics")
        os.environ["V12_TUNE"] = json.dumps({"v12_single_buffer_nv": 0})
        try:
            spec = importlib.util.spec_from_file_location("v12_zero_test", str(V12_PATH))
            assert spec is not None and spec.loader is not None
            v12_zero = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(v12_zero)
        finally:
            os.environ.pop("V12_TUNE", None)

        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="phoenix_5",
            max_steps=16,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            p0 = v11_mod.TransferPolicy(env.building_meta_data, env.action_spec)
            p1 = v12_zero.TransferPolicy(env.building_meta_data, env.action_spec)
            obs = info["raw_obs"]
            for _ in range(12):
                a0 = p0.get_action(obs)
                a1 = p1.get_action(obs)
                self.assertEqual(
                    float(np.max(np.abs(a0["continuous_action"] - a1["continuous_action"]))),
                    0.0,
                )
                self.assertEqual(
                    int(np.max(np.abs(a0["discrete_action"] - a1["discrete_action"]))),
                    0,
                )
                _, _, _, _, si = env.step(a1)
                obs = si["raw_obs"]
        gc.collect()

    def test_v12_default_action_validity_and_isolated_kaggle_server(self) -> None:
        self.assertTrue(V12_PATH.exists())
        spec = importlib.util.spec_from_file_location("v12_default_test", str(V12_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with SmartBuildingMLRLEnv(
            building="building_train_1",
            weather="phoenix_5",
            max_steps=16,
            occupancy_seed=17321,
            random_seed=42,
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
            meta = env.building_meta_data
            aspec = env.action_spec
            pol = mod.TransferPolicy(meta, aspec)
            obs = info["raw_obs"]
            cont_shape = tuple(aspec["continuous_action"].shape)
            disc_shape = tuple(aspec["discrete_action"].shape)
            for _ in range(12):
                act = pol.get_action(obs)
                self.assertEqual(act["continuous_action"].shape, cont_shape)
                self.assertEqual(act["discrete_action"].shape, disc_shape)
                self.assertEqual(act["continuous_action"].dtype, np.float32)
                self.assertEqual(act["discrete_action"].dtype, np.int32)
                self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
                self.assertTrue(np.all((act["continuous_action"] >= -1.0) & (act["continuous_action"] <= 1.0)))
                self.assertTrue(set(np.unique(act["discrete_action"]).tolist()).issubset({0, 1}))
                _, _, _, _, si = env.step(act)
                obs = si["raw_obs"]
            sample_obs = obs.copy()
        gc.collect()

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
        print("V12_ISOLATED_KAGGLE_MOCK_SERVER_PASS")
""",
                encoding="utf-8",
            )
            src_patched = V12_PATH.read_text(encoding="utf-8").replace(
                'Path("/kaggle/input/competitions/neurips-2026-smart-buildings")',
                f"Path({str(td_path)!r})",
            )
            sub_iso = td_path / "v12_iso.py"
            sub_iso.write_text(src_patched, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(sub_iso)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("V12_ISOLATED_KAGGLE_MOCK_SERVER_PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
