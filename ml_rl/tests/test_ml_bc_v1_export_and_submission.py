"""Task 2.2 unit & integration tests: NumPy export parity, standalone submission,
official metadata compatibility, variable-size inference, weight integrity, and registry."""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.data.dataset import OfflineTrajectoryDataset
from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE
from ml_rl.export.numpy_bc_v1 import (
    EXPECTED_PARAM_COUNT,
    DeepSetsBCV1NumPy,
    canonical_weights_sha256,
    decode_weights_base64,
    encode_weights_base64,
)
from ml_rl.training.inference_torch import TorchBCTransferPolicy
from ml_rl.training.model_bc_v1 import DeepSetsBCConfig, DeepSetsBCV1
from submissions.registry import (
    compute_sha256,
    discover_policy_map,
    load_policy_class,
    load_registry,
    verify_registry_hashes,
)

SUBMISSION_PATH = ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v1.py"
BEST_CKPT_PATH = (
    ROOT / "results" / "ml_rl_runs" / "ml_bc_v1_train_seed42" / "checkpoints" / "best_val.pt"
)


def _load_submission_module():
    spec = importlib.util.spec_from_file_location("test_loaded_ml_bc_v1", str(SUBMISSION_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class MLBCV1ExportAndSubmissionTests(unittest.TestCase):
    def test_weight_integrity_and_tamper_detection(self):
        mod = _load_submission_module()
        weights = mod._decode_embedded_weights(mod.EMBEDDED_WEIGHTS_B64, mod.EMBEDDED_WEIGHTS_SHA256)
        self.assertEqual(sum(int(v.size) for v in weights.values()), EXPECTED_PARAM_COUNT)
        for k, v in weights.items():
            self.assertEqual(v.dtype, np.float32, k)
            self.assertTrue(np.all(np.isfinite(v)), k)
        self.assertEqual(canonical_weights_sha256(weights), mod.EMBEDDED_WEIGHTS_SHA256)

        # Round-trip encode/decode must preserve exact SHA-256
        re_b64 = encode_weights_base64(weights)
        re_w = decode_weights_base64(re_b64, expected_sha256=mod.EMBEDDED_WEIGHTS_SHA256)
        for k in weights:
            np.testing.assert_array_equal(weights[k], re_w[k])

        # Tampered checksum MUST raise ValueError
        with self.assertRaises(ValueError):
            decode_weights_base64(re_b64, expected_sha256="0" * 64)

    def test_numpy_variable_sizes_empty_pooling_numerical_stability_and_permutation_equivariance(self):
        mod = _load_submission_module()
        weights = mod._decode_embedded_weights(mod.EMBEDDED_WEIGHTS_B64, mod.EMBEDDED_WEIGHTS_SHA256)
        eng = DeepSetsBCV1NumPy(weights)
        rng = np.random.default_rng(123)

        # Variable sizes including K=1,V=1; K=3,V=30; K=9,V=85; K=11,V=101 + empty AHU pooling group
        for K, V in ((1, 1), (3, 30), (9, 85), (11, 101)):
            xg = rng.normal(0, 1, size=(D_GLOBAL,)).astype(np.float32)
            xp = rng.normal(0, 1, size=(D_PLANT,)).astype(np.float32)
            xa = rng.normal(0, 1, size=(K, D_AHU)).astype(np.float32)
            xz = rng.normal(0, 1, size=(V, D_ZONE)).astype(np.float32)
            z2a = rng.integers(0, K, size=(V,), dtype=np.int64)
            if K >= 3:
                # Force last AHU to have zero serving zones (empty pooling group)
                z2a = np.minimum(z2a, K - 2)
            out = eng.forward_single(xg, xp, xa, xz, z2a)
            self.assertEqual(out["ahu_discrete_logits"].shape, (K,))
            self.assertEqual(out["plant_continuous"].shape, (2,))
            self.assertEqual(out["ahu_continuous"].shape, (K, 3))
            self.assertEqual(out["zone_continuous"].shape, (V, 2))
            for k, arr in out.items():
                self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite {k} for K={K},V={V}")
                if "continuous" in k:
                    self.assertTrue(np.all(arr >= -1.0) and np.all(arr <= 1.0))

        # Extreme observation stress test -> still strictly finite and bounded
        out_ext = eng.forward_single(
            np.full((D_GLOBAL,), 50.0, dtype=np.float32),
            np.full((D_PLANT,), -50.0, dtype=np.float32),
            np.full((4, D_AHU), 25.0, dtype=np.float32),
            np.full((12, D_ZONE), -25.0, dtype=np.float32),
            np.full((12,), -1, dtype=np.int64),  # all unmapped
        )
        for k, arr in out_ext.items():
            self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite extreme {k}")

        # Exact permutation equivariance over both AHUs and Zones
        K, V = 5, 19
        xg = rng.normal(0, 1, size=(D_GLOBAL,)).astype(np.float32)
        xp = rng.normal(0, 1, size=(D_PLANT,)).astype(np.float32)
        xa = rng.normal(0, 1, size=(K, D_AHU)).astype(np.float32)
        xz = rng.normal(0, 1, size=(V, D_ZONE)).astype(np.float32)
        z2a = rng.integers(0, K, size=(V,), dtype=np.int64)
        o_orig = eng.forward_single(xg, xp, xa, xz, z2a)

        perm_a = np.array([3, 0, 4, 1, 2], dtype=np.int64)
        inv_a = np.argsort(perm_a)
        perm_z = rng.permutation(V)
        o_perm = eng.forward_single(xg, xp, xa[perm_a], xz[perm_z], inv_a[z2a[perm_z]])

        np.testing.assert_allclose(o_perm["plant_discrete_logits"], o_orig["plant_discrete_logits"], atol=1e-5)
        np.testing.assert_allclose(o_perm["plant_continuous"], o_orig["plant_continuous"], atol=1e-5)
        np.testing.assert_allclose(o_perm["ahu_discrete_logits"], o_orig["ahu_discrete_logits"][perm_a], atol=1e-5)
        np.testing.assert_allclose(o_perm["ahu_continuous"], o_orig["ahu_continuous"][perm_a], atol=1e-5)
        np.testing.assert_allclose(o_perm["zone_continuous"], o_orig["zone_continuous"][perm_z], atol=1e-5)

    def test_pytorch_vs_numpy_parity_on_random_and_real_dataset(self):
        mod = _load_submission_module()
        weights = mod._decode_embedded_weights(mod.EMBEDDED_WEIGHTS_B64, mod.EMBEDDED_WEIGHTS_SHA256)
        eng = DeepSetsBCV1NumPy(weights)

        pt_model = DeepSetsBCV1(DeepSetsBCConfig())
        pt_model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()})
        pt_model.eval()

        # 1. Random variable-size inputs + empty pooling group
        rng = np.random.default_rng(7)
        for K, V in ((2, 6), (5, 25)):
            xg = rng.normal(0, 1, size=(1, D_GLOBAL)).astype(np.float32)
            xp = rng.normal(0, 1, size=(1, D_PLANT)).astype(np.float32)
            xa = rng.normal(0, 1, size=(1, K, D_AHU)).astype(np.float32)
            xz = rng.normal(0, 1, size=(1, V, D_ZONE)).astype(np.float32)
            z2a = np.minimum(rng.integers(0, K, size=(1, V), dtype=np.int64), max(K - 2, 0))
            am = np.ones((1, K), dtype=np.bool_)
            zm = np.ones((1, V), dtype=np.bool_)
            with torch.no_grad():
                po = pt_model(
                    torch.from_numpy(xg),
                    torch.from_numpy(xp),
                    torch.from_numpy(xa),
                    torch.from_numpy(xz),
                    torch.from_numpy(z2a),
                    torch.from_numpy(am),
                    torch.from_numpy(zm),
                )
            no = eng.forward_batch(xg, xp, xa, xz, z2a, am, zm)
            for k in no:
                diff = float(np.max(np.abs(po[k].numpy() - no[k])))
                self.assertLessEqual(diff, 1e-5, f"Parity diff {diff} > 1e-5 on {k}")

        # 2. Real train_bc_v9_7d dataset samples (if present locally)
        ds_dir = ROOT / "results" / "ml_rl_datasets" / "train_bc_v9_7d"
        if (ds_dir / "manifest.json").is_file():
            ds = OfflineTrajectoryDataset(ds_dir, verify_sha256=False)
            traj = ds.get_episode(0)
            for t in range(0, min(traj.num_transitions, 64), 4):
                with torch.no_grad():
                    po = pt_model(
                        torch.from_numpy(traj.global_features[t : t + 1]),
                        torch.from_numpy(traj.plant_features[t : t + 1]),
                        torch.from_numpy(traj.ahu_features[t : t + 1]),
                        torch.from_numpy(traj.zone_features[t : t + 1]),
                        torch.from_numpy(traj.zone_to_ahu.astype(np.int64)[None, :]),
                        torch.ones((1, traj.num_ahus), dtype=torch.bool),
                        torch.ones((1, traj.num_zones), dtype=torch.bool),
                    )
                no = eng.forward_single(
                    traj.global_features[t],
                    traj.plant_features[t],
                    traj.ahu_features[t],
                    traj.zone_features[t],
                    traj.zone_to_ahu,
                )
                for k in no:
                    diff = float(np.max(np.abs(po[k][0].numpy() - no[k])))
                    self.assertLessEqual(diff, 1e-5, f"Dataset parity diff {diff} > 1e-5 on {k} @ t={t}")

    def test_standalone_isolated_execution_without_repo_or_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "ml_bc_v1.py"
            shutil.copy2(SUBMISSION_PATH, dst)
            code = (
                "import importlib.util, sys, numpy as np\n"
                "spec = importlib.util.spec_from_file_location('isolated_sub', 'ml_bc_v1.py')\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "assert 'torch' not in sys.modules\n"
                "assert not any(k == 'ml_rl' or k.startswith('ml_rl.') for k in sys.modules)\n"
                "assert mod.SUBMISSION_PROVENANCE['uses_physics_controller'] is False\n"
                "assert mod.SUBMISSION_PROVENANCE['requires_torch'] is False\n"
                "eng = mod._get_engine()\n"
                "out = eng.forward(np.zeros(25, np.float32), np.zeros(12, np.float32), "
                "np.zeros((2, 22), np.float32), np.zeros((6, 20), np.float32), "
                "np.array([0, 0, 0, 1, 1, 1], np.int64))\n"
                "assert np.all(np.isfinite(out['zone_continuous']))\n"
                "print('OK')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertEqual(proc.stdout.strip(), "OK")

    def test_official_metadata_multistep_parity_reset_and_causal_history(self):
        os.environ["MPLBACKEND"] = "Agg"
        from absl import logging
        import gin
        from smart_buildings import evaluate

        logging.set_verbosity(logging.ERROR)
        mod = _load_submission_module()
        weights = mod._decode_embedded_weights(mod.EMBEDDED_WEIGHTS_B64, mod.EMBEDDED_WEIGHTS_SHA256)
        pt_model = DeepSetsBCV1(DeepSetsBCConfig())
        pt_model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()})
        pt_model.eval()

        cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
        random.seed(42)
        np.random.seed(42)
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(cfg_dir / "config.gin"))
            gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", 17321)

        env = evaluate.hybrid_action_environment.HybridActionEnvironment()
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, cfg_dir)
        self.assertNotIn("occupancy_normalization_constant", meta)
        spec = env.action_spec()

        sub_pol = mod.TransferPolicy(meta, spec)
        pt_pol = TorchBCTransferPolicy(meta, spec, model=pt_model, discrete_threshold=0.5)

        obs, _ = env.reset()
        obs_arr = np.asarray(obs, dtype=np.float32)
        obs_seq = [obs_arr.copy()]
        act_seq_run1 = []

        for _ in range(12):
            act_sub = sub_pol.get_action(obs_arr)
            act_pt = pt_pol.get_action(obs_arr)
            self.assertEqual(act_sub["continuous_action"].dtype, np.float32)
            self.assertEqual(act_sub["discrete_action"].dtype, np.int32)
            self.assertEqual(act_sub["continuous_action"].shape, spec["continuous_action"].shape)
            self.assertEqual(act_sub["discrete_action"].shape, spec["discrete_action"].shape)
            self.assertTrue(np.all(np.isfinite(act_sub["continuous_action"])))
            self.assertTrue(
                np.all(act_sub["continuous_action"] >= -1.0)
                and np.all(act_sub["continuous_action"] <= 1.0)
            )
            self.assertTrue(set(np.unique(act_sub["discrete_action"]).tolist()).issubset({0, 1}))
            np.testing.assert_array_equal(act_sub["discrete_action"], act_pt["discrete_action"])
            np.testing.assert_allclose(
                act_sub["continuous_action"], act_pt["continuous_action"], atol=1e-5
            )
            # Previous executed action matches returned action
            np.testing.assert_array_equal(
                sub_pol._prev_executed_action["continuous_action"], act_sub["continuous_action"]
            )
            act_seq_run1.append(act_sub)
            next_obs, _, _, _, _ = env.step(act_sub)
            obs_arr = np.asarray(next_obs, dtype=np.float32)
            obs_seq.append(obs_arr.copy())

        # Episode reset parity: replaying exact same obs prefix reproduces bit-for-bit identical actions
        sub_pol.reset()
        self.assertIsNone(sub_pol._prev_executed_action)
        for i, o in enumerate(obs_seq[:12]):
            a2 = sub_pol.get_action(o)
            np.testing.assert_array_equal(a2["discrete_action"], act_seq_run1[i]["discrete_action"])
            np.testing.assert_array_equal(a2["continuous_action"], act_seq_run1[i]["continuous_action"])

        if hasattr(env, "close"):
            env.close()
        del env
        gc.collect()

    def test_registry_integration_and_best_tracker_guard(self):
        reg = load_registry(verify_paths=True, verify_hashes=True)
        hashes = verify_registry_hashes()
        self.assertIn("ml_bc_v1", hashes)
        self.assertEqual(hashes["ml_bc_v1"], compute_sha256(SUBMISSION_PATH))

        entries = {p["id"]: p for p in reg["policies"]}
        self.assertEqual(entries["ml_bc_v1"]["category"], "machine_learning")
        self.assertEqual(entries["ml_bc_v1"]["status"], "Experimental")
        # Never claim Best without full 30x8640 benchmark
        self.assertIsNone(reg["best_trackers"]["best_ml"]["policy_id"])
        self.assertIsNone(reg["best_trackers"]["best_overall"]["policy_id"])

        cls = load_policy_class("ml_bc_v1", verify_interface=True)
        self.assertEqual(cls.name, "ml_bc_v1")
        pmap = discover_policy_map()
        self.assertIn("ml_bc_v1", pmap)


if __name__ == "__main__":
    unittest.main()
