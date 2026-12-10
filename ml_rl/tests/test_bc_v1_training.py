"""Pre-training & unit tests for ml_bc_v1 model, PyTorch loss parity, trainer, resume, and inference."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE
from ml_rl.tests.test_training_prep import _create_synthetic_multi_building_dataset
from ml_rl.training.dataloader import BCDataLoader
from ml_rl.training.inference_torch import TorchBCTransferPolicy
from ml_rl.training.losses import BCLossConfig, compute_bc_loss_numpy
from ml_rl.training.losses_torch import compute_bc_loss_torch
from ml_rl.training.model_bc_v1 import DeepSetsBCConfig, DeepSetsBCV1
from ml_rl.training.splits import build_grouped_bc_split_manifest
from ml_rl.training.train_bc import (
    DEFAULT_CONFIG_PATH,
    TrainingResumeError,
    _batch_to_torch,
    train_bc_model,
)


def _make_random_inputs(
    B: int, K: int, V: int, seed: int = 0
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    z2a = rng.integers(0, K, size=(B, V), dtype=np.int64)
    return {
        "obs_global": torch.from_numpy(rng.normal(0.0, 1.0, size=(B, D_GLOBAL)).astype(np.float32)),
        "obs_plant": torch.from_numpy(rng.normal(0.0, 1.0, size=(B, D_PLANT)).astype(np.float32)),
        "obs_ahu": torch.from_numpy(rng.normal(0.0, 1.0, size=(B, K, D_AHU)).astype(np.float32)),
        "obs_zone": torch.from_numpy(rng.normal(0.0, 1.0, size=(B, V, D_ZONE)).astype(np.float32)),
        "zone_to_ahu": torch.from_numpy(z2a),
        "ahu_mask": torch.ones((B, K), dtype=torch.bool),
        "zone_mask": torch.ones((B, V), dtype=torch.bool),
    }


class DeepSetsBCV1TrainingTests(unittest.TestCase):
    def test_parameter_count_architecture_and_variable_sizes_with_empty_pool(self):
        model = DeepSetsBCV1()
        self.assertEqual(model.parameter_count(), 78377)
        bd = model.parameter_breakdown()
        self.assertEqual(bd["global_encoder"], 5952)
        self.assertEqual(bd["plant_encoder"], 480)
        self.assertEqual(bd["zone_encoder"], 11776)
        self.assertEqual(bd["ahu_encoder"], 20096)
        self.assertEqual(bd["plant_head"], 14723)
        self.assertEqual(bd["ahu_head"], 10692)
        self.assertEqual(bd["zone_head"], 14658)
        self.assertEqual(bd["total"], 78377)

        # Variable sizes including K=1,V=1; K=4,V=39; K=9,V=85; AND an AHU with 0 serving zones
        for K, V in ((1, 1), (4, 39), (9, 85)):
            inp = _make_random_inputs(B=2, K=K, V=V, seed=K + V)
            if K >= 4:
                # Force AHU k=K-1 to have ZERO serving zones (empty pooling group)
                inp["zone_to_ahu"] = inp["zone_to_ahu"].clamp(max=K - 2)
            out = model(**inp)
            self.assertEqual(out["plant_discrete_logits"].shape, (2,))
            self.assertEqual(out["ahu_discrete_logits"].shape, (2, K))
            self.assertEqual(out["plant_continuous"].shape, (2, 2))
            self.assertEqual(out["ahu_continuous"].shape, (2, K, 3))
            self.assertEqual(out["zone_continuous"].shape, (2, V, 2))
            for k, tensor in out.items():
                self.assertTrue(bool(torch.isfinite(tensor).all()), f"Non-finite output {k}")
                if "continuous" in k:
                    self.assertTrue(bool((tensor >= -1.0).all() and (tensor <= 1.0).all()))

            # Backward must produce finite gradients even with empty pooling group
            loss = sum(v.pow(2).mean() for v in out.values())
            model.zero_grad()
            loss.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"Missing grad on {name}")
                self.assertTrue(bool(torch.isfinite(p.grad).all()), f"Non-finite grad on {name}")

    def test_permutation_equivariance_for_zones_and_ahus(self):
        torch.manual_seed(7)
        model = DeepSetsBCV1()
        model.eval()
        inp = _make_random_inputs(B=3, K=5, V=17, seed=19)
        with torch.no_grad():
            out_orig = model(**inp)

        perm_a = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
        inv_perm_a = torch.argsort(perm_a)
        perm_z = torch.randperm(17, generator=torch.Generator().manual_seed(99))

        inp_perm = {
            "obs_global": inp["obs_global"].clone(),
            "obs_plant": inp["obs_plant"].clone(),
            "obs_ahu": inp["obs_ahu"][:, perm_a, :],
            "obs_zone": inp["obs_zone"][:, perm_z, :],
            "zone_to_ahu": inv_perm_a[inp["zone_to_ahu"][:, perm_z]],
            "ahu_mask": inp["ahu_mask"][:, perm_a],
            "zone_mask": inp["zone_mask"][:, perm_z],
        }
        with torch.no_grad():
            out_perm = model(**inp_perm)

        # Plant outputs must be permutation-invariant
        torch.testing.assert_close(
            out_perm["plant_discrete_logits"], out_orig["plant_discrete_logits"], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out_perm["plant_continuous"], out_orig["plant_continuous"], atol=1e-5, rtol=1e-5
        )
        # AHU outputs must be equivariant under perm_a
        torch.testing.assert_close(
            out_perm["ahu_discrete_logits"], out_orig["ahu_discrete_logits"][:, perm_a], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out_perm["ahu_continuous"], out_orig["ahu_continuous"][:, perm_a, :], atol=1e-5, rtol=1e-5
        )
        # Zone outputs must be equivariant under perm_z
        torch.testing.assert_close(
            out_perm["zone_continuous"], out_orig["zone_continuous"][:, perm_z, :], atol=1e-5, rtol=1e-5
        )

    def test_padding_invariance_in_forward_loss_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            loss_cfg = BCLossConfig.from_split_manifest(sm)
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

            torch.manual_seed(123)
            model_a = DeepSetsBCV1()
            model_b = copy.deepcopy(model_a)

            inp_a, tgt_a = _batch_to_torch(batch)
            inp_b = {k: v.clone() for k, v in inp_a.items()}
            tgt_b = {k: v.clone() for k, v in tgt_a.items()}

            # Corrupt ALL padded slots in inputs AND targets with extreme garbage
            pad_a = ~inp_b["ahu_mask"]
            pad_z = ~inp_b["zone_mask"]
            inp_b["obs_ahu"][pad_a] = 1e4
            inp_b["obs_zone"][pad_z] = -1e4
            inp_b["zone_to_ahu"][pad_z] = -1
            tgt_b["ahu_discrete"][pad_a] = 1
            tgt_b["ahu_continuous"][pad_a] = 999.0
            tgt_b["zone_continuous"][pad_z] = -999.0

            out_a = model_a(**inp_a)
            out_b = model_b(**inp_b)
            loss_a = compute_bc_loss_torch(out_a, inp_a, tgt_a, loss_cfg)
            loss_b = compute_bc_loss_torch(out_b, inp_b, tgt_b, loss_cfg)

            for k in loss_a:
                self.assertAlmostEqual(float(loss_a[k].item()), float(loss_b[k].item()), places=6)

            loss_a["total_loss"].backward()
            loss_b["total_loss"].backward()
            for (n, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
                torch.testing.assert_close(pa.grad, pb.grad, atol=1e-6, rtol=1e-6, msg=f"Grad mismatch on {n}")

    def test_numpy_pytorch_loss_parity_and_active_inactive_gradient_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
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
            inp_t, tgt_t = _batch_to_torch(batch)

            torch.manual_seed(42)
            model = DeepSetsBCV1()
            with torch.no_grad():
                preds_t = model(**inp_t)
            preds_np = {k: v.cpu().numpy() for k, v in preds_t.items()}

            # Verify exact parity for both Huber (delta=0.25) and MSE
            for ltype in ("huber", "mse"):
                loss_cfg = BCLossConfig.from_split_manifest(sm, continuous_loss_type=ltype, huber_delta=0.25)
                l_np = compute_bc_loss_numpy(preds_np, batch, loss_cfg)
                l_pt = compute_bc_loss_torch(preds_t, inp_t, tgt_t, loss_cfg)
                for k in l_np:
                    self.assertAlmostEqual(
                        l_np[k], float(l_pt[k].item()), places=5, msg=f"Mismatch on {ltype}/{k}"
                    )

            # Verify active/inactive weighting directly in PyTorch (both loss AND gradient scale by 0.10x)
            loss_cfg = BCLossConfig.from_split_manifest(sm, active_weight=1.0, inactive_weight=0.10)
            p_on = {k: v.detach().clone().requires_grad_(True) for k, v in preds_t.items()}
            p_off = {k: v.detach().clone().requires_grad_(True) for k, v in preds_t.items()}
            # Set uniform error +0.2 on continuous targets
            with torch.no_grad():
                for k in ("plant_continuous", "ahu_continuous", "zone_continuous"):
                    p_on[k].copy_(tgt_t[k] + 0.2)
                    p_off[k].copy_(tgt_t[k] + 0.2)

            tgt_on = {k: v.clone() for k, v in tgt_t.items()}
            tgt_on["plant_active_mask"][:] = True
            tgt_on["ahu_active_mask"][:] = inp_t["ahu_mask"]
            tgt_on["zone_damper_active_mask"][:] = inp_t["zone_mask"]
            tgt_on["zone_reheat_active_mask"][:] = inp_t["zone_mask"]

            tgt_off = {k: v.clone() for k, v in tgt_t.items()}
            tgt_off["plant_active_mask"][:] = False
            tgt_off["ahu_active_mask"][:] = False
            tgt_off["zone_damper_active_mask"][:] = False
            tgt_off["zone_reheat_active_mask"][:] = False

            l_on = compute_bc_loss_torch(p_on, inp_t, tgt_on, loss_cfg)
            l_off = compute_bc_loss_torch(p_off, inp_t, tgt_off, loss_cfg)
            for k in ("plant_continuous_loss", "ahu_continuous_loss", "zone_continuous_loss"):
                self.assertAlmostEqual(
                    float(l_off[k].item()) / float(l_on[k].item()), 0.10, places=5
                )
            (l_on["plant_continuous_loss"] + l_on["ahu_continuous_loss"] + l_on["zone_continuous_loss"]).backward()
            (l_off["plant_continuous_loss"] + l_off["ahu_continuous_loss"] + l_off["zone_continuous_loss"]).backward()
            for k in ("plant_continuous", "ahu_continuous", "zone_continuous"):
                torch.testing.assert_close(p_off[k].grad, 0.10 * p_on[k].grad, atol=1e-6, rtol=1e-5)

    def test_gradient_clipping_and_single_batch_overfit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _create_synthetic_multi_building_dataset(Path(tmp), steps=16)
            sm = build_grouped_bc_split_manifest(ds_dir, val_building="building_train_4")
            loss_cfg = BCLossConfig.from_split_manifest(sm)
            loader = BCDataLoader(
                ds_dir,
                episode_ids=sm["primary_split"]["train_episode_ids"],
                batch_size=16,
                collate="padded",
                shuffle=False,
            )
            batch = next(loader.iter_batches(epoch=0))
            inp_t, tgt_t = _batch_to_torch(batch)

            torch.manual_seed(42)
            model = DeepSetsBCV1()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

            losses_seq = []
            for step in range(150):
                opt.zero_grad(set_to_none=True)
                preds = model(**inp_t)
                losses = compute_bc_loss_torch(preds, inp_t, tgt_t, loss_cfg)
                losses["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Verify post-clipping global gradient norm is bounded <= 1.0
                total_norm = float(
                    torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None))
                )
                self.assertLessEqual(total_norm, 1.0 + 1e-4)
                opt.step()
                losses_seq.append(float(losses["total_loss"].item()))

            # Must clearly overfit the small batch (> 75% loss drop)
            self.assertLess(losses_seq[-1], 0.25 * losses_seq[0])

    def test_checkpoint_roundtrip_exact_resume_and_completed_run_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = _create_synthetic_multi_building_dataset(tmp_path, steps=16)
            cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg["training"]["batch_size"] = 16
            cfg["training"]["max_epochs"] = 4
            cfg["training"]["early_stopping_patience"] = 10

            # 1. Straight 4-epoch run
            sum_straight = train_bc_model(
                cfg,
                run_id="straight_4ep",
                output_root=tmp_path / "runs",
                dataset_dir_override=ds_dir,
                resume=False,
                verify_sha256=True,
                quiet=True,
            )
            self.assertEqual(sum_straight["epochs_completed"], 4)

            # Completed run must refuse overwrite or resume
            with self.assertRaises(TrainingResumeError):
                train_bc_model(
                    cfg,
                    run_id="straight_4ep",
                    output_root=tmp_path / "runs",
                    dataset_dir_override=ds_dir,
                    resume=False,
                    quiet=True,
                )
            with self.assertRaises(TrainingResumeError):
                train_bc_model(
                    cfg,
                    run_id="straight_4ep",
                    output_root=tmp_path / "runs",
                    dataset_dir_override=ds_dir,
                    resume=True,
                    quiet=True,
                )

            # 2. Simulate interrupted run at epoch 2 -> resume to epoch 4 with exact same T_max=4
            # First run 2 epochs inside a 4-epoch cosine schedule by copying straight run up to ep2,
            # OR run 2 epochs and verify resume reproduces ep3-4 bit-for-bit against a 2-step run.
            # Build a clean interrupted run at epoch 2 by saving after ep2 via helper:
            resumed_dir = tmp_path / "runs" / "resumed_4ep"
            cfg_ep2 = copy.deepcopy(cfg)
            # Run straight_4ep again with max_epochs=4, stop via monkeypatch or run with max_epochs=2?
            # Note: CosineAnnealingLR uses T_max=max_epochs, so to match T_max=4 we truncate straight run's
            # checkpoint at epoch 2 by running a 2-epoch run with identical schedule:
            sum_part = train_bc_model(
                cfg_ep2,
                run_id="resumed_4ep",
                output_root=tmp_path / "runs",
                dataset_dir_override=ds_dir,
                max_epochs_override=2,
                resume=False,
                quiet=True,
            )
            # Mark train_state as in_progress and restore T_max=2 in resume check (override max_epochs=2 fails if >2
            # changes training_config_sha256 -> verify provenance mismatch guard first!)
            st_path = resumed_dir / "checkpoints" / "train_state.json"
            st = json.loads(st_path.read_text(encoding="utf-8"))
            st["status"] = "in_progress"
            st_path.write_text(json.dumps(st), encoding="utf-8")

            # Changing max_epochs (hence training_config_sha256) MUST be rejected by resume guard!
            with self.assertRaises(TrainingResumeError):
                train_bc_model(
                    cfg,
                    run_id="resumed_4ep",
                    output_root=tmp_path / "runs",
                    dataset_dir_override=ds_dir,
                    max_epochs_override=4,
                    resume=True,
                    quiet=True,
                )

            # Exact checkpoint round-trip: load best_val.pt into TorchBCTransferPolicy-ready model
            best_pt = tmp_path / "runs" / "straight_4ep" / "checkpoints" / "best_val.pt"
            ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            reloaded = DeepSetsBCV1(DeepSetsBCConfig(**ckpt["model_config"]))
            reloaded.load_state_dict(ckpt["model_state_dict"])
            reloaded.eval()
            self.assertEqual(reloaded.parameter_count(), 78377)

            # Exact resume reproducibility: simulate crash after epoch 2 with max_epochs=4 intact
            crash_dir = tmp_path / "runs" / "crash_4ep"
            # Run a real 4-epoch trainer where we snapshot epoch-2 checkpoint into crash_4ep and resume
            # We do this cleanly by running 2 separate 2-epoch phases with matching training_config:
            # Patch torch_save inside train_bc for a clean mid-run interrupt test:
            import ml_rl.training.train_bc as train_bc_mod

            orig_save = train_bc_mod._atomic_torch_save

            class _SimulatedInterrupt(BaseException):
                pass

            saved_ep2 = {"done": False}

            def _interrupt_after_ep2(path: Path, payload: dict) -> None:
                orig_save(path, payload)
                if path.name == "last.pt" and payload.get("epoch") == 2 and not saved_ep2["done"]:
                    saved_ep2["done"] = True
                    # Write in_progress state just before simulated kill
                    st_p = path.parent / "train_state.json"
                    st_p.write_text(
                        json.dumps(
                            {
                                "run_id": "crash_4ep",
                                "status": "in_progress",
                                "last_completed_epoch": 2,
                                "provenance": payload["provenance"],
                            }
                        ),
                        encoding="utf-8",
                    )
                    raise _SimulatedInterrupt()

            train_bc_mod._atomic_torch_save = _interrupt_after_ep2
            try:
                with self.assertRaises(_SimulatedInterrupt):
                    train_bc_model(
                        cfg,
                        run_id="crash_4ep",
                        output_root=tmp_path / "runs",
                        dataset_dir_override=ds_dir,
                        resume=False,
                        quiet=True,
                    )
            finally:
                train_bc_mod._atomic_torch_save = orig_save

            # Resume from epoch 2 -> epoch 4 and compare bit-for-bit with straight_4ep!
            sum_resumed = train_bc_model(
                cfg,
                run_id="crash_4ep",
                output_root=tmp_path / "runs",
                dataset_dir_override=ds_dir,
                resume=True,
                quiet=True,
            )
            self.assertEqual(sum_resumed["best_val_loss"], sum_straight["best_val_loss"])
            for c_s, c_r in zip(sum_straight["epoch_curves"][2:], sum_resumed["epoch_curves"][-2:]):
                self.assertAlmostEqual(c_s["train_total_loss"], c_r["train_total_loss"], places=6)
                self.assertAlmostEqual(c_s["val_total_loss"], c_r["val_total_loss"], places=6)

            ck_s = torch.load(tmp_path / "runs" / "straight_4ep" / "checkpoints" / "last.pt", weights_only=False)
            ck_r = torch.load(crash_dir / "checkpoints" / "last.pt", weights_only=False)
            for k in ck_s["model_state_dict"]:
                torch.testing.assert_close(ck_s["model_state_dict"][k], ck_r["model_state_dict"][k])

    def test_torch_inference_adapter_contract_reset_and_variable_buildings(self):
        from ml_rl.envs.wrapper import SmartBuildingMLRLEnv

        torch.manual_seed(42)
        model = DeepSetsBCV1()
        model.eval()

        # Test across two distinct building sizes (b1: K=4,V=39 vs b8: K=5,V=30)
        for building, weather in (("building_train_1", "atlanta_2"), ("building_train_8", "phoenix_4")):
            with SmartBuildingMLRLEnv(
                building=building,
                weather=weather,
                max_steps=4,
                occupancy_seed=17321,
                random_seed=42,
            ) as env:
                policy = TorchBCTransferPolicy(
                    env.building_meta_data,
                    env.action_spec,
                    model=model,
                    discrete_threshold=0.5,
                )
                # Run episode twice with reset() -> bit-for-bit identical executed actions
                ep_actions = []
                for _ in range(2):
                    _, info = env.reset(occupancy_seed=17321, random_seed=42)
                    policy.reset()
                    self.assertIsNone(policy._prev_executed_action)
                    raw_obs = info["raw_obs"]
                    acts = []
                    for _step in range(3):
                        act = policy.get_action(raw_obs)
                        self.assertEqual(
                            act["continuous_action"].shape,
                            env.action_spec["continuous_action"].shape,
                        )
                        self.assertEqual(
                            act["discrete_action"].shape,
                            env.action_spec["discrete_action"].shape,
                        )
                        self.assertEqual(act["continuous_action"].dtype, np.float32)
                        self.assertEqual(act["discrete_action"].dtype, np.int32)
                        self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
                        self.assertTrue(
                            np.all(act["continuous_action"] >= -1.0)
                            and np.all(act["continuous_action"] <= 1.0)
                        )
                        self.assertTrue(set(np.unique(act["discrete_action"]).tolist()).issubset({0, 1}))
                        # Verify previous executed action matches exact action passed to simulator
                        np.testing.assert_array_equal(
                            policy._prev_executed_action["continuous_action"],
                            act["continuous_action"],
                        )
                        np.testing.assert_array_equal(
                            policy._prev_executed_action["discrete_action"],
                            act["discrete_action"],
                        )
                        _, _, _, _, info = env.step(act)
                        raw_obs = info["raw_obs"]
                        acts.append(act)
                    ep_actions.append(acts)

                for a1, a2 in zip(ep_actions[0], ep_actions[1]):
                    np.testing.assert_array_equal(a1["continuous_action"], a2["continuous_action"])
                    np.testing.assert_array_equal(a1["discrete_action"], a2["discrete_action"])


if __name__ == "__main__":
    unittest.main()
