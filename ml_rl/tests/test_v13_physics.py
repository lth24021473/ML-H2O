"""Synthetic causality, physics, and single-file inference checks for V13."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from ml_rl.tests.test_representation_and_codec import _build_synthetic_building


POLICY_DIR = Path(__file__).resolve().parents[2] / "submissions" / "physics" / "adaptive_empc"
ACTIVE_FLAGS = {"causal_internal_gains": 1, "symmetric_conduction_rls": 1}


def _load_policy(version: int, flags: dict[str, int] | None = None):
    path = POLICY_DIR / f"v_{version}_physics.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    env = {"V9_TUNE": "", "V9_PLUS_TUNE": "", "V11_TUNE": "", "V13_TUNE": json.dumps(flags or {})}
    with mock.patch.dict(os.environ, env):
        spec.loader.exec_module(module)
    return module


def _set_observation(policy, obs: np.ndarray, hour: float, now: bool, soon: bool, occupants: float):
    phase = 2.0 * math.pi * hour / 24.0
    obs[policy.hod_sin_idx] = math.sin(phase)
    obs[policy.hod_cos_idx] = math.cos(phase)
    obs[policy.comfort_now_idx] = now
    obs[policy.comfort_soon_idx] = soon
    obs[policy.num_occ_idx] = occupants


class TestV13Physics(unittest.TestCase):
    def test_zero_flags_match_v11_actions(self):
        metadata, obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(2, 1))
        v11 = _load_policy(11).TransferPolicy(metadata, None)
        no_ablation = {
            "causal_internal_gains": 0,
            "symmetric_conduction_rls": 0,
            "storage_aware_gas": 0,
            "economic_off_rollout": 0,
        }
        v13 = _load_policy(13, no_ablation).TransferPolicy(metadata, None)
        schedule = (
            (5 + 50 / 60, False, True, 0),
            (5 + 55 / 60, False, True, 0),
            (6, True, True, 1),
            (6 + 5 / 60, True, True, 3),
            (6 + 10 / 60, True, True, 4),
        )
        for state in schedule:
            _set_observation(v11, obs, *state)
            a11 = v11.get_action(obs)
            a13 = v13.get_action(obs)
            for key in a11:
                np.testing.assert_array_equal(a13[key], a11[key])
        self.assertEqual(v11.step_count, len(schedule))
        self.assertEqual(v13.step_count, len(schedule))

    def test_occupant_gain_uses_public_scale_and_conserves_total_heat(self):
        metadata, obs = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        module = _load_policy(13, ACTIVE_FLAGS)
        for scale in (0.0, 125.0):
            with self.subTest(scale=scale):
                metadata["occupancy_normalization_constant"] = scale
                policy = module.TransferPolicy(metadata, None)
                obs[policy.num_occ_idx] = (7.0 - scale) / (scale + 1.0)
                self.assertEqual(policy._decode_observed_occupants(obs), 7)
                expected = policy.zone_area * 2.0 + 7.0 * 70.0 / 2.0
                np.testing.assert_allclose(policy._internal_gain(False, 7), expected)
                np.testing.assert_allclose(policy._internal_gain(True, 0), policy.zone_area * 10.0)
                obs[policy.num_occ_idx] = np.nan
                self.assertIsNone(policy._decode_observed_occupants(obs))

        del metadata["occupancy_normalization_constant"]
        policy = module.TransferPolicy(metadata, None)
        policy.zero_occ_ref = -125.0 / 126.0
        obs[policy.num_occ_idx] = (7.0 - 125.0) / 126.0
        self.assertEqual(policy._decode_observed_occupants(obs), 7)

    def test_prior_gain_is_revised_before_observer_using_prior_schedule(self):
        metadata, obs = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        policy = _load_policy(13, ACTIVE_FLAGS).TransferPolicy(metadata, None)
        _set_observation(policy, obs, 5 + 55 / 60, False, True, 0)
        policy.get_action(obs)
        np.testing.assert_allclose(policy.hist_km1["q_int"], policy.zone_area * 2.0)

        _set_observation(policy, obs, 6.0, True, True, 4)
        expected_prior_gain = policy.zone_area * 2.0 + 4.0 * 70.0 / 2.0
        original_observer = policy._observer_step

        def check_alignment(*args):
            np.testing.assert_allclose(policy.hist_km1["q_int"], expected_prior_gain)
            return original_observer(*args)

        with mock.patch.object(policy, "_observer_step", side_effect=check_alignment) as observer:
            policy.get_action(obs)
            observer.assert_called_once()
        self.assertEqual(policy.step_count, 2)
        np.testing.assert_allclose(policy.hist_km2["q_int"], expected_prior_gain)
        np.testing.assert_allclose(policy.hist_km1["q_int"], policy.zone_area * 10.0 + 140.0)

    def test_short_rollout_projects_gain_across_schedule_boundary(self):
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        policy = _load_policy(13, ACTIVE_FLAGS).TransferPolicy(metadata, None)
        np.testing.assert_allclose(
            policy._rollout_internal_gain(5 + 55 / 60, False, True, 0), policy.zone_area * 10.0,
        )
        np.testing.assert_allclose(
            policy._rollout_internal_gain(12.0, True, True, 5), policy.zone_area * 10.0 + 175.0,
        )
        np.testing.assert_allclose(
            policy._rollout_internal_gain(18 + 55 / 60, True, False, 5), policy.zone_area * 2.0,
        )

    def test_rls_wall_term_reconstructs_symmetric_model(self):
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        policy = _load_policy(13, ACTIVE_FLAGS).TransferPolicy(metadata, None)
        policy.adj_wall_area = np.array([[0.0, 12.0], [12.0, 0.0]])
        policy.u_int = np.array([0.3, 0.9])
        policy._refresh_adj_conductance()
        previous = np.array([292.0, 289.0])
        measured = np.array([294.0, 291.0])
        local, neighbor = policy._interzone_regression(measured, previous)
        expected = policy.adj_g_sum * measured - policy.adj_g @ previous
        np.testing.assert_allclose(local * policy.u_int + neighbor, expected)
        self.assertFalse(np.allclose(2.0 * local * policy.u_int, expected))

    def test_unknown_tuning_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown V13_TUNE keys"):
            _load_policy(13, {"causal_internal_gain": 1})

    def test_storage_credit_respects_setpoint_and_remaining_load(self):
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        module = _load_policy(13, {"storage_aware_gas": 1})
        policy = module.TransferPolicy(metadata, None)
        policy.last_water_sp_cmd = policy.water_min
        zone_indices = np.array([0, 1])
        tank_w_per_k = module.BOILER_TANK_CAP_J_PER_K / module.DT_SEC
        idle_loss = module.BOILER_TANK_UA_W_PER_K * (340.0 - 290.0)
        surplus = tank_w_per_k * (340.0 - policy.water_min) - idle_loss
        self.assertAlmostEqual(policy._boiler_storage_credit_w(zone_indices, 340.0, 290.0, 1), surplus)

        policy.reheat_avg_w = 40_000.0
        self.assertAlmostEqual(policy._boiler_storage_credit_w(zone_indices, 340.0, 290.0, 2), surplus - 20_000.0)
        self.assertEqual(policy._boiler_storage_credit_w(zone_indices, 340.0, 290.0, 50), 0.0)
        policy.last_water_sp_cmd = 340.0
        self.assertEqual(policy._boiler_storage_credit_w(zone_indices, 340.0, 290.0, 1), 0.0)

    def test_rollout_coasts_only_if_scored_band_is_safe(self):
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(1,))
        example = {
            "ta_start": np.array([[294.0], [292.0]]),
            "tm_start": np.array([[294.0], [292.0]]),
            "n_roll": 1,
            "oat_seq": np.array([294.0]),
            "we_seq": np.array([1e-5]),
            "wh_seq": np.array([1e-5]),
            "water_temp_now": 340.0,
            "t_ret_est": 294.0,
            "ca_dt": np.array([1000.0]),
            "cm_dt_z": np.array([1000.0]),
            "tm_ref_z": np.array([294.0]),
            "g_am_z": np.array([0.0]),
            "g_m_eff_z": np.array([0.0]),
            "gamma_m_z": np.array([0.0]),
            "k_base_z": np.array([1000.0]),
            "u_ext_z": np.array([0.0]),
            "adj_sub": np.zeros((1, 1)),
            "q_inter_ext_z": np.array([0.0]),
            "q_int_z": np.array([0.0]),
            "q_bias_z": np.array([0.0]),
            "lo": np.array([293.0]),
            "hi": np.array([298.0]),
            "t_lo": np.array([294.2]),
            "t_hi": np.array([297.8]),
            "ow": np.array([0.6]),
            "rem_occ_steps": 2,
            "is_comfort": True,
        }
        nominal = _load_policy(13, {"economic_off_rollout": 0}).TransferPolicy(metadata, None)
        modified = _load_policy(13, {"economic_off_rollout": 1}).TransferPolicy(metadata, None)
        nominal_cost, _ = nominal._rollout_future_closed_loop(**example)
        coast_cost, _ = modified._rollout_future_closed_loop(**example)
        self.assertGreater(nominal_cost[0], 0.0)
        self.assertEqual(coast_cost[0], 0.0)
        self.assertEqual(coast_cost[1], nominal_cost[1])

    def test_isolated_kaggle_entrypoint_with_submission_defaults(self):
        metadata, obs = _build_synthetic_building(num_ahus=1, zones_per_ahu=(2,))
        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = Path(temp_dir)
            server_package = data_root / "kaggle_evaluation"
            server_package.mkdir()
            with (data_root / "payload.pkl").open("wb") as stream:
                pickle.dump((metadata, obs), stream)
            (server_package / "smart_buildings_inference_server.py").write_text(
                """
from pathlib import Path
import pickle
import sys

import numpy as np

class Policy:
    def __init__(self, metadata, action_spec):
        pass

class SmartBuildingsInferenceServer:
    def __init__(self, policy_class):
        self.policy_class = policy_class

    def run(self, competition_data_folder):
        assert "ml_rl" not in sys.modules
        assert "torch" not in sys.modules
        with (Path(competition_data_folder) / "payload.pkl").open("rb") as stream:
            metadata, obs = pickle.load(stream)
        policy = self.policy_class(metadata, None)
        for _ in range(3):
            action = policy.get_action(obs)
            continuous = action["continuous_action"]
            discrete = action["discrete_action"]
            assert continuous.shape == (metadata["n_continuous_action"],)
            assert discrete.shape == (metadata["n_discrete_action"],)
            assert continuous.dtype == np.float32 and discrete.dtype == np.int32
            assert np.all(np.isfinite(continuous))
            assert np.all((continuous >= -1.0) & (continuous <= 1.0))
            assert np.all((discrete == 0) | (discrete == 1))
        assert policy.step_count == 3
        print("v_13 isolated inference passed")
""",
                encoding="utf-8",
            )
            source = (POLICY_DIR / "v_13_physics.py").read_text(encoding="utf-8")
            source = source.replace(
                'Path("/kaggle/input/competitions/neurips-2026-smart-buildings")',
                f"Path({str(data_root)!r})",
            )
            entrypoint = data_root / "v_13_physics.py"
            entrypoint.write_text(source, encoding="utf-8")
            process = subprocess.run(
                [sys.executable, "-I", str(entrypoint)],
                cwd=data_root,
                env={**os.environ, "V13_TUNE": ""},
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("v_13 isolated inference passed", process.stdout)
