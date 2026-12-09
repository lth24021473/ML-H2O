"""Synthetic V9 action-contract and actuator-physics regression checks.

The default target is the registered ``v_9`` policy. Before assembling the
final policy, a prototype can be checked with ``V9_TEST_MODULE=v_9_pulse`` or a
full module path such as ``V9_TEST_MODULE=submissions.experiments.v9_thermal_storage.v_9_pulse``.
Fixtures model only public policy metadata and observations; no simulator or
scenario loader is imported.
"""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submissions.registry import load_policy_class

POLICY_MODULE = os.environ.get("V9_TEST_MODULE", "v_9")
if "." in POLICY_MODULE:
    TransferPolicy = importlib.import_module(POLICY_MODULE).TransferPolicy
else:
    TransferPolicy = load_policy_class(POLICY_MODULE)


def make_fixture(num_ahus: int, num_zones: int):
    """Build the interleaved action layout for arbitrary HVAC dimensions."""
    if num_zones and not num_ahus:
        raise ValueError("A zone fixture needs at least one AHU")
    water_temperature_index = 3 * num_ahus
    water_pressure_index = water_temperature_index + 1
    assignments = {f"ahu_{a + 1}": [] for a in range(num_ahus)}
    zone_actions = {}
    fields = ["hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
              "comfort_mode_now", "comfort_mode_soon", "num_occupants",
              "hws_supply_water_temperature_sensor"]
    for a in range(num_ahus):
        fields.append(f"ahs_ahu_{a + 1}_outside_air_temperature_sensor")
    for zone in range(num_zones):
        number = zone + 1
        assignments[f"ahu_{zone % num_ahus + 1}"].append(f"room_{number}")
        start = water_pressure_index + 1 + 2 * zone
        zone_actions[f"VAV_{number}"] = {
            "supply_air_damper_percentage_command": start,
            "reheat_valve_percentage_command": start + 1,
        }
        fields.extend([f"VAV_{number}_zone_air_temperature_sensor",
                       f"VAV_{number}_zone_air_heating_temperature_setpoint_sensor",
                       f"VAV_{number}_zone_air_cooling_temperature_setpoint_sensor"])
    n_continuous = 3 * num_ahus + 2 + 2 * num_zones
    metadata = {
        "n_discrete_action": num_ahus + 1,
        "n_continuous_action": n_continuous,
        "temp_indices": [3 * a for a in range(num_ahus)],
        "pressure_indices": [3 * a + 1 for a in range(num_ahus)] + [water_pressure_index],
        "recirculation_indices": [3 * a + 2 for a in range(num_ahus)],
        "water_indices": [water_temperature_index],
        "zone_action_indices": zone_actions,
        "ahu_zone_assignments": assignments,
        "observation_field_names": fields,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 301.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 10.0},
        },
    }
    spec = {
        "continuous_action": SimpleNamespace(shape=(n_continuous,), dtype=np.float32,
                                             minimum=-1.0, maximum=1.0),
        "discrete_action": SimpleNamespace(shape=(num_ahus + 1,), dtype=np.int32,
                                           minimum=0, maximum=1),
    }
    return metadata, spec


def make_observation(metadata, *, zone_temperature=295.0, outside_temperature=293.0,
                     hour=12.0, occupied=True):
    """Create a complete observation using the fixture's normalization."""
    obs = np.zeros(len(metadata["observation_field_names"]), dtype=np.float32)
    values = {
        "hod_sin_000": math.sin(2 * math.pi * hour / 24),
        "hod_cos_000": math.cos(2 * math.pi * hour / 24),
        "dow_sin_000": 0.0,
        "dow_cos_000": 1.0,
        "comfort_mode_now": float(occupied),
        "comfort_mode_soon": float(occupied),
        "num_occupants": float(2 * len(metadata["zone_action_indices"])) if occupied else 0.0,
        "hws_supply_water_temperature_sensor": 340.0,
    }
    for index, name in enumerate(metadata["observation_field_names"]):
        if name.endswith("_zone_air_temperature_sensor"):
            obs[index] = (zone_temperature - 295.0) / 5.0
        elif name.endswith("_outside_air_temperature_sensor"):
            obs[index] = (outside_temperature - 295.0) / 10.0
        elif name.endswith("_zone_air_heating_temperature_setpoint_sensor"):
            obs[index] = 294.0
        elif name.endswith("_zone_air_cooling_temperature_setpoint_sensor"):
            obs[index] = 297.0
        else:
            obs[index] = values.get(name, 0.0)
    return obs


class V9ActionTests(unittest.TestCase):
    def assert_action_contract(self, action, metadata):
        self.assertEqual(set(action), {"continuous_action", "discrete_action"})
        continuous = action["continuous_action"]
        discrete = action["discrete_action"]
        self.assertEqual(continuous.shape, (metadata["n_continuous_action"],))
        self.assertEqual(discrete.shape, (metadata["n_discrete_action"],))
        self.assertEqual(continuous.dtype, np.dtype(np.float32))
        self.assertEqual(discrete.dtype, np.dtype(np.int32))
        self.assertTrue(np.all(np.isfinite(continuous)))
        self.assertTrue(np.all(continuous >= -1.0))
        self.assertTrue(np.all(continuous <= 1.0))
        self.assertTrue(np.all((discrete == 0) | (discrete == 1)))

    def test_action_contract_across_building_sizes_and_thermal_loads(self):
        for num_ahus, num_zones in ((1, 1), (1, 3), (2, 5), (3, 8)):
            for temperature, ambient in ((289.0, 270.0), (302.0, 307.0)):
                with self.subTest(ahus=num_ahus, zones=num_zones, temperature=temperature):
                    metadata, spec = make_fixture(num_ahus, num_zones)
                    policy = TransferPolicy(metadata, spec)
                    # Exercise startup and the later observer/history branches.
                    for step in range(3):
                        obs = make_observation(metadata, zone_temperature=temperature + 0.02 * step,
                                               outside_temperature=ambient, hour=12 + step / 12)
                        action = policy.get_action(obs)
                        self.assert_action_contract(action, metadata)

    def test_empty_zone_layout_returns_valid_shape(self):
        metadata, spec = make_fixture(1, 0)
        action = TransferPolicy(metadata, spec).get_action(make_observation(metadata))
        self.assert_action_contract(action, metadata)
        self.assertTrue(np.all(action["discrete_action"] == 0))

    def test_supply_temperature_matches_current_selected_airflow(self):
        metadata, spec = make_fixture(1, 2)
        policy = TransferPolicy(metadata, spec)
        policy.t_air_est = np.array([288.0, 292.0])
        policy.t_mass_est = policy.t_air_est.copy()
        policy.prev_zone_f_act = np.array([0.1, 1.0])
        context = {
            "mode": "COMFORT", "ahu_modes": ["COMFORT"], "comfort_end": True,
            "band_lo": np.full(2, 294.0), "band_hi": np.full(2, 297.0),
            "target_lo": np.full(2, 294.1), "target_hi": np.full(2, 296.9),
            "occ_weight": np.full(2, 0.3), "horizon_steps": 3,
            "oat_k": 270.0, "hour_f": 12.0, "day_i": 0, "rem_occ_steps": 24,
        }
        we, wh = policy._energy_weights(12.0, True, 270.0)
        solution = policy._optimize_ahu(policy.ahu_controllers[0], 270.0, 340.0, context, we, wh)
        self.assertEqual(solution["run"], 1, "Fixture needs active airflow to test mixing")
        self.assertGreater(float(np.sum(solution["f_act"])), 0)
        return_temperature = float(np.dot(solution["f_act"], policy.t_air_est) / np.sum(solution["f_act"]))
        previous_return = float(np.dot(policy.prev_zone_f_act, policy.t_air_est) / policy.prev_zone_f_act.sum())
        self.assertGreater(abs(return_temperature - previous_return), 0.01,
                           "Fixture must distinguish old and selected airflow weights")
        expected_supply = min(solution["t_sup_cmd"],
                              solution["recirc"] * return_temperature + (1 - solution["recirc"]) * 270.0)
        self.assertAlmostEqual(solution["t_sup_actual"], expected_supply, places=9)

    def test_zero_heat_request_never_opens_reheat_or_runs_pump(self):
        for mode in ("IDLE", "COMFORT"):
            with self.subTest(mode=mode):
                metadata, spec = make_fixture(2, 5)
                policy = TransferPolicy(metadata, spec)
                policy.reheat_avg_w = 5000.0
                we, wh = policy._energy_weights(12.0, True, 280.0)
                context = {
                    "mode": mode, "oat_k": 280.0, "w_elec": we, "w_heat": wh,
                    "rem_day_heat_steps": 24, "rem_occ_steps": 24,
                    "need_boiler_prewarm": False, "prewarm_water_sp": 330.0,
                    "is_cold_all_day": True, "oat_day_max": 285.0,
                }
                run, water_sp, pressure, valves, reheat = policy._solve_hot_water_system(
                    np.zeros(5), np.full(5, 290.0), 340.0, 330.0, context)
                self.assertEqual(run, 0)
                self.assertEqual(pressure, 0.0)
                np.testing.assert_array_equal(valves, np.zeros(5))
                np.testing.assert_array_equal(reheat, np.zeros(5))
                self.assertTrue(math.isfinite(water_sp))

    def test_future_cost_is_independent_of_unrelated_candidate_rows(self):
        metadata, spec = make_fixture(1, 2)
        policy = TransferPolicy(metadata, spec)
        ca_dt = policy.c_air / 300.0
        cm_dt = policy.c_mass / 300.0
        g_m, gamma, k_base = policy._implicit_coeffs()
        # Rows straddle the economizer-value boundary. Their results must be
        # identical whether evaluated together or in separate batches.
        air = np.array([[284.8, 284.8], [297.0, 297.0]])
        mass = np.array([[285.5, 285.5], [298.0, 298.0]])
        we, wh = policy._energy_weights(12.0, True, 275.0)
        args = (
            1, np.array([275.0]), np.array([we]), np.array([wh]), 340.0, 294.0,
            ca_dt, cm_dt, np.full(2, 295.0), policy.g_am, g_m, gamma, k_base,
            policy.u_ext, np.zeros((2, 2)), np.zeros(2), np.full(2, 130.0),
            np.zeros(2), np.full(2, 285.0), np.full(2, 300.0),
            np.full(2, 285.05), np.full(2, 299.95), np.full(2, 0.3), 60, True,
        )
        batch_cost, batch_water = policy._rollout_future_closed_loop(
            air, mass, *args, is_cold_all_day=False, oat_day_max=300.0)
        for row in range(2):
            separate_cost, separate_water = policy._rollout_future_closed_loop(
                air[row:row + 1], mass[row:row + 1], *args,
                is_cold_all_day=False, oat_day_max=300.0)
            self.assertAlmostEqual(float(batch_cost[row]), float(separate_cost[0]), places=10)
            self.assertAlmostEqual(float(batch_water[row]), float(separate_water[0]), places=10)

    def test_unoccupied_idle_actions_have_no_reheat(self):
        metadata, spec = make_fixture(2, 5)
        policy = TransferPolicy(metadata, spec)
        action = policy.get_action(make_observation(metadata, hour=22.0, occupied=False))
        self.assert_action_contract(action, metadata)
        for zone in metadata["zone_action_indices"].values():
            self.assertEqual(action["continuous_action"][zone["reheat_valve_percentage_command"]], -1.0)
        self.assertTrue(np.all(action["discrete_action"] == 0))


if __name__ == "__main__":
    unittest.main()
