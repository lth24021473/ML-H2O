"""Synthetic properties for proactive occupied-hour free-cooling storage."""

from collections import deque
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submissions.registry import load_policy_module

bank = load_policy_module("v_9_bank")
from test_v9_night import make_policy


def bank_fixture(future_oat=310.0, hour=8.0):
    original, _ = make_policy()
    policy = bank.TransferPolicy(original.metadata, None)
    policy.t_air_est[:] = 296.0
    policy.t_mass_est[:] = 296.4
    policy.oat_hist_24h = deque([290.0] * 288, maxlen=288)
    policy._forecast_oat_seq = lambda oat, n, max_delta=20.0: np.full(n, future_oat)
    we, wh = policy._energy_weights(hour, True, 290.0)
    context = {
        "mode": "COMFORT", "ahu_modes": ["COMFORT"], "comfort_end": True,
        "hour_f": hour, "day_i": 0, "oat_k": 290.0, "oat_day_max": 312.0,
        "w_elec": we, "w_heat": wh,
        "band_lo": np.full(2, 294.0), "band_hi": np.full(2, 297.0),
        "target_lo": np.full(2, 294.1), "target_hi": np.full(2, 296.9),
        "occ_weight": np.full(2, 0.3), "horizon_steps": 5,
        "rem_occ_steps": 132, "is_cold_all_day": False,
    }
    return policy, context


class OccupiedBankTests(unittest.TestCase):
    def setUp(self):
        tuning = patch.dict(bank._TUNE, bank._TUNE_DEFAULTS, clear=True)
        tuning.start()
        self.addCleanup(tuning.stop)

    def test_offers_storage_action_that_reactive_comfort_control_would_skip(self):
        policy, context = bank_fixture()
        ctrl = policy.ahu_controllers[0]
        reactive = policy._optimize_ahu(ctrl, 290.0, 340.0, context, context["w_elec"], context["w_heat"])
        self.assertEqual(reactive["run"], 0)
        planned = policy._plan_occupied_bank(context)
        self.assertEqual(planned["mode"], "COMFORT")
        self.assertEqual(planned["ahu_modes"], ["NIGHT_FLUSH"])
        storage = policy._optimize_ahu(ctrl, 290.0, 340.0, planned, context["w_elec"], context["w_heat"])
        self.assertEqual(storage["run"], 1)
        next_air, _ = policy._step_2state_implicit(
            policy.t_air_est, policy.t_mass_est, 290.0,
            policy.zone_area * 10.0 + 100.0, storage["g_air"],
            np.full(policy.num_zones, storage["t_sup_actual"]), storage["reheat_w"],
        )
        self.assertTrue(np.all(next_air >= policy.comfort_window[0] + 0.35))

    def test_cheap_future_economizer_cooling_removes_present_storage_incentive(self):
        policy, context = bank_fixture(future_oat=285.0)
        planned = policy._plan_occupied_bank(context)
        self.assertEqual(planned["ahu_modes"], ["COMFORT"])
        self.assertTrue(policy._occupied_bank_last["eligible"][1])
        self.assertGreater(policy._occupied_bank_last["baseline_cooling"], 0.0)

    def test_urgent_comfort_demand_is_left_to_normal_controller(self):
        policy, context = bank_fixture()
        policy.t_air_est[0] = 297.1
        self.assertEqual(policy._plan_occupied_bank(context)["ahu_modes"], ["COMFORT"])

    def test_history_and_late_day_guards(self):
        policy, context = bank_fixture()
        policy.oat_hist_24h = deque([290.0] * 287, maxlen=288)
        self.assertEqual(policy._plan_occupied_bank(context)["ahu_modes"], ["COMFORT"])
        policy, context = bank_fixture(hour=17.0)
        self.assertEqual(policy._plan_occupied_bank(context)["ahu_modes"], ["COMFORT"])

    def test_warm_outdoor_air_is_not_used_as_free_cooling(self):
        policy, context = bank_fixture()
        context["oat_k"] = 297.0
        self.assertEqual(policy._plan_occupied_bank(context)["ahu_modes"], ["COMFORT"])

    def test_safe_ahu_banks_without_mutating_context_or_urgent_ahu(self):
        original, _ = bank_fixture()
        metadata = {
            **original.metadata,
            "n_discrete_action": 3, "n_continuous_action": 16,
            "temp_indices": [0, 3], "pressure_indices": [1, 4, 7],
            "recirculation_indices": [2, 5], "water_indices": [6],
            "zone_action_indices": {
                f"VAV_{i + 1}": {"supply_air_damper_percentage_command": 8 + 2 * i,
                                  "reheat_valve_percentage_command": 9 + 2 * i}
                for i in range(4)
            },
            "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"],
                                     "ahu_2": ["room_3", "room_4"]},
            "observation_field_names": [f"VAV_{i + 1}_zone_air_temperature_sensor" for i in range(4)],
        }
        policy = bank.TransferPolicy(metadata, None)
        policy.t_air_est = np.array([296.0, 296.0, 297.1, 297.2])
        policy.t_mass_est = np.array([296.4, 296.4, 297.4, 297.4])
        policy.oat_hist_24h = deque([290.0] * 288, maxlen=288)
        policy._forecast_oat_seq = lambda oat, n, max_delta=20.0: np.full(n, 310.0)
        we, wh = policy._energy_weights(8.0, True, 290.0)
        context = {
            "mode": "COMFORT", "ahu_modes": ["COMFORT", "COMFORT"], "comfort_end": True,
            "hour_f": 8.0, "day_i": 0, "oat_k": 290.0, "oat_day_max": 312.0,
            "w_elec": we, "w_heat": wh,
            "band_lo": np.full(4, 294.0), "band_hi": np.full(4, 297.0),
            "target_lo": np.full(4, 294.1), "target_hi": np.full(4, 296.9),
            "occ_weight": np.full(4, 0.15),
        }
        before = {key: value.copy() if isinstance(value, (np.ndarray, list)) else value
                  for key, value in context.items()}
        planned = policy._plan_occupied_bank(context)
        self.assertIsNot(planned, context)
        self.assertEqual(planned["mode"], "COMFORT")
        self.assertEqual(planned["ahu_modes"], ["NIGHT_FLUSH", "COMFORT"])
        np.testing.assert_array_equal(planned["target_lo"][2:], before["target_lo"][2:])
        np.testing.assert_array_equal(planned["target_hi"][2:], before["target_hi"][2:])
        self.assertFalse(np.shares_memory(planned["target_lo"], context["target_lo"]))
        for key, value in before.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(context[key], value, err_msg=key)
            else:
                self.assertEqual(context[key], value, key)


if __name__ == "__main__":
    unittest.main()
