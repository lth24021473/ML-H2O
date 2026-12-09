"""Synthetic physical/economic checks for the V9 overnight planner.

These tests exercise the real policy without importing or running the simulator.
"""

from collections import deque
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submissions.registry import load_policy_module

v9 = load_policy_module("v_9")


def make_policy(future_oat=310.0):
    metadata = {
        "n_discrete_action": 2, "n_continuous_action": 9,
        "temp_indices": [0], "pressure_indices": [1, 4],
        "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6},
            "VAV_2": {"supply_air_damper_percentage_command": 7, "reheat_valve_percentage_command": 8},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "observation_field_names": ["VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor"],
        "comfort_temp_window": (294.0, 297.0), "eco_temp_window": (289.0, 301.0),
        "morning_start_hour": 6, "evening_start_hour": 19,
    }
    policy = v9.TransferPolicy(metadata, None)
    policy.t_air_est = np.array([296.8, 296.8])
    policy.t_mass_est = np.array([300.0, 300.0])
    policy.oat_hist_24h = deque([290.0] * 288, maxlen=288)
    policy._night_comfort_soon = True
    policy._forecast_oat_seq = lambda oat, n, max_delta=4.0: np.full(n, future_oat)
    we, wh = policy._energy_weights(5.0, True, 290.0)
    context = {
        "mode": "IDLE", "ahu_modes": ["IDLE"],
        "hour_f": 5.0, "day_i": 0, "oat_k": 290.0,
        "oat_day_max": 312.0, "w_elec": we, "w_heat": wh,
        "target_lo": np.full(2, 289.0), "target_hi": np.full(2, 301.0),
    }
    return policy, context


def flush_count(context):
    return context["ahu_modes"].count("NIGHT_FLUSH")


class OvernightPlannerTests(unittest.TestCase):
    def setUp(self):
        # Test the published defaults even if the shell used for a benchmark
        # carries an unrelated V9_TUNE experiment.
        self.tuning = patch.dict(v9._TUNE, v9._TUNE_DEFAULTS, clear=True)
        self.tuning.start()
        self.addCleanup(self.tuning.stop)

    def test_no_flush_without_a_complete_weather_cycle(self):
        policy, context = make_policy()
        policy.oat_hist_24h = deque([290.0] * 287, maxlen=288)
        self.assertEqual(flush_count(policy._plan_overnight_flush(context)), 0)

    def test_no_flush_on_weekend(self):
        policy, context = make_policy()
        context["day_i"] = 5
        self.assertEqual(flush_count(policy._plan_overnight_flush(context)), 0)

    def test_no_flush_when_outdoor_air_cannot_supply_meaningful_cooling(self):
        policy, context = make_policy()
        context["oat_k"] = 297.0
        self.assertEqual(flush_count(policy._plan_overnight_flush(context)), 0)

    def test_cheap_future_cooling_does_not_justify_more_present_flushing(self):
        hot, hot_context = make_policy(future_oat=310.0)
        cheap, cheap_context = make_policy(future_oat=285.0)
        hot_count = flush_count(hot._plan_overnight_flush(hot_context))
        cheap_count = flush_count(cheap._plan_overnight_flush(cheap_context))
        self.assertEqual(hot_count, 1, "Warm slab before a hot day must exercise the positive economic branch")
        self.assertEqual(cheap_count, 0, "A colder day with cheap outside-air cooling should remove the incentive to bank now")

    def test_emitted_flush_preserves_current_lower_comfort_safety_bound(self):
        policy, context = make_policy(future_oat=310.0)
        planned = policy._plan_overnight_flush(context)
        self.assertEqual(flush_count(planned), 1)
        # Use the emitted actuator decision in the policy's coupled thermal
        # model, rather than duplicating the planner's eligibility formula.
        solution = policy._optimize_ahu(
            policy.ahu_controllers[0], context["oat_k"], 340.0, planned,
            context["w_elec"], context["w_heat"],
        )
        next_air, _ = policy._step_2state_implicit(
            policy.t_air_est, policy.t_mass_est, context["oat_k"],
            policy.zone_area * 2.0, solution["g_air"],
            np.full(policy.num_zones, solution["t_sup_actual"]),
            solution["reheat_w"],
        )
        self.assertTrue(np.all(next_air >= policy.comfort_window[0] + 0.35 - 1e-10))


if __name__ == "__main__":
    unittest.main()
