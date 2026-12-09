"""Synthetic checks for finite-capacity causal night-start scheduling."""

from collections import deque
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submissions.registry import load_policy_module

schedule = load_policy_module("v_9_schedule")
from test_v9_night import make_policy


def scheduled_fixture():
    original, context = make_policy()
    policy = schedule.TransferPolicy(original.metadata, None)
    policy.t_air_est = original.t_air_est.copy()
    policy.t_mass_est = np.full(policy.num_zones, 296.8)
    policy.oat_hist_24h = deque(original.oat_hist_24h, maxlen=288)
    policy._night_comfort_soon = True
    context["hour_f"] = 2.0
    context["oat_k"] = 295.5
    context["w_elec"], context["w_heat"] = policy._energy_weights(2.0, True, 295.5)

    def forecast(oat, count, max_delta=20.0):
        steps = np.arange(1, count + 1)
        # Warm now; a cold front reaches the building in one hour, followed
        # by a hot occupied day. No actual future weather is accessed.
        return np.where(steps < 12, 295.5, np.where(steps < 48, 285.0, 310.0))

    policy._forecast_oat_seq = forecast
    return policy, context


class NightScheduleTests(unittest.TestCase):
    def setUp(self):
        tuning = patch.dict(schedule._TUNE, schedule._TUNE_DEFAULTS, clear=True)
        tuning.start()
        self.addCleanup(tuning.stop)

    def test_waits_for_cheaper_cooling_but_does_not_postpone_past_charging_window(self):
        policy, context = scheduled_fixture()
        planned = policy._plan_overnight_flush(context)
        trace = policy._night_schedule_last
        self.assertEqual(trace["best_delay_steps"], [12])
        self.assertNotIn("NIGHT_FLUSH", planned["ahu_modes"])
        by_delay = {delay: trace["objectives"][row]
                    for row, (_, delay) in enumerate(trace["plans"], 1)}
        self.assertLess(by_delay[12], by_delay[0])
        self.assertLess(by_delay[12], by_delay[36])
        self.assertEqual(trace["night_fan_cost"][0], 0.0)
        self.assertTrue(np.all(np.isfinite(trace["objectives"])))
        self.assertTrue(np.all(trace["night_fan_cost"] >= 0))

    def test_waiting_clears_only_optional_flush_context(self):
        policy, context = scheduled_fixture()
        context["mode"] = "NIGHT_FLUSH"
        context["ahu_modes"] = ["NIGHT_FLUSH"]
        planned = policy._plan_overnight_flush(context)
        self.assertNotIn("NIGHT_FLUSH", planned["ahu_modes"])
        np.testing.assert_array_equal(context["target_hi"], planned["target_hi"])

    def test_mandatory_boiler_prewarm_bypasses_optional_scheduler(self):
        policy, _ = scheduled_fixture()
        policy.t_air_est[:] = 280.0
        policy.t_mass_est[:] = 280.0
        with patch.object(policy, "_plan_overnight_flush", side_effect=AssertionError("Mandatory heating must not be overridden")):
            context = policy._compute_step_context(
                obs=np.zeros(2), oat_k=270.0, water_temp_now=310.0,
                hour_f=5.5, day_i=0, comfort_now=False,
                comfort_soon=True, has_people=False,
                w_elec=1e-7, w_heat=1e-7,
            )
        self.assertTrue(context["need_boiler_prewarm"])


if __name__ == "__main__":
    unittest.main()
