"""Verify the candidate return-air temperature against the simulator's rule.

Targets the archived physics V8-mixing baseline (``v_8_mixing``) compared
against ``v_7``. This is distinct from ``v_8`` (V8-ML, Hybrid Offline ML +
Physics EMPC), which was branched from V7 without the return-air mixing fix.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submissions.registry import load_policy_class

V7 = load_policy_class("v_7")
V8 = load_policy_class("v_8_mixing")


def solve(policy_class):
    metadata = {
        "n_discrete_action": 2, "n_continuous_action": 9,
        "temp_indices": [0], "pressure_indices": [1, 4],
        "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6},
            "VAV_2": {"supply_air_damper_percentage_command": 7, "reheat_valve_percentage_command": 8}},
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "observation_field_names": ["VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor"],
        "comfort_temp_window": (293.0, 297.0), "eco_temp_window": (289.0, 301.0),
        "morning_start_hour": 6, "evening_start_hour": 19,
    }
    policy = policy_class(metadata, None)
    policy.t_air_est = np.array([288.0, 292.0])
    policy.t_mass_est = policy.t_air_est.copy()
    policy.prev_zone_f_act = np.array([0.1, 1.0])
    context = {
        "mode": "COMFORT", "ahu_modes": ["COMFORT"], "comfort_end": True,
        "band_lo": np.full(2, 293.0), "band_hi": np.full(2, 297.0),
        "target_lo": np.full(2, 293.1), "target_hi": np.full(2, 296.9),
        "occ_weight": np.full(2, 0.3), "horizon_steps": 1,
        "oat_k": 270.0, "hour_f": 12.0, "day_i": 0, "rem_occ_steps": 24,
    }
    we, wh = policy._energy_weights(12.0, True, 270.0)
    result = policy._optimize_ahu(policy.ahu_controllers[0], 270.0, 340.0, context, we, wh)
    assert result["run"] == 1, "Fixture must activate the fan to exercise mixing"
    return_temperature = float(np.dot(result["f_act"], policy.t_air_est) / result["f_act"].sum())
    simulator_supply = min(result["t_sup_cmd"],
                           result["recirc"] * return_temperature + (1 - result["recirc"]) * 270.0)
    return abs(result["t_sup_actual"] - simulator_supply)


class ReturnAirTests(unittest.TestCase):
    def test_v8_uses_new_candidate_airflow(self):
        self.assertLess(solve(V8), 1e-10)

    def test_fixture_exposes_previous_version_mismatch(self):
        self.assertGreater(solve(V7), 0.01)


if __name__ == "__main__":
    unittest.main()
