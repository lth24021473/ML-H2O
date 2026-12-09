"""Check independent MPC candidate costs and useful outdoor-air free heating.

The V8 characterization test demonstrates the original batch-coupling defect.
The V9 tests are enabled once submissions/v_9.py exists, so the same fixture
checks the final submission without depending on experimental policy files.

Run from the repository root: python tools/test_v9_batch.py
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submissions.registry import load_policy_class

# Historical baseline for V9 batch-coupling & free-heating comparison is the
# archived physics V8-mixing controller (distinct from V8-ML).
V8 = load_policy_class("v_8_mixing")


def metadata() -> dict:
    return {
        "n_discrete_action": 2, "n_continuous_action": 9,
        "temp_indices": [0], "pressure_indices": [1, 4],
        "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6},
            "VAV_2": {"supply_air_damper_percentage_command": 7, "reheat_valve_percentage_command": 8},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "observation_field_names": ["VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor"],
        "comfort_temp_window": (293.0, 297.0), "eco_temp_window": (289.0, 301.0),
        "morning_start_hour": 6, "evening_start_hour": 19,
    }


def final_policy():
    return load_policy_class("v_9")


def terminal_bank_costs(policy_class, *, cold_all_day: bool = False) -> tuple[float, float]:
    """Cost of an unchanged candidate, alone and beside an unrelated hot state."""
    policy = policy_class(metadata(), None)
    # Interior rooms can warm under internal gains even with cold outside air.
    # Their retained cooling has a value that depends on whether free cooling
    # is available; unrelated candidate rows must not change that valuation.
    policy.u_ext[:] = 0.5
    g_m_eff, gamma_m, k_base = policy._implicit_coeffs()
    oat = 264.3
    we, wh = policy._energy_weights(12.0, True, oat)
    common = dict(
        n_roll=1,
        oat_seq=np.array([oat]), we_seq=np.array([we]), wh_seq=np.array([wh]),
        water_temp_now=340.0, t_ret_est=295.0,
        ca_dt=policy.c_air / 300.0, cm_dt_z=policy.c_mass / 300.0,
        tm_ref_z=np.full(2, 295.0), g_am_z=policy.g_am,
        g_m_eff_z=g_m_eff, gamma_m_z=gamma_m, k_base_z=k_base,
        u_ext_z=policy.u_ext, adj_sub=np.zeros((2, 2)),
        q_inter_ext_z=np.zeros(2), q_int_z=np.full(2, 750.0), q_bias_z=np.zeros(2),
        lo=np.full(2, 293.0), hi=np.full(2, 297.0),
        t_lo=np.full(2, 293.1), t_hi=np.full(2, 296.9), ow=np.full(2, 0.3),
        rem_occ_steps=100, is_comfort=True, is_cold_all_day=cold_all_day, oat_day_max=295.0,
    )
    single, _ = policy._rollout_future_closed_loop(
        ta_start=np.array([[295.0, 295.0]]),
        tm_start=np.array([[295.0, 295.0]]), **common,
    )
    batch, _ = policy._rollout_future_closed_loop(
        ta_start=np.array([[295.0, 295.0], [310.0, 310.0]]),
        tm_start=np.array([[295.0, 295.0], [310.0, 310.0]]), **common,
    )
    return float(single[0]), float(batch[0])


def free_heating_solution(policy_class) -> tuple[dict, float]:
    policy = policy_class(metadata(), None)
    policy.t_air_est = np.array([290.0, 291.0])
    policy.t_mass_est = policy.t_air_est.copy()
    policy.prev_zone_f_act = np.ones(2)
    oat = 300.0
    context = {
        "mode": "COMFORT", "ahu_modes": ["COMFORT"], "comfort_end": True,
        "band_lo": np.full(2, 293.0), "band_hi": np.full(2, 297.0),
        "target_lo": np.full(2, 293.1), "target_hi": np.full(2, 296.9),
        "occ_weight": np.full(2, 0.3), "horizon_steps": 1,
        "oat_k": oat, "hour_f": 12.0, "day_i": 0, "rem_occ_steps": 24,
    }
    we, wh = policy._energy_weights(12.0, True, oat)
    solution = policy._optimize_ahu(policy.ahu_controllers[0], oat, 340.0, context, we, wh)
    flow = float(solution["f_act"].sum())
    return_temperature = float(np.dot(solution["f_act"], policy.t_air_est) / flow)
    mix = solution["recirc"] * return_temperature + (1.0 - solution["recirc"]) * oat
    fan = flow * solution["p_static"] * (2.0 - solution["recirc"]) / 0.9
    chiller = flow * 1207.2 * max(0.0, mix - solution["t_sup_actual"]) / 3.5
    energy_cost = we * (fan + chiller) + wh * float(solution["reheat_w"].sum())
    return solution, energy_cost


class CandidateBatchTests(unittest.TestCase):
    def test_fixture_exposes_v8_terminal_bank_coupling(self):
        for cold_all_day in (False, True):
            with self.subTest(cold_all_day=cold_all_day):
                single, batch = terminal_bank_costs(V8, cold_all_day=cold_all_day)
                self.assertGreater(abs(single - batch), 1e-7)

    def test_v9_candidate_cost_is_independent_of_other_rows(self):
        policy_class = final_policy()
        if policy_class is None:
            self.skipTest("Final V9 policy has not been created")
        for cold_all_day in (False, True):
            with self.subTest(cold_all_day=cold_all_day):
                single, batch = terminal_bank_costs(policy_class, cold_all_day=cold_all_day)
                self.assertAlmostEqual(single, batch, places=12)

    def test_v9_can_use_warm_outdoor_air_for_free_heating(self):
        policy_class = final_policy()
        if policy_class is None:
            self.skipTest("Final V9 policy has not been created")
        baseline, baseline_cost = free_heating_solution(V8)
        candidate, candidate_cost = free_heating_solution(policy_class)
        self.assertEqual(baseline["run"], 1)
        self.assertEqual(candidate["run"], 1)
        self.assertLess(candidate["recirc"], 0.7)
        self.assertLess(candidate_cost, baseline_cost * 0.5)
        flow = candidate["f_act"]
        return_temperature = float(np.dot(flow, np.array([290.0, 291.0])) / flow.sum())
        mixed_temperature = candidate["recirc"] * return_temperature + (1.0 - candidate["recirc"]) * 300.0
        expected_supply = min(candidate["t_sup_cmd"], mixed_temperature)
        self.assertAlmostEqual(candidate["t_sup_actual"], expected_supply, places=9)


if __name__ == "__main__":
    unittest.main()
