"""Synthetic physics and economics checks for occupied tempered cooling banks.

No simulator is loaded. The mixed fixture has a comfortable cold-edge room
and a warm room under one AHU; a second AHU has ordinary heating demand.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.test_v9_actions import make_fixture
from submissions.experiments.v9_thermal_storage.v_9_temper import (
    AIR_RHO_CP,
    HYDRAULIC_CAP_COEFF,
    VAV_MAX_DISCHARGE_K,
    VAV_REHEAT_KV,
    WATER_RHO_CP,
    TransferPolicy,
)


def mixed_fixture():
    metadata, spec = make_fixture(2, 4)
    policy = TransferPolicy(metadata, spec)
    # Policy order groups rooms by AHU: first two entries belong to AHU 1.
    policy.t_air_est = np.array([294.11, 296.4, 289.0, 289.0])
    policy.t_mass_est = np.array([293.5, 295.6, 289.0, 289.0])
    policy.oat_hist_24h.extend([290.0] * 288)
    policy._bank_water_temp_now = 340.0
    policy.hist_km1 = {
        "q_rh": np.array([0.0, 0.0, 10000.0, 12000.0]),
        "t_sup": np.array([290.0, 290.0, 280.0, 280.0]),
    }
    # A deterministic causal forecast stub makes future cooling valuable,
    # allowing this fixture to exercise the economic acceptance branch.
    policy._forecast_oat_seq = lambda oat, n_steps, max_delta=20.0: np.full(n_steps, 308.0)
    we, wh = policy._energy_weights(9.0, True, 290.0)
    context = {
        "mode": "COMFORT", "comfort_end": True, "hour_f": 9.0, "day_i": 0,
        "oat_k": 290.0, "band_lo": np.full(4, 294.0), "band_hi": np.full(4, 297.0),
        "target_lo": np.full(4, 294.085), "target_hi": np.full(4, 296.9),
        "occ_weight": np.full(4, 0.15), "ahu_modes": ["COMFORT", "COMFORT"],
        "w_elec": we, "w_heat": wh, "horizon_steps": 5,
        "rem_occ_steps": 120, "rem_day_heat_steps": 120,
        "need_boiler_prewarm": False, "prewarm_water_sp": 310.0,
        "is_cold_all_day": False, "oat_day_max": 308.0,
    }
    return policy, context


class TemperedBankTests(unittest.TestCase):
    def setUp(self):
        self.policy, self.context = mixed_fixture()

    def planned_solution(self):
        planned = self.policy._plan_occupied_bank(self.context)
        self.assertEqual(planned["ahu_modes"], ["ECON_BANK", "COMFORT"])
        solution = self.policy._optimize_ahu(
            self.policy.ahu_controllers[0], 290.0, 340.0, planned,
            self.context["w_elec"], self.context["w_heat"],
        )
        self.assertEqual(solution["run"], 1)
        return planned, solution

    def test_mixed_cold_edge_room_uses_safe_limited_reheat(self):
        planned, solution = self.planned_solution()
        self.assertEqual(planned["mode"], "COMFORT")
        self.assertGreater(planned["bank_reheat_w"][0], 0.0)
        self.assertEqual(planned["bank_reheat_w"][1], 0.0)
        np.testing.assert_allclose(solution["reheat_w"], planned["bank_reheat_w"][:2])
        g_m, _, k_base = self.policy._implicit_coeffs()
        numer = (
            self.policy.c_air / 300.0 * self.policy.t_air_est
            + g_m * self.policy.t_mass_est + self.policy.u_ext * 290.0
            + self.policy.adj_g @ self.policy.t_air_est
            + self.policy.zone_area * 10.0 + 100.0 + self.policy.q_bias
        )
        after = (numer[:2] + solution["g_air"] * solution["t_sup_actual"]
                 + solution["reheat_w"]) / (k_base[:2] + solution["g_air"])
        safe_lower = np.maximum(self.context["band_lo"][:2] + 0.05,
                                self.context["target_lo"][:2])
        self.assertTrue(np.all(after >= safe_lower - 1e-9))
        self.assertTrue(np.all(after <= self.context["band_hi"][:2] - 0.10 + 1e-9))
        self.assertAlmostEqual(after[0], 294.15, places=8)

    def test_present_expensive_reheat_rejects_bank(self):
        expensive = copy.deepcopy(self.context)
        # A present-interval heat-price spike; future prices remain ordinary.
        expensive["w_heat"] *= 1000.0
        self.assertIs(self.policy._plan_occupied_bank(expensive), expensive)

    def test_insufficient_water_heat_capacity_preserves_normal_control(self):
        self.policy.water_min = 290.0
        self.policy.water_max = 290.1
        self.policy._bank_water_temp_now = 290.05
        self.assertIs(self.policy._plan_occupied_bank(self.context), self.context)

    def test_existing_uncertainty_margin_cannot_be_bypassed(self):
        urgent = copy.deepcopy(self.context)
        urgent["target_lo"][0] = 294.20
        self.assertIs(self.policy._plan_occupied_bank(urgent), urgent)

    def test_actuator_enforces_exact_caps_and_current_airflow_mixing(self):
        planned, solution = self.planned_solution()
        current_return = float(np.dot(solution["f_act"], self.policy.t_air_est[:2])
                               / solution["f_act"].sum())
        self.assertAlmostEqual(solution["t_ret"], current_return, places=10)
        expected_supply = min(solution["t_sup_cmd"],
                              solution["recirc"] * current_return + (1 - solution["recirc"]) * 290.0)
        self.assertAlmostEqual(solution["t_sup_actual"], expected_supply, places=10)
        np.testing.assert_allclose(solution["g_air"], AIR_RHO_CP * solution["f_act"])
        # Even a malformed or stale overlarge plan must be clipped by physical
        # discharge and hydraulic limits before reaching the global HWS solver.
        oversized = copy.deepcopy(planned)
        oversized["bank_reheat_w"][:2] = 1e9
        capped = self.policy._optimize_ahu(
            self.policy.ahu_controllers[0], 290.0, 340.0, oversized,
            self.context["w_elec"], self.context["w_heat"],
        )
        exact_cap = np.minimum(
            capped["g_air"] * max(0.0, VAV_MAX_DISCHARGE_K - capped["t_sup_actual"]),
            HYDRAULIC_CAP_COEFF * max(0.0, 340.0 - capped["t_sup_actual"]),
        )
        np.testing.assert_allclose(capped["reheat_w"], exact_cap)

    def test_global_hws_allocates_bank_and_other_ahu_requests_together(self):
        planned, solution = self.planned_solution()
        requests = self.policy.hist_km1["q_rh"].copy()
        requests[:2] = solution["reheat_w"]
        supply = self.policy.hist_km1["t_sup"].copy()
        supply[:2] = solution["t_sup_actual"]
        run, water_sp, pressure, valves, delivered = self.policy._solve_hot_water_system(
            requests, supply, 340.0, 310.0, planned,
        )
        self.assertEqual(run, 1)
        self.assertGreater(valves[0], 0.0)
        self.assertTrue(np.all((valves >= 0.0) & (valves <= 1.0)))
        np.testing.assert_allclose(delivered, requests, atol=1e-8)
        water_flow = requests / (WATER_RHO_CP * np.maximum(2.0, 340.0 - supply))
        expected_pressure = np.clip(
            (water_flow.max() * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2,
            max(0.005, self.policy.dp_min), self.policy.dp_max,
        )
        self.assertAlmostEqual(pressure, expected_pressure, places=10)
        self.assertTrue(self.policy.water_min <= water_sp <= self.policy.water_max)

    def test_context_and_other_ahu_are_isolated(self):
        original = copy.deepcopy(self.context)
        planned = self.policy._plan_occupied_bank(self.context)
        for key, value in original.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(self.context[key], value)
            else:
                self.assertEqual(self.context[key], value)
        self.assertIsNot(planned, self.context)
        self.assertIsNot(planned["ahu_modes"], self.context["ahu_modes"])
        self.assertEqual(planned["ahu_modes"][1], "COMFORT")
        np.testing.assert_array_equal(planned["target_lo"][2:], original["target_lo"][2:])
        np.testing.assert_array_equal(planned["bank_reheat_w"][2:], np.zeros(2))
        np.testing.assert_array_equal(planned["band_lo"], original["band_lo"])
        self.assertEqual(planned["mode"], original["mode"])


if __name__ == "__main__":
    unittest.main()
