"""Synthetic checks for the self-consistent V13 airflow candidates."""

import unittest
from unittest import mock

import numpy as np

from ml_rl.eval.task15_airside import solve_supply_inverse
from ml_rl.eval.task15_trial import build_trial_source
from ml_rl.tests.test_representation_and_codec import _build_synthetic_building
from ml_rl.tests.test_v13_physics import _load_policy, _set_observation
from submissions.physics.adaptive_empc.v_13_physics import (
    AHU_MAX_FLOW,
    AIR_RHO_CP,
    MAX_STATIC_PRESSURE_PA,
    VAV_MAX_DISCHARGE_K,
    VAV_MIN_DAMPER,
    VAV_MAX_FLOW,
)


class Task15AirsideTests(unittest.TestCase):
    def test_mixed_heating_and_cooling_and_skip_consistent_row(self):
        air = np.array([289.0, 301.0])
        command = np.array([[305.0], [285.0]])
        recirc = np.array([[0.55], [0.55]])
        max_flow = np.array([[1.8], [1.8]])
        base = np.array([[2700.0, 2200.0]])
        free = np.array([[288.0, 302.0]])
        cool = np.array([[297.0, 298.0]])
        heat = np.array([[294.0, 294.0]])
        rows, damper, flow, mix, supply = solve_supply_inverse(
            air, 280.0, command, recirc, max_flow, np.array([[291.0], [285.0]]),
            base, free, cool, heat, np.array([[False, True]]), np.array([[True, False]]), 340.0,
        )
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_allclose(flow, damper * max_flow[rows], rtol=0.0, atol=1e-12)
        expected_mix = recirc[rows, 0] * (flow @ air) / flow.sum(axis=1) + (1.0 - recirc[rows, 0]) * 280.0
        np.testing.assert_allclose(mix[:, 0], expected_mix, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(supply, np.minimum(command[rows], mix), rtol=0.0, atol=1e-12)

        sat = supply[0, 0]
        heat_flow = 2700.0 * (294.0 - 288.0) / ((VAV_MAX_DISCHARGE_K - 294.0) * AIR_RHO_CP)
        cool_flow = 2200.0 * (302.0 - 298.0) / ((298.0 - sat) * AIR_RHO_CP)
        np.testing.assert_allclose(flow[0], [heat_flow, cool_flow], atol=1e-5, rtol=0.0)

    def test_rejects_a_sign_change_at_a_free_heating_jump(self):
        output = solve_supply_inverse(
            np.array([289.0, 305.0]), 297.0, np.array([[303.0]]), np.array([[0.5]]),
            np.array([[1.0]]), np.array([[293.0]]), np.array([[1000.0, 1000.0]]),
            np.array([[291.0, 295.0]]), np.array([[297.0, 298.0]]), np.array([[294.0, 294.0]]),
            np.array([[False, False]]), np.array([[True, False]]), 340.0,
        )
        # On either side of the 294.12 K heating switch, the changed
        # airflow makes the supply jump to the other side of the switch.
        self.assertEqual(output[0].size, 0)

    def test_free_heating_and_free_cooling_balance_at_candidate_pressure(self):
        pressure_pa = 500.0
        fmax = VAV_MAX_FLOW * np.sqrt(pressure_pa / MAX_STATIC_PRESSURE_PA)
        for air, oat, recirc, seed, free, heating in (
            ([295.0, 301.0], 300.0, 0.60, 298.0, 292.0, True),
            ([301.0, 297.0], 282.0, 0.25, 286.0, 302.0, False),
        ):
            with self.subTest(heating=heating):
                command = 305.0 if heating else 288.5
                base = 1800.0
                rows, damper, flow, _, supply = solve_supply_inverse(
                    np.array(air), oat, np.array([[command]]), np.array([[recirc]]), np.array([[fmax]]),
                    np.array([[seed]]), np.array([[base, base]]), np.array([[free, 296.0]]),
                    np.array([[298.0, 297.0]]), np.array([[294.0, 294.0]]),
                    np.array([[not heating, False]]), np.array([[heating, False]]), 340.0,
                )
                np.testing.assert_array_equal(rows, [0])
                np.testing.assert_allclose(flow, damper * fmax, rtol=0.0, atol=1e-12)
                sat = supply[0, 0]
                self.assertLess(sat, command)
                g = AIR_RHO_CP * flow[0, 0]
                target = 294.0 if heating else 298.0
                self.assertAlmostEqual((base * free + g * sat) / (base + g), target, places=5)

    def test_pressure_and_total_ahu_capacity_limits(self):
        air = np.array([295.0] * 11 + [304.0])
        rows, damper, flow, mix, supply = solve_supply_inverse(
            air, 285.0, np.array([[305.0]]), np.array([[0.6]]), np.array([[2.0]]),
            np.array([[293.0]]), np.array([[1e4] * 11 + [3000.0]]), np.array([[302.0] * 11 + [298.0]]),
            np.full((1, 12), 297.0), np.full((1, 12), 294.0),
            np.ones((1, 12), dtype=bool), np.zeros((1, 12), dtype=bool), 340.0,
        )
        np.testing.assert_array_equal(rows, [0])
        self.assertTrue(np.all(damper >= VAV_MIN_DAMPER))
        self.assertTrue(np.all(damper <= 1.0))
        np.testing.assert_array_equal(damper[0, :11], np.ones(11))
        self.assertAlmostEqual(flow.sum(), AHU_MAX_FLOW, places=12)
        raw = damper * 2.0
        np.testing.assert_allclose(flow, raw * (AHU_MAX_FLOW / raw.sum()), atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(mix[0, 0], 0.6 * float(flow[0] @ air) / AHU_MAX_FLOW + 0.4 * 285.0, places=12)
        np.testing.assert_array_equal(supply, mix)

    def test_omits_zero_and_unchanged_flows(self):
        rows, damper, flow, mix, supply = solve_supply_inverse(
            np.array([289.0, 301.0]), 280.0, np.full((2, 1), 305.0), np.full((2, 1), 0.55),
            np.array([[0.0], [1.8]]), np.full((2, 1), 291.0), np.array([[2700.0, 2200.0]]),
            np.array([[294.0, 296.0]]), np.array([[297.0, 298.0]]), np.array([[294.0, 294.0]]),
            np.array([[False, False]]), np.array([[False, False]]), 340.0,
        )
        self.assertEqual(rows.size, 0)
        self.assertEqual(damper.shape, (0, 2))
        self.assertEqual(flow.shape, (0, 2))
        self.assertEqual(mix.shape, (0, 1))
        self.assertEqual(supply.shape, (0, 1))

    def test_trial_falls_back_to_exact_v13_actions_and_history_without_a_root(self):
        metadata, obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(3, 2))
        baseline = _load_policy(13).TransferPolicy(metadata, None)
        scope = {"__name__": "_task15_parity"}
        with mock.patch.dict("os.environ", {"V13_TUNE": ""}):
            exec(compile(build_trial_source(), "<task15_parity>", "exec"), scope)
        trial = scope["TransferPolicy"](metadata, None)

        def no_root(air, *args):
            zone = np.empty((0, len(air)))
            scalar = np.empty((0, 1))
            return np.empty(0, dtype=np.intp), zone, zone, scalar, scalar

        with mock.patch.dict(scope, {"solve_supply_inverse": mock.Mock(side_effect=no_root)}):
            for hour in (11, 11.08333333, 11.16666667):
                _set_observation(baseline, obs, hour, True, True, 10.0)
                obs[baseline._z_temp_obs] = np.linspace(-1.1, 1.2, baseline.num_zones)
                reference, candidate = baseline.get_action(obs), trial.get_action(obs)
                for key in reference:
                    np.testing.assert_array_equal(candidate[key], reference[key])
                for key in ("g_air", "t_sup", "q_rh"):
                    np.testing.assert_array_equal(trial.hist_km1[key], baseline.hist_km1[key])
            self.assertGreater(scope["solve_supply_inverse"].call_count, 0)
        self.assertEqual(trial.action_fallbacks, 0)


if __name__ == "__main__":
    unittest.main()
