"""Synthetic checks for the self-consistent V13 airflow candidates."""

import unittest

import numpy as np

from ml_rl.eval.task15_airside import solve_supply_inverse
from submissions.physics.adaptive_empc.v_13_physics import (
    AHU_MAX_FLOW,
    AIR_RHO_CP,
    VAV_MAX_DISCHARGE_K,
    VAV_MIN_DAMPER,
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


if __name__ == "__main__":
    unittest.main()
