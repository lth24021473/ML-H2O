"""Regression cases for the structural thermal audit."""

import unittest
from types import SimpleNamespace

import numpy as np

from ml_rl.eval.task12_thermal import forecast, local_wall_observability
from ml_rl.eval.task12_geometry import wall_capacity


class Task12ThermalTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "c_air": np.array([1e5, 3e5]), "c_mass": np.array([1e6, 4e6]),
            "g_am": np.array([300.0, 200.0]), "u_ext": np.array([20.0, 0.0]),
            "zone_ext_area": np.array([20.0, 0.0]), "wall_capacity": np.array([1.2e6, 0.0]),
            "adj_g": np.array([[0.0, 250.0], [250.0, 0.0]]), "q_bias": np.zeros(2),
            "initial": np.array([[290.0, 304.0], [295.0, 299.0], [273.0, 304.0]]),
        }
        self.forcing = [dict(oat=277.0, g_air=np.array([35.0, 10.0]), t_sup=np.array([280.0, 290.0]),
                             q_int=np.array([100.0, 20.0]), q_rh=np.zeros(2))] * 36

    def test_coupled_internal_exchange_cancels_in_whole_building_energy(self):
        coupled, residual = forecast(self.model, self.forcing, variant="coupled", return_balance=True)
        _, legacy_residual = forecast(self.model, self.forcing, variant="baseline", return_balance=True)
        self.assertEqual(coupled.shape, (36, 2))
        self.assertTrue(np.all((coupled > 273.0) & (coupled < 305.0)))
        self.assertLess(float(np.abs(residual).max()), 1e-7)
        self.assertGreater(float(np.abs(legacy_residual).max()), 10.0)

    def test_no_edges_reduce_coupled_to_existing_scalar_dynamics(self):
        self.model["adj_g"].fill(0.0)
        baseline = forecast(self.model, self.forcing, variant="baseline")
        coupled = forecast(self.model, self.forcing, variant="coupled")
        wall = forecast(self.model, self.forcing, variant="wall")
        np.testing.assert_allclose(coupled, baseline, rtol=0.0, atol=1e-10)
        np.testing.assert_array_equal(wall[:, 1], baseline[:, 1])
        self.assertGreater(float(np.abs(wall[:, 0] - baseline[:, 0]).max()), 1e-3)

    def test_local_air_sensor_may_observe_wall_with_distinct_couplings(self):
        result = local_wall_observability(self.model)
        self.assertEqual(result["exterior_zones"], 1)
        self.assertEqual(result["full_local_state_rank_zones"], 1)
        self.assertGreater(result["smallest_to_largest_singular_ratio_min"], 0.0)

    def test_facade_volume_distinguishes_two_layers_and_falls_back_for_door(self):
        exterior_area = 2 * (2 + 3) * 0.6

        def geometry(thickness):
            walls = np.pad(np.zeros((2, 3), dtype=int), thickness, constant_values=1)
            zone_map = np.pad(walls, 1, constant_values=2)
            return SimpleNamespace(zone_ext_area=np.array([exterior_area]), zones=[{"room_num": 1}],
                                   metadata={"zone_map": zone_map, "floor_plan": zone_map.copy()})

        nominal = exterior_area * 0.1 * (350.0 * 2400.0) ** 0.5 * 920.0
        self.assertAlmostEqual(wall_capacity(geometry(1))[0], nominal)
        model = geometry(2)
        self.assertAlmostEqual(wall_capacity(model)[0], 3.0 * nominal)
        model.metadata["floor_plan"][2, 3] = 0
        self.assertAlmostEqual(wall_capacity(model)[0], exterior_area * 165000.0)


if __name__ == "__main__":
    unittest.main()
