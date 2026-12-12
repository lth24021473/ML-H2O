"""Regression for thermal sensitivity and safe gating of identification."""

import unittest

import numpy as np

from ml_rl.eval.task12_thermal import forecast
from ml_rl.eval.task13_identify import HORIZONS, _distinguishable_columns, _history_arrays, _predict, identify


class Task13IdentifyTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "c_air": np.array([4e5, 6e5]), "c_mass": np.array([4e6, 6e6]),
            "g_am": np.array([900.0, 1200.0]), "u_ext": np.array([130.0, 0.5]),
            "zone_ext_area": np.array([95.0, 0.0]), "adj_g": np.array([[0.0, 75.0], [75.0, 0.0]]),
            "q_bias": np.array([25.0, -18.0]),
            "initial": np.array([[294.2, 297.8], [295.0, 297.0], [279.0, 297.8]]),
        }

    def rows(self, count, *, equilibrium=False):
        initial = np.full((3, 2), 295.0) if equilibrium else self.model["initial"]
        return [dict(step=k, t_air=initial[0], t_mass=initial[1], t_ext=initial[2], t_air_next=initial[0],
                     oat=295.0 if equilibrium else 282.0 + 0.1 * k, q_int=np.zeros(2), q_rh=np.zeros(2),
                     g_air=np.zeros(2) if equilibrium else np.array([60.0 + k, 150.0]),
                     t_sup=np.array([291.0, 288.0]), q_bias=np.zeros(2) if equilibrium else self.model["q_bias"])
                for k in range(count)]

    def test_nominal_rollout_matches_v13_equations(self):
        rows = self.rows(36)
        packed, _ = _history_arrays(self.model, rows)
        actual = _predict(self.model, packed)[:, 0, :]
        expected = forecast(self.model, rows, variant="baseline")[np.array(HORIZONS) - 1]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.0)

    def test_complex_step_matches_mass_time_constant_derivative(self):
        packed, _ = _history_arrays(self.model, self.rows(48))
        actual = _predict(self.model, packed, "c_mass", 1e-20j).imag / 1e-20
        h = 1e-4
        expected = (_predict(self.model, packed, "c_mass", h) - _predict(self.model, packed, "c_mass", -h)) / (2.0 * h)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    def test_flat_history_does_not_change_parameters(self):
        for variant in ("A", "B"):
            fitted, diag = identify(self.model, self.rows(144, equilibrium=True), variant=variant)
            self.assertIs(self.model, fitted)
            self.assertEqual(diag["status"], "insufficient_independent_temperature_response")
            self.assertEqual(diag["accepted_log_updates"], {})
            self.assertLess(diag["past_proposal_end"], diag["past_check_start"])

    def test_collinear_directions_have_no_unique_response(self):
        x = np.linspace(-1, 1, 20)
        fraction, _ = _distinguishable_columns(np.column_stack([x, 2.0 * x, x**2]))
        self.assertLess(float(fraction[:2].max()), 1e-10)
        self.assertGreater(float(fraction[2]), 0.9)


if __name__ == "__main__":
    unittest.main()
