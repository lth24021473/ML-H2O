"""Checks for delay, local covariance, and conservative exchange."""

import unittest

import numpy as np

from ml_rl.eval.task12_thermal import forecast
from ml_rl.eval.task14_observer import DT, Observer, thermal_step
from ml_rl.eval.task14_replay import initialize_block, stable_lag_one_correlation


class Task14ObserverTests(unittest.TestCase):
    def setUp(self):
        self.state = np.array([[293.0, 295.0], [296.0, 297.0], [281.0, 295.0]])
        self.model = {
            "c_air": np.array([3e5, 5e5]), "c_mass": np.array([4e6, 8e6]),
            "g_am": np.array([800.0, 1200.0]), "u_ext": np.array([90.0, 0.5]),
            "zone_ext_area": np.array([55.0, 0.0]), "adj_g": np.array([[0.0, 23.0], [23.0, 0.0]]),
            "q_bias": np.array([110.0, -60.0]), "initial": self.state.copy(),
        }
        self.forcing = dict(oat=277.0, g_air=np.array([35.0, 10.0]), t_sup=np.array([289.0, 292.0]),
                            q_int=np.array([110.0, 20.0]), q_rh=np.zeros(2))

    def test_unchanged_v13_mean_and_exact_local_jacobian(self):
        actual, jac, *_ = thermal_step(self.model, self.state, self.forcing, self.model["q_bias"])
        expected = forecast(self.model, [self.forcing], variant="baseline")[0]
        np.testing.assert_allclose(actual[0], expected, rtol=0.0, atol=1e-10)
        h = 1e-3
        for i in range(2):
            for j in range(3):
                plus, minus = self.state.copy(), self.state.copy()
                plus[j, i] += h
                minus[j, i] -= h
                hi, *_ = thermal_step(self.model, plus, self.forcing, self.model["q_bias"])
                lo, *_ = thermal_step(self.model, minus, self.forcing, self.model["q_bias"])
                np.testing.assert_allclose(jac[i, :, j], (hi[:, i] - lo[:, i]) / (2.0 * h), atol=1e-9)

    def test_internal_exchange_changes_no_net_air_slab_energy(self):
        self.model["zone_ext_area"].fill(0.0)
        self.model["u_ext"].fill(0.0)
        self.model["adj_g"].fill(0.0)
        row = {**self.forcing, "q_int": np.zeros(2), "g_air": np.zeros(2)}
        external = np.array([40.0, -20.0])
        exchange = np.array([220.0, -150.0])
        result, _, _, response = thermal_step(self.model, self.state, row, external, exchange)
        stored = self.model["c_air"] * (result[0] - self.state[0]) + self.model["c_mass"] * (result[1] - self.state[1])
        np.testing.assert_allclose(stored, DT * external, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(
            self.model["c_air"] * response[:, 0] + self.model["c_mass"] * response[:, 1], 0.0, atol=1e-10,
        )

    def test_bridge_does_not_assimilate_a_future_measurement(self):
        for variant in ("A", "B"):
            observer = Observer(variant, self.state, self.model["q_bias"])
            other = Observer(variant, self.state, self.model["q_bias"])
            measurement = np.array([293.15, 294.9])
            normal = observer.step(self.model, measurement, self.forcing, self.forcing, 2, 2)
            pulse = {**self.forcing, "q_rh": np.array([9000.0, 0.0])}
            kicked = other.step(self.model, measurement, self.forcing, pulse, 2, 2)
            np.testing.assert_array_equal(observer.lag, other.lag)
            np.testing.assert_array_equal(observer.covariance, other.covariance)
            np.testing.assert_array_equal(normal["preinnovation_air"], kicked["preinnovation_air"])
            self.assertGreater(kicked["initial"][0, 0], normal["initial"][0, 0])

    def test_covariance_remains_psd_and_mean_stays_finite(self):
        for variant in ("A", "B"):
            observer = Observer(variant, self.state, self.model["q_bias"])
            for k in range(96):
                action_mode = 2 if k % 48 < 24 else 0
                measure = np.array([293.5 + 0.3 * np.sin(k / 3), 295.0 - 0.2 * np.sin(k / 5)])
                result = observer.step(self.model, measure, self.forcing, self.forcing, action_mode, action_mode)
                self.assertGreaterEqual(result["diagnostics"]["min_covariance_eigenvalue"], -1e-10)
                self.assertTrue(np.all(np.isfinite(result["initial"])))
            forward = observer.rollout(self.model, result["initial"], [self.forcing] * 36)
            self.assertEqual(forward.shape, (36, 2))
            self.assertTrue(np.all(np.isfinite(forward)))

    def test_replay_freezes_observer_state_at_the_forecast_anchor(self):
        observer = Observer("B", self.state, self.model["q_bias"])
        block = initialize_block(144, "training anchor", self.model, {"B": observer})
        observer.lag[0] += 10.0
        observer.forecast_persistence.fill(0.5)
        frozen = block["frozen_observers"]["B"]
        np.testing.assert_array_equal(frozen.lag, self.state)
        np.testing.assert_array_equal(frozen.forecast_persistence, np.ones(2))

    def test_persistence_excludes_offsets_between_different_zones(self):
        ages = np.broadcast_to(np.arange(1, 6)[:, None], (5, 2))
        static = np.broadcast_to(np.array([1.0, 8.0]), ages.shape)
        self.assertIsNone(stable_lag_one_correlation(static, ages))
        rising = static + ages
        self.assertAlmostEqual(stable_lag_one_correlation(rising, ages), 1.0)


if __name__ == "__main__":
    unittest.main()
