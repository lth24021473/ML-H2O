"""Regression for the local trajectory derivative used by the Task 10 oracle."""

from types import SimpleNamespace
import unittest

import numpy as np

from ml_rl.eval.task10_oracle import ShootingProblem


class TestEquipment:
    is_heat_pump = False
    tank_capacity = 6.27e6

    def predict(self, action, discrete, air, oat, tank):
        flow = 0.5 + 0.1 * action[..., :2]
        sat = np.broadcast_to((285.0 + action[..., 2])[..., None], air.shape)
        fan = 500.0 * flow.sum(axis=-1)
        gas = 1000.0 + 200.0 * action[..., 2]
        return flow, sat, 0.0 * air, fan, 0.0 * gas, gas, tank + gas * 1e-4, flow

    def chiller(self, flow, air, oat):
        return (100.0 * flow * (oat - air)).sum(axis=-1)

    def heat_pump(self, flow, oat):
        return 0.0 * flow.sum(axis=-1)


class Task10OracleTests(unittest.TestCase):
    def test_condensed_adjoint_matches_directional_derivative(self):
        pair = lambda value: np.full(2, value)
        policy = SimpleNamespace(
            num_zones=2, adj_g=np.array([[0.0, 10.0], [10.0, 0.0]]),
            c_air=pair(300000.0), c_mass=pair(610000.0), zone_ext_area=pair(2.0),
            q_bias=pair(5.0), t_mass_est=pair(301.0), te_est=pair(302.0),
            _implicit_coeffs=lambda: (pair(60.0), pair(0.03), pair(1100.0)),
            _ext_coeffs=lambda: (pair(30.0), pair(20.0), pair(10.0), pair(0.02), pair(0.97), pair(0.01), pair(True)),
        )
        trace = [dict(continuous=np.zeros(3), discrete=np.ones(1), dt_s=300.0,
                      oat_before=311.0, oat_after=312.0, comfort_lo=294.0, comfort_hi=297.0,
                      zone_air_after=pair(300.0 + k * 0.01), tank_after=339.9 + k * 0.01,
                      zone_comfort_weight=pair(0.3), electric_energy_weight=2e-6,
                      electric_carbon_weight=1e-6, gas_energy_weight=3e-6, gas_carbon_weight=1e-6)
                 for k in range(3)]
        problem = ShootingProblem(policy, TestEquipment(), {"zone_air": pair(300.1), "tank_k": 340.0}, trace)
        x = np.linspace(-0.11, 0.12, 9)
        direction = np.array([1.0, -0.4, 0.2] * 3)
        h = 1e-5

        def cost(flat):
            _, operating, terminal = problem.rollout(flat.reshape(3, 3), problem.discrete)
            return operating + terminal

        value, grad = problem.objective(x, problem.discrete)
        self.assertAlmostEqual(value, cost(x), places=12)
        self.assertAlmostEqual(float(grad @ direction), (cost(x + h * direction) - cost(x - h * direction)) / (2 * h), places=7)
        for info, anchored in zip(trace, problem.baseline_states[1:]):
            np.testing.assert_allclose(anchored[:2], info["zone_air_after"], atol=1e-10)
            self.assertAlmostEqual(anchored[-1], info["tank_after"], places=10)


if __name__ == "__main__":
    unittest.main()
