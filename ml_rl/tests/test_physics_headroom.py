from types import SimpleNamespace
import unittest

import numpy as np

from ml_rl.eval.physics_headroom import meter_powers, meter_weights
from smart_buildings.smart_control.proto.smart_control_reward_pb2 import RewardInfo


class PhysicsHeadroomTests(unittest.TestCase):
    def test_metered_cooling_sign_and_carrier_split(self):
        info = RewardInfo()
        info.air_handler_reward_infos["AHU"].blower_electrical_energy_rate = 41
        info.air_handler_reward_infos["AHU"].air_conditioning_electrical_energy_rate = -121
        info.boiler_reward_infos["boiler"].natural_gas_heating_energy_rate = 204
        info.boiler_reward_infos["boiler"].pump_electrical_energy_rate = 10
        info.heat_pump_reward_infos["heat_pump"].electricity_heating_energy_rate = -90
        info.heat_pump_reward_infos["heat_pump"].pump_electrical_energy_rate = 3
        self.assertEqual(meter_powers(info), {
            "fan": 41, "chiller": 121, "pump": 13, "heat_pump": 90, "boiler_gas": 204,
        })

    def test_carrier_allocation_uses_combined_denominators(self):
        def model(e, g):
            return SimpleNamespace(cost=lambda start, end, watts: e * watts,
                                   carbon=lambda start, end, watts: g * watts)

        reward = SimpleNamespace(
            _electricity_energy_cost=model(2, 6), _natural_gas_energy_cost=model(1, 4),
            _max_electricity_rate=100, _max_natural_gas_rate=300,
        )
        response = SimpleNamespace(energy_cost_weight=0.2, carbon_emission_weight=0.2)
        info = RewardInfo()
        info.end_timestamp.seconds = 300
        e, g = meter_weights(reward, info, response)
        np.testing.assert_allclose(e, 0.2 * np.array([2, 1]) / 500)
        np.testing.assert_allclose(g, 0.2 * np.array([6, 4]) / 1800)
