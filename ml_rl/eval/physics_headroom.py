"""Attribute V13 energy and quantify conditional headroom on training only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml_rl.eval.benchmark import evaluate_single_scenario, run_benchmark
from smart_buildings.smart_control.simulator import constants
from smart_buildings.smart_control.utils import conversion_utils


SCENARIOS = (
    "building_train_1/fairbanks_1", "building_train_1/phoenix_5",
    "building_train_2/fairbanks_2", "building_train_2/phoenix_6",
)
J_PER_KWH = 3.6e6
AIR_RHO_CP = constants.AIR_DENSITY * constants.AIR_HEAT_CAPACITY
WATER_RHO_CP = constants.WATER_DENSITY * constants.WATER_HEAT_CAPACITY


def meter_powers(info):
    """Return the official per-device energy rates in W, grouped by carrier."""
    ahus = info.air_handler_reward_infos.values()
    boilers = info.boiler_reward_infos.values()
    heat_pumps = info.heat_pump_reward_infos.values()
    return {
        "fan": sum(a.blower_electrical_energy_rate for a in ahus),
        "chiller": sum(abs(a.air_conditioning_electrical_energy_rate) for a in ahus),
        "pump": sum(b.pump_electrical_energy_rate for b in boilers)
        + sum(abs(p.pump_electrical_energy_rate) for p in heat_pumps),
        "heat_pump": sum(abs(p.electricity_heating_energy_rate) for p in heat_pumps),
        "boiler_gas": sum(b.natural_gas_heating_energy_rate for b in boilers),
    }


def meter_weights(reward_function, info, response):
    """Exact per-W E and G coefficients for electrical and gas device rates."""
    start = conversion_utils.proto_to_pandas_timestamp(info.start_timestamp)
    end = conversion_utils.proto_to_pandas_timestamp(info.end_timestamp)
    electricity = reward_function._electricity_energy_cost
    gas = reward_function._natural_gas_energy_cost
    maxima = np.array([reward_function._max_electricity_rate, reward_function._max_natural_gas_rate])
    cost = np.array([m.cost(start, end, 1.0) for m in (electricity, gas)])
    carbon = np.array([m.carbon(start, end, 1.0) for m in (electricity, gas)])
    return response.energy_cost_weight * cost / (cost @ maxima), response.carbon_emission_weight * carbon / (carbon @ maxima)


class HeadroomObserver:
    """Training-only observer. Simulator state stays outside the policy."""

    def __init__(self):
        self.kwh = defaultdict(float)
        self.energy = defaultdict(float)
        self.carbon = defaultdict(float)
        self.thermal_kwh = defaultdict(float)
        self.proxy_scores = defaultdict(float)
        self.min_electric_weight = float("inf")
        self.steps = 0

    def start(self, env):
        sim = env.building.simulator
        grid = sim.building
        volume = (grid.cv_size_cm / 100.0) ** 2 * grid.floor_height_cm / 100.0
        self.cv_capacity = grid.density * grid.heat_capacity * volume
        self.cv_capacity[grid.cv_type == constants.LABEL_FOR_EXTERIOR_SPACE] = 0.0
        self.initial_building_stock = self.stock_kwh(grid)
        self.previous_tank = sim.hvac.hot_water_system.supply_water_temperature_sensor
        self.previous_oat = sim.weather_controller.get_current_temp(sim.current_timestamp)

    def stock_kwh(self, grid):
        return float(self.cv_capacity.ravel() @ (grid.temp.ravel() - 273.15) / J_PER_KWH)

    def record(self, env, info, response, *, final):
        self.steps += 1
        dt = info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()
        dt_s = dt * 1e-9
        kwh_per_w = dt_s / J_PER_KWH
        e, g = meter_weights(env.reward_function, info, response)
        w_e, w_g = e + g
        self.min_electric_weight = min(self.min_electric_weight, float(w_e))
        power = meter_powers(info)
        for device, watts in power.items():
            carrier = int(device == "boiler_gas")
            self.kwh[device] += watts * kwh_per_w
            self.energy[device] += watts * e[carrier]
            self.carbon[device] += watts * g[carrier]
        if not np.isclose(sum(p * e[int(d == "boiler_gas")] for d, p in power.items()),
                          response.energy_cost_weight * response.normalized_energy_cost):
            raise ValueError("Device energy attribution disagrees with reward")
        if not np.isclose(sum(p * g[int(d == "boiler_gas")] for d, p in power.items()),
                          response.carbon_emission_weight * response.normalized_carbon_emission):
            raise ValueError("Device carbon attribution disagrees with reward")

        sim = env.building.simulator
        hws = sim.hvac.hot_water_system
        outside = sim.weather_controller.get_current_temp(sim.current_timestamp)
        water = hws.supply_water_temperature_sensor
        reheat = 0.0
        if hws.energy_balance:
            reheat = WATER_RHO_CP * hws.total_flow_rate * (self.previous_tank - hws.return_water_temperature_sensor)
            loss = hws.compute_thermal_dissipation_rate(self.previous_tank, self.previous_oat)
            stock = WATER_RHO_CP * hws._heat_source._water_capacity * (water - self.previous_tank) / J_PER_KWH
            self.thermal_kwh["reheat"] += reheat * kwh_per_w
            self.thermal_kwh["boiler_standing_loss"] += loss * kwh_per_w
            self.thermal_kwh["boiler_inventory_change"] += stock
            self.thermal_kwh["boiler_balance_residual"] += (power["boiler_gas"] - reheat - loss) * kwh_per_w - stock
            self.proxy_scores["all_tank_loss_removed"] += loss * w_g
            if hws.total_flow_rate <= 1e-9:
                self.thermal_kwh["burner_without_water_flow"] += power["boiler_gas"] * kwh_per_w
        self.previous_tank, self.previous_oat = water, outside

        system = sim.hvac.air_handler
        ahus = system.ahus if hasattr(system, "ahus") else (system,)
        moving = [a for a in ahus if a.air_flow_rate > 0.0]
        if moving:
            returns = sim._recirculation_temps(sim.building.get_zone_average_temps())
            cooled = 0.0
            for ahu in moving:
                gap = outside - returns[ahu.device_id()]
                outdoor = AIR_RHO_CP * ahu.ambient_flow_rate * gap
                minimum = AIR_RHO_CP * ahu.air_flow_rate * (1.0 - ahu._max_recirculation) * gap
                self.thermal_kwh["outdoor_air_heating_burden"] += max(0.0, -outdoor) * kwh_per_w
                self.thermal_kwh["outdoor_air_cooling_burden"] += max(0.0, outdoor) * kwh_per_w
                self.thermal_kwh["minimum_outdoor_air_heating_at_same_flow"] += max(0.0, -minimum) * kwh_per_w
                self.thermal_kwh["minimum_outdoor_air_cooling_at_same_flow"] += max(0.0, minimum) * kwh_per_w
                cooled += abs(ahu.compute_cooling_electrical_energy_rate(returns[ahu.device_id()], outside)) * ahu._cooling_cop
                pressure = ahu.supply_air_static_pressure_setpoint
                excess = (pressure - ahu._min_supply_air_static_pressure) * (ahu.air_flow_rate + ahu.ambient_flow_rate)
                self.proxy_scores["all_fan_pressure_premium_removed"] += w_e * excess / ahu.fan_efficiency
            self.thermal_kwh["site_cooling_reheat_overlap"] += min(cooled, max(reheat, 0.0)) * kwh_per_w
        self.proxy_scores["all_pump_energy_removed"] += w_e * power["pump"]
        if response.total_occupancy <= 0.0:
            self.proxy_scores["hvac_during_zero_occupancy_including_preconditioning"] += sum(
                p * (w_g if d == "boiler_gas" else w_e) for d, p in power.items()
            )
        self.proxy_scores["chiller_score_total"] += w_e * power["chiller"]
        if final:
            self.thermal_kwh["building_inventory_change"] = self.stock_kwh(sim.building) - self.initial_building_stock

    def summary(self):
        # Official episodes use a 300 s step. This relaxes thermal, comfort and
        # capacity constraints and holds total electrical cooling energy fixed.
        ideal_shift = self.kwh["chiller"] * J_PER_KWH / 300.0 * self.min_electric_weight
        self.proxy_scores["perfect_same_kwh_chiller_price_shift"] = self.proxy_scores.pop("chiller_score_total") - ideal_shift
        return {
            "device_kwh": dict(self.kwh),
            "device_mean_energy_score": {d: float(v / self.steps) for d, v in self.energy.items()},
            "device_mean_carbon_score": {d: float(v / self.steps) for d, v in self.carbon.items()},
            "thermal_kwh": dict(self.thermal_kwh),
            "conditional_proxy_mean_score": {d: float(v / self.steps) for d, v in self.proxy_scores.items()},
        }


def evaluate_headroom(**kwargs):
    observer = HeadroomObserver()
    result = evaluate_single_scenario(**kwargs, episode_observer=observer)
    return {**result, "energy_headroom": observer.summary()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    summary = run_benchmark(
        experiment_id="task90_v13_energy_headroom", split_name="training_set",
        policy_ids=["v_13_physics"], output_dir=Path("results/ml_rl_experiments/task90_v13_energy_headroom"),
        steps=720, workers=1, resume=opts.resume, training_scenarios=list(SCENARIOS),
        evaluator_fn=evaluate_headroom,
    )
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
