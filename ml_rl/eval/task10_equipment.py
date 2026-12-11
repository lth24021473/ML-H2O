"""Device equations for the training-only direct-action oracle.

The oracle reads installed equipment parameters when it is initialized. Calls
to predict and chiller use the supplied numerical state without running or
changing the official simulator. This module is for offline analysis.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from smart_buildings.smart_control.simulator import constants

AIR_CAPACITY = constants.AIR_DENSITY * constants.AIR_HEAT_CAPACITY
WATER_CAPACITY = constants.WATER_DENSITY * constants.WATER_HEAT_CAPACITY
PASCALS_PER_BAR = 100000.0
MIN_VAV_FLOW = 1e-5


def _maximum(left, right):
    return np.where(np.real(left) >= np.real(right), left, right)


def _minimum(left, right):
    return np.where(np.real(left) <= np.real(right), left, right)


def _clip(values, lower, upper):
    return _minimum(_maximum(values, lower), upper)


def _positive_sqrt(values):
    positive = np.real(values) > 0.0
    return np.where(positive, np.sqrt(np.where(positive, values, 1.0)), 0.0)


def _native(command, lower, upper):
    return lower + 0.5 * (_clip(command, -1.0, 1.0) + 1.0) * (upper - lower)


def _normalized(native, lower, upper):
    return np.clip(2.0 * (native - lower) / (upper - lower) - 1.0, -1.0, 1.0)


class MeterInputs(NamedTuple):
    zone_flow: np.ndarray
    ahu_flow: np.ndarray
    ahu_on: np.ndarray
    sat_command: np.ndarray
    recirculation: np.ndarray
    heat_pump_thermal_w: np.ndarray


class OracleEquipment:
    """Predict equipment outputs for action vectors in a V13 action layout.

    Zone-indexed arrays follow policy.zones. Use the same ordering for air.
    All vector inputs may have leading batch dimensions. Power is in watts,
    temperatures in kelvins, and flows in m³/s. The real input selects the
    active device branch when evaluating complex-step derivatives. At a kink,
    the result follows one active branch. Zero pump pressure has no finite
    two-sided derivative and is evaluated on the zero-flow branch.
    """

    def __init__(self, policy, env):
        simulator = env.building.simulator
        hvac = simulator.hvac
        ahus = getattr(hvac.air_handler, "ahus", (hvac.air_handler,))
        ahu_by_id = {ahu.device_id(): ahu for ahu in ahus}
        ordered_ahus = [ahu_by_id[ctrl["ahu_id"]] for ctrl in policy.ahu_controllers]
        vavs = [hvac.vavs[zone["vav_id"]] for zone in policy.zones]
        if len(ordered_ahus) != len(ahus) or len(vavs) != len(hvac.vavs):
            raise ValueError("The oracle requires a complete V13 equipment layout")
        for zone, vav in zip(policy.zones, vavs):
            if tuple(hvac.get_zones_for_vav(zone["vav_id"])) != (zone["room_id"],):
                raise ValueError("The oracle requires one VAV per room")
            if vav.air_handler is not ordered_ahus[zone["ahu_idx"]]:
                raise ValueError("V13 AHU assignments do not match installed VAVs")

        self.sat_idx = np.asarray([ctrl["temp_act_idx"] for ctrl in policy.ahu_controllers], dtype=int)
        self.pressure_idx = np.asarray([ctrl["pressure_act_idx"] for ctrl in policy.ahu_controllers], dtype=int)
        self.recirc_idx = np.asarray([ctrl["recirc_act_idx"] for ctrl in policy.ahu_controllers], dtype=int)
        self.on_idx = np.asarray([ctrl["run_discrete_idx"] for ctrl in policy.ahu_controllers], dtype=int)
        self.damper_idx = np.asarray([zone["damper_act_idx"] for zone in policy.zones], dtype=int)
        self.valve_idx = np.asarray([zone["reheat_act_idx"] for zone in policy.zones], dtype=int)
        self.water_idx = int(policy.water_temp_idx)
        self.dp_idx = int(policy.water_dp_idx)
        self.plant_idx = int(policy.water_discrete_idx)
        self.sat_range = policy.sup_air_min, policy.sup_air_max
        self.pressure_range = policy.static_p_min, policy.static_p_max
        self.water_range = policy.water_min, policy.water_max
        self.dp_range = policy.dp_min, policy.dp_max

        self.zone_ahu = np.asarray([zone["ahu_idx"] for zone in policy.zones], dtype=int)
        self.ahu_zones = tuple(np.asarray(ctrl["zone_indices"], dtype=int) for ctrl in policy.ahu_controllers)
        self.membership = np.eye(len(ordered_ahus))[self.zone_ahu]
        self.room_areas = np.asarray([len(simulator.building.room_dict[z["room_id"]]) for z in policy.zones])
        self.ahu_area = np.maximum(1.0, self.room_areas @ self.membership)
        self.fan_pressure_min = np.asarray([ahu._min_supply_air_static_pressure for ahu in ordered_ahus])
        self.fan_capacity = np.asarray([ahu.max_air_flow_rate for ahu in ordered_ahus])
        self.fan_efficiency = np.asarray([ahu.fan_efficiency for ahu in ordered_ahus])
        self.recirc_max = np.asarray([ahu._max_recirculation for ahu in ordered_ahus])
        self.cooling_cop = np.asarray([ahu._cooling_cop for ahu in ordered_ahus])
        self.damper_min = np.asarray([vav.min_damper_setting for vav in vavs])
        max_flow = np.asarray([vav.max_air_flow_rate for vav in vavs])
        self.airflow_coefficient = max_flow / np.sqrt([vav._max_air_flow_static_pressure for vav in vavs])
        self.serves_zone = max_flow > 0.0
        self.discharge_max = np.asarray([vav._max_discharge_air_temperature for vav in vavs])
        self.valve_kv = np.asarray([vav._reheat_max_water_flow_factor for vav in vavs])

        hws = hvac.hot_water_system
        source = hws._heat_source
        self.pump_efficiency = hws._pump._water_pump_efficiency
        self.header_resistance = hws._header_resistance
        self.timestep = simulator._time_step_sec
        self.is_heat_pump = hasattr(source, "_nominal_cop")
        if self.is_heat_pump:
            self.heat_pump_nominal_cop = source._nominal_cop
            self.heat_pump_capacity = source._max_capacity_w
        elif hws.energy_balance:
            self.tank_capacity = WATER_CAPACITY * source._water_capacity
            self.tank_heat_per_second = self.tank_capacity * source._heating_rate / 60.0
            outer_radius = source._tank_radius + source._insulation_thickness
            resistance = (
                np.log(outer_radius / source._tank_radius) / source._insulation_conductivity
                + 1.0 / (source._convection_coefficient * outer_radius)
            )
            self.tank_ua = 2.0 * np.pi * source._tank_length / resistance
        else:
            raise ValueError("The oracle requires an energy-balanced boiler or an ASHP")

    def _return_air(self, flow, air):
        weighted_flow = flow * self.serves_zone
        ahu_flow = weighted_flow @ self.membership
        flowing = np.real(ahu_flow) > 0.0
        weighted_air = (weighted_flow * air) @ self.membership
        area_air = (self.room_areas * air) @ self.membership
        flow_air = weighted_air / np.where(flowing, ahu_flow, 1.0)
        return np.where(flowing, flow_air, area_air / self.ahu_area)

    def predict(self, continuous, discrete, air, oat, tank):
        """Return flow, SAT, reheat, fan, pump, gas, next tank, and meter inputs."""
        continuous, discrete = np.asarray(continuous), np.asarray(discrete)
        air, oat, tank = np.asarray(air), np.asarray(oat), np.asarray(tank)
        ahu_on = discrete[..., self.on_idx] == 1
        plant_on = discrete[..., self.plant_idx] == 1
        sat_command = _native(continuous[..., self.sat_idx], *self.sat_range)
        pressure = _native(continuous[..., self.pressure_idx], *self.pressure_range)
        pressure = np.where(ahu_on, _maximum(pressure, self.fan_pressure_min), 0.0)
        recirc = _minimum(_native(continuous[..., self.recirc_idx], 0.0, 1.0), self.recirc_max)
        damper = _maximum(_native(continuous[..., self.damper_idx], 0.0, 1.0), self.damper_min)
        free_flow = _maximum(
            damper * self.airflow_coefficient * _positive_sqrt(pressure[..., self.zone_ahu]),
            MIN_VAV_FLOW,
        )
        demand = free_flow @ self.membership
        scale = _minimum(1.0, self.fan_capacity / np.where(np.real(demand) > 0.0, demand, 1.0))
        zone_flow = free_flow * scale[..., self.zone_ahu]
        ahu_flow = _minimum(demand, self.fan_capacity)
        return_air = self._return_air(zone_flow, air)
        mixed = (1.0 - recirc) * oat[..., None] + recirc * return_air
        sat = np.where(ahu_on, _minimum(sat_command, mixed), mixed)
        zone_sat = sat[..., self.zone_ahu]
        fan_w = np.sum(ahu_flow * pressure * (2.0 - recirc) / self.fan_efficiency, axis=-1)

        water_sp = _native(continuous[..., self.water_idx], *self.water_range)
        dp = np.where(plant_on, _native(continuous[..., self.dp_idx], *self.dp_range), 0.0)
        valve_kv = self.valve_kv * _native(continuous[..., self.valve_idx], 0.0, 1.0)
        kv_sum = valve_kv.sum(axis=-1)
        flow_per_kv = _positive_sqrt(dp / (1.0 + self.header_resistance * kv_sum**2)) / 3600.0
        water_flow = kv_sum * flow_per_kv
        pump_w = water_flow * dp * PASCALS_PER_BAR / self.pump_efficiency
        water_supply = water_sp if self.is_heat_pump else tank
        water_to_air = water_supply[..., None] - zone_sat
        air_capacity = AIR_CAPACITY * zone_flow
        water_capacity = (WATER_CAPACITY * flow_per_kv[..., None]) * valve_kv
        coil_w = _minimum(air_capacity, water_capacity) * water_to_air
        discharge_cap = air_capacity * _maximum(0.0, self.discharge_max - zone_sat)
        coil_w = np.where(np.real(water_to_air) > 0.0, _minimum(coil_w, discharge_cap), coil_w)
        tank_draw = coil_w.sum(axis=-1)
        reheat_w = coil_w * self.serves_zone

        if self.is_heat_pump:
            heat_pump_thermal = _minimum(_maximum(0.0, tank_draw), self.heat_pump_capacity)
            gas_w = np.zeros_like(tank_draw)
            tank_next = water_sp
        else:
            loss_w = self.tank_ua * _maximum(0.0, tank - oat)
            required_w = self.tank_capacity * (water_sp - tank) / self.timestep + tank_draw + loss_w
            max_burn = _maximum(0.0, tank_draw) + loss_w + self.tank_heat_per_second
            gas_w = _clip(required_w, 0.0, max_burn)
            tank_next = tank + (gas_w - tank_draw - loss_w) * self.timestep / self.tank_capacity
            heat_pump_thermal = np.zeros_like(gas_w)

        meters = MeterInputs(zone_flow, ahu_flow, ahu_on, sat_command, recirc, heat_pump_thermal)
        return zone_flow * self.serves_zone, zone_sat, reheat_w, fan_w, pump_w, gas_w, tank_next, meters

    def chiller(self, meters: MeterInputs, air_next, oat_next):
        """Calculate metered cooling power using end-step zone air and weather."""
        return_air = self._return_air(meters.zone_flow, np.asarray(air_next))
        oat_next = np.asarray(oat_next)[..., None]
        mixed = (1.0 - meters.recirculation) * oat_next + meters.recirculation * return_air
        temperature_lift = _maximum(0.0, mixed - meters.sat_command)
        return np.sum(meters.ahu_on * meters.ahu_flow * AIR_CAPACITY * temperature_lift / self.cooling_cop, axis=-1)

    def heat_pump(self, meters: MeterInputs, oat_next):
        """Calculate metered ASHP power or zero for a boiler."""
        if not self.is_heat_pump:
            return meters.heat_pump_thermal_w
        cop = _clip(self.heat_pump_nominal_cop + 0.05 * (np.asarray(oat_next) - 280.15), 1.0, 5.0)
        return meters.heat_pump_thermal_w / cop

    def flow_preserving_seed(self, continuous, discrete):
        """Reduce actuator pressure while preserving the requested air and water flows."""
        seed = np.array(continuous, dtype=np.float64, copy=True)
        for ahu, zone_indices in enumerate(self.ahu_zones):
            if not zone_indices.size or discrete[self.on_idx[ahu]] != 1:
                continue
            index = self.pressure_idx[ahu]
            zones = self.damper_idx[zone_indices]
            pressure = max(self.fan_pressure_min[ahu], _native(seed[index], *self.pressure_range))
            damper = np.maximum(self.damper_min[zone_indices], _native(seed[zones], 0.0, 1.0))
            reduced = max(self.fan_pressure_min[ahu], self.pressure_range[0], pressure * damper.max()**2)
            seed[index] = _normalized(reduced, *self.pressure_range)
            seed[zones] = _normalized(damper * np.sqrt(pressure / reduced), 0.0, 1.0)

        if discrete[self.plant_idx] == 1:
            dp = _native(seed[self.dp_idx], *self.dp_range)
            valve = _native(seed[self.valve_idx], 0.0, 1.0)
            max_valve = valve.max()
            if dp > 0.0 and max_valve > 0.0:
                kv_sum = valve @ self.valve_kv
                header = self.header_resistance * kv_sum**2
                reduced = max(self.dp_range[0], dp * (max_valve**2 + header) / (1.0 + header))
                scale = np.sqrt(dp / (reduced * (1.0 + header) - dp * header))
                seed[self.dp_idx] = _normalized(reduced, *self.dp_range)
                seed[self.valve_idx] = _normalized(valve * scale, 0.0, 1.0)
        return seed
