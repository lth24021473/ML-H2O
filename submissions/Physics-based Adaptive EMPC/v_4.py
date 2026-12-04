from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None


DT_SEC = 300.0
AIR_DENSITY = 1.2
AIR_CP = 1006.0
AIR_RHO_CP = AIR_DENSITY * AIR_CP  # 1207.2 J / (m^3 K)

WATER_DENSITY = 1000.0
WATER_CP = 4180.0
WATER_RHO_CP = WATER_DENSITY * WATER_CP  # 4.18e6 J / (m^3 K)

AHU_MAX_FLOW = 20.0
VAV_MAX_FLOW = 2.0
VAV_MIN_DAMPER = 0.10
VAV_MAX_DISCHARGE_K = 308.15
VAV_REHEAT_KV = 0.108  # m^3 / (hour * sqrt(bar))

MIN_STATIC_PRESSURE_PA = 200.0
MAX_STATIC_PRESSURE_PA = 2000.0
MAX_RECIRCULATION = 0.70
COOLING_COP = 3.5
FAN_EFFICIENCY = 0.90
ECON_K_PER_PA = COOLING_COP / (FAN_EFFICIENCY * AIR_RHO_CP)  # ~0.0032215 K/Pa

PUMP_EFFICIENCY = 0.98
PASCALS_PER_BAR = 100000.0

DEF_SUP_AIR_MIN_K = 285.0
DEF_SUP_AIR_MAX_K = 305.0
DEF_WATER_MIN_K = 310.0
DEF_WATER_MAX_K = 350.0
DEF_DP_MIN_BAR = 0.0
DEF_DP_MAX_BAR = 20.0

WEEKDAY_ELEC_CENTS = np.array(
    [16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16],
    dtype=np.float64,
)
WEEKEND_ELEC_CENTS = np.full(24, 16.0, dtype=np.float64)
ELEC_CARBON_KG_MWH = np.array(
    [
        88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
        89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
        93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
    ],
    dtype=np.float64,
)
ELEC_SCALE_PER_AHU = 80000.0
GAS_SCALE_PER_AHU = 205000.0
GAS_EQUIV_CENTS_KWH = 3.0785
GAS_CARBON_KG_MWH = 181.253

BOILER_HEAT_RATE_K_PER_STEP = 2.5
BOILER_TANK_CAP_J_PER_K = 1.5 * WATER_RHO_CP  # ~6.27e6 J/K
HYDRAULIC_CAP_COEFF = WATER_RHO_CP * (VAV_REHEAT_KV * math.sqrt(DEF_DP_MAX_BAR) / 3600.0)  # 560.8 W/K

_TUNE_DEFAULTS = {
    "horizon": 5,          # Multi-step MPC rollout steps during occupied period
    "pre_win": 75.0,       # Boiler prewarm & free night-flush window (minutes before morning start)
    "pre_win_h": 20.0,     # Max AHU pre-heating window (minutes before morning start)
    "pre_win_c": 15.0,     # Max AHU pre-cooling window (minutes before morning start)
    "hol_steps": 6,        # Workday 0-occupant steps before holiday shutdown (30 min -> 06:30)
    "w_extra": 0.6,        # Safety K added to predicted HWS target
    "margin_min": 0.05,    # Minimum comfort safety buffer (K)
    "margin_max": 0.30,    # Maximum comfort safety buffer (K)
}
try:
    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V4_TUNE", "{}"))}
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


class TransferPolicy:
    """Lag-Compensated 2R2C Kalman + Multi-Step Closed-Loop Economic MPC (v4)."""

    name = "v_4"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        self.comfort_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        self.zone_temp_std = float(zt_norm.get("sample_std", 5.0))

        oat_norm = obs_norm.get("outside_air_temperature_sensor", {})
        self.oat_mean = float(oat_norm.get("sample_mean", 295.0))
        self.oat_std = float(oat_norm.get("sample_std", 10.0))

        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.sup_air_min, self.sup_air_max = self._get_action_range(
            act_norm, "supply_air_temperature_setpoint", DEF_SUP_AIR_MIN_K, DEF_SUP_AIR_MAX_K
        )
        self.static_p_min, self.static_p_max = self._get_action_range(
            act_norm, "supply_air_static_pressure_setpoint", 0.0, MAX_STATIC_PRESSURE_PA
        )
        self.water_min, self.water_max = self._get_action_range(
            act_norm, "supply_water_temperature_setpoint", DEF_WATER_MIN_K, DEF_WATER_MAX_K
        )
        self.dp_min, self.dp_max = self._get_action_range(
            act_norm, "differential_pressure_setpoint", DEF_DP_MIN_BAR, DEF_DP_MAX_BAR
        )

        self._build_index_tables()
        self._init_thermal_model_and_observer()
        self._build_ahu_search_grids()

        self.step_count = 0
        self.prev_oat = 293.0
        self.prev_water_temp = 340.0

        # Scale-invariant occupancy tracking (works with any normalization constant >= 0)
        self.min_occ_obs = float("inf")
        self.max_occ_obs = float("-inf")
        self.zero_occ_ref = float("inf")
        self.seen_noncomfort = False
        self.workday_zero_occ_steps = 0
        self.workday_seen_occ = False
        self.last_day_idx = -1

        # 2-step causal history for 1-step zone sensor lag compensation:
        # obs_s measures T_air(end of step s-2), while hws/oat are at step s.
        self.hist_km1: dict[str, Any] | None = None
        self.hist_km2: dict[str, Any] | None = None
        self.prev_ahu_on = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_t_ret = np.full(self.num_ahus, 294.0, dtype=np.float64)
        self.prev_zone_f_act = np.zeros(self.num_zones, dtype=np.float64)

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    @staticmethod
    def _get_action_range(
        act_norm: Mapping[str, Any],
        substring: str,
        default_min: float,
        default_max: float,
    ) -> tuple[float, float]:
        for k, v in act_norm.items():
            if substring in k and isinstance(v, Mapping):
                lo = float(v.get("min_native_value", default_min))
                hi = float(v.get("max_native_value", default_max))
                if hi > lo:
                    return lo, hi
        return default_min, default_max

    def _find_obs(self, name: str) -> int | None:
        return self._field_to_idx.get(name)

    def _build_index_tables(self) -> None:
        self._field_to_idx = {name: i for i, name in enumerate(self.field_names)}

        self.hod_sin_idx = self._find_obs("hod_sin_000")
        self.hod_cos_idx = self._find_obs("hod_cos_000")
        self.dow_sin_idx = self._find_obs("dow_sin_000")
        self.dow_cos_idx = self._find_obs("dow_cos_000")
        self.comfort_now_idx = self._find_obs("comfort_mode_now")
        self.comfort_soon_idx = self._find_obs("comfort_mode_soon")
        self.num_occ_idx = self._find_obs("num_occupants")
        self.hws_temp_sensor_idx = self._find_obs("hws_supply_water_temperature_sensor")

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.num_ahus = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.num_ahus]

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_dp_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.num_ahus else None
        )
        self.water_discrete_idx = self.n_discrete - 1

        self.zones: list[dict[str, Any]] = []
        self.ahu_controllers: list[dict[str, Any]] = []

        for a_idx, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zone_local_indices: list[int] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                temp_obs_idx = self._find_obs(f"{vav_id}_zone_air_temperature_sensor")
                if temp_obs_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                z_idx = len(self.zones)
                self.zones.append(
                    {
                        "z_idx": z_idx,
                        "ahu_idx": a_idx,
                        "room_id": room,
                        "room_num": self._numeric_suffix(room),
                        "vav_id": vav_id,
                        "temp_obs_idx": temp_obs_idx,
                        "heat_sp_idx": self._find_obs(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp_idx": self._find_obs(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_act_idx": act_map.get("supply_air_damper_percentage_command"),
                        "reheat_act_idx": act_map.get("reheat_valve_percentage_command"),
                    }
                )
                zone_local_indices.append(z_idx)

            oat_idx = self._find_obs(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            self.ahu_controllers.append(
                {
                    "ahu_idx": a_idx,
                    "ahu_id": ahu_id,
                    "temp_act_idx": self.temp_indices[a_idx],
                    "pressure_act_idx": (
                        self.pressure_indices[a_idx]
                        if a_idx < len(self.pressure_indices)
                        else None
                    ),
                    "recirc_act_idx": (
                        self.recirculation_indices[a_idx]
                        if a_idx < len(self.recirculation_indices)
                        else None
                    ),
                    "run_discrete_idx": a_idx,
                    "oat_obs_idx": oat_idx,
                    "zone_indices": np.asarray(zone_local_indices, dtype=np.int32),
                }
            )

        self.num_zones = len(self.zones)

        self.global_oat_idx = next(
            (c["oat_obs_idx"] for c in self.ahu_controllers if c["oat_obs_idx"] is not None),
            None,
        )
        if self.global_oat_idx is None:
            for i, name in enumerate(self.field_names):
                if "outside_air_temperature" in name:
                    self.global_oat_idx = i
                    break

        self._z_temp_obs = np.asarray([z["temp_obs_idx"] for z in self.zones], dtype=np.int32)
        self._z_ahu_idx = np.asarray([z["ahu_idx"] for z in self.zones], dtype=np.int32)
        self._z_damper_act = [z["damper_act_idx"] for z in self.zones]
        self._z_reheat_act = [z["reheat_act_idx"] for z in self.zones]
        self._z_heat_sp = [z["heat_sp_idx"] for z in self.zones]
        self._z_cool_sp = [z["cool_sp_idx"] for z in self.zones]

    def _extract_geometry_priors(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract floor area (m^2) and exact exterior wall area (m^2) per zone."""
        areas = np.full(self.num_zones, 65.0, dtype=np.float64)
        ext_wall_areas = np.full(self.num_zones, 20.0, dtype=np.float64)

        grid = self.metadata.get("zone_map")
        if grid is None:
            grid = self.metadata.get("floor_plan")
        if grid is None or _scipy_ndimage is None or self.num_zones == 0:
            return areas, ext_wall_areas

        try:
            arr = np.asarray(grid)
            if arr.ndim != 2:
                return areas, ext_wall_areas
            interior = arr == 0
            exterior = arr == 2
            labeled, n_comp = _scipy_ndimage.label(interior)
            if n_comp <= 0:
                return areas, ext_wall_areas

            # Count exact perimeter pixels separated from exterior by 1-2 wall cells
            ext_border = _scipy_ndimage.binary_dilation(exterior, iterations=2) & interior
            # Weight 4-neighbor exterior exposure using single-cell exterior-band edge count
            ext_outer = _scipy_ndimage.binary_dilation(exterior, iterations=3) & interior
            cv_area_m2 = 0.2 * 0.2
            wall_height_m = 3.0

            comp_sizes = np.bincount(labeled.ravel())
            comp_ext_b = np.bincount(labeled[ext_border].ravel(), minlength=n_comp + 1)
            comp_ext_o = np.bincount(labeled[ext_outer].ravel(), minlength=n_comp + 1)

            for i, z in enumerate(self.zones):
                rnum = z["room_num"]
                if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                    areas[i] = max(18.0, float(comp_sizes[rnum]) * cv_area_m2)
                    # Blend inner & outer band to estimate true facade length smoothly
                    ext_px = 0.65 * float(comp_ext_b[rnum]) + 0.35 * float(comp_ext_o[rnum])
                    ext_len_m = ext_px * 0.2 * 0.45
                    ext_wall_areas[i] = max(0.0, ext_len_m * wall_height_m)
        except Exception:
            pass

        return areas, ext_wall_areas

    def _init_thermal_model_and_observer(self) -> None:
        """Initialize physically realistic 2R2C thermal parameters and Kalman state."""
        self.zone_area, self.zone_ext_area = self._extract_geometry_priors()

        # Fast air + shallow inner film capacitance (~5.5 kJ/m^2K nominal, range 3.0..18 kJ/m^2K)
        self.c_air = np.clip(self.zone_area * 5.5e3, 8.0e4, 2.5e6)
        self.c_air_min = np.clip(self.zone_area * 3.0e3, 4.5e4, 1.2e6)
        self.c_air_max = np.clip(self.zone_area * 1.8e4, 3.0e5, 6.0e6)

        # Slow slab/wall capacitance (~65 kJ/m^2K nominal, online adaptable across 25..150 kJ/m^2K)
        self.c_mass = np.clip(self.zone_area * 6.5e4, 9.0e5, 2.2e7)
        self.c_mass_min = np.clip(self.zone_area * 2.5e4, 4.0e5, 8.0e6)
        self.c_mass_max = np.clip(self.zone_area * 1.6e5, 2.5e6, 4.5e7)

        # Air-to-interior-surfaces conductance (~13 W/m^2K floor-normalized across floor+ceiling+walls)
        self.g_am = np.clip(self.zone_area * 13.0, 180.0, 6500.0)
        self.g_am_min = np.clip(self.zone_area * 4.0, 60.0, 2000.0)
        self.g_am_max = np.clip(self.zone_area * 30.0, 400.0, 15000.0)
        self.u_ext = np.clip(self.zone_ext_area * 1.45, 0.5, 600.0)
        self.u_ext_min = np.maximum(0.2, self.zone_ext_area * 0.30)
        self.u_ext_max = np.maximum(40.0, self.zone_ext_area * 10.0 + 25.0)

        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 25.0, 400.0, 4000.0)

        # Lagged state X_{k-1} (filtered by obs_k) AND current propagated state X_k
        self.x_lag_air = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.x_lag_mass = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_air_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_mass_est = np.full(self.num_zones, 294.0, dtype=np.float64)

        self.kalman_P = np.zeros((self.num_zones, 2, 2), dtype=np.float64)
        self.kalman_P[:, 0, 0] = 0.25
        self.kalman_P[:, 1, 1] = 1.5
        self.kf_q_air = 0.025
        self.kf_q_mass = 0.020
        self.kf_r_meas = 1e-4

        self.err_ema = np.full(self.num_zones, 0.14, dtype=np.float64)
        self._k_ahus = max(1, self.num_ahus)

    def _energy_weights(self, hour_f: float, is_weekday: bool) -> tuple[float, float]:
        """Exact reward cost + carbon weights per Watt for electricity and natural gas."""
        h_idx = int(hour_f) % 24
        p_e = float(WEEKDAY_ELEC_CENTS[h_idx] if is_weekday else WEEKEND_ELEC_CENTS[h_idx])
        c_e = float(ELEC_CARBON_KG_MWH[h_idx])
        max_cost = ELEC_SCALE_PER_AHU * p_e + GAS_SCALE_PER_AHU * GAS_EQUIV_CENTS_KWH
        max_carb = ELEC_SCALE_PER_AHU * c_e + GAS_SCALE_PER_AHU * GAS_CARBON_KG_MWH
        w_elec = (0.2 * p_e / max_cost + 0.2 * c_e / max_carb) / self._k_ahus
        w_gas = (0.2 * GAS_EQUIV_CENTS_KWH / max_cost + 0.2 * GAS_CARBON_KG_MWH / max_carb) / self._k_ahus
        return w_elec, w_gas

    def _build_ahu_search_grids(self) -> None:
        """Build fast, airflow-balanced (P_static, T_sup_cmd) grids."""
        self._p_vals = np.array(
            [200.0, 270.0, 380.0, 600.0, 1000.0, 1600.0, 2000.0],
            dtype=np.float64,
        )
        self._t_cmd_base = np.array(
            [self.sup_air_min, 287.5, 290.5, 294.0, self.sup_air_max],
            dtype=np.float64,
        )
        self._p_vals = np.clip(self._p_vals, max(MIN_STATIC_PRESSURE_PA, self.static_p_min), self.static_p_max)
        self._t_cmd_base = np.clip(self._t_cmd_base, self.sup_air_min, self.sup_air_max)

    @staticmethod
    def _to_kelvin(val: float, mean: float, std: float) -> float:
        if not math.isfinite(val):
            return mean
        if val > 150.0:
            return val
        return val * std + mean

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        hour_f = 12.0
        day_i = 0
        if self.hod_sin_idx is not None and self.hod_cos_idx is not None:
            ang = math.atan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * math.pi
            hour_f = (24.0 * ang / (2.0 * math.pi)) % 24.0
        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            ang = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * math.pi
            day_i = int(round(7.0 * ang / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _read_custom_zone_bands(
        self, obs: np.ndarray, default_lo: float, default_hi: float, comfort_end: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self.num_zones, default_lo, dtype=np.float64)
        hi = np.full(self.num_zones, default_hi, dtype=np.float64)
        if not comfort_end:
            return lo, hi
        for i in range(self.num_zones):
            l_idx = self._z_heat_sp[i]
            h_idx = self._z_cool_sp[i]
            if l_idx is not None and h_idx is not None:
                lv = float(obs[l_idx])
                hv = float(obs[h_idx])
                if math.isfinite(lv) and math.isfinite(hv) and 250.0 < lv < hv < 330.0:
                    is_std_comfort = abs(lv - self.comfort_window[0]) < 1e-3 and abs(hv - self.comfort_window[1]) < 1e-3
                    is_std_eco = abs(lv - self.eco_window[0]) < 1e-3 and abs(hv - self.eco_window[1]) < 1e-3
                    if (not is_std_comfort) and (not is_std_eco):
                        lo[i] = lv
                        hi[i] = hv
        return lo, hi

    def _update_occupancy_state(
        self, obs: np.ndarray, day_i: int, comfort_now: bool
    ) -> bool:
        """Scale-invariant occupancy & US-holiday tracker (self-correcting)."""
        if day_i != self.last_day_idx:
            self.last_day_idx = day_i
            self.workday_zero_occ_steps = 0
            self.workday_seen_occ = False

        if self.num_occ_idx is None:
            return comfort_now

        occ_raw = float(obs[self.num_occ_idx])
        if not math.isfinite(occ_raw):
            return comfort_now

        if occ_raw < self.min_occ_obs:
            self.min_occ_obs = occ_raw
        if occ_raw > self.max_occ_obs:
            self.max_occ_obs = occ_raw

        if not comfort_now:
            self.seen_noncomfort = True
            if occ_raw < self.zero_occ_ref:
                self.zero_occ_ref = occ_raw

        # Any observed non-comfort reading anchors exact 0-occupant sensor value immediately
        if self.seen_noncomfort or (self.max_occ_obs > self.min_occ_obs + 1e-4):
            zero_floor = min(self.min_occ_obs, self.zero_occ_ref)
            has_people = occ_raw > (zero_floor + 1e-4)
        else:
            has_people = comfort_now

        if comfort_now:
            if has_people:
                self.workday_seen_occ = True
                self.workday_zero_occ_steps = 0
            else:
                self.workday_zero_occ_steps += 1
        return has_people

    # Implicit 2R2C Physics & Lag-Aligned Observer
    def _implicit_coeffs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cm_dt = self.c_mass / DT_SEC
        denom_m = cm_dt + self.g_am
        g_m_eff = (cm_dt * self.g_am) / denom_m
        gamma_m = self.g_am / denom_m
        k_base = (self.c_air / DT_SEC) + g_m_eff + self.u_ext
        return g_m_eff, gamma_m, k_base

    def _step_2state_implicit(
        self,
        ta: np.ndarray,
        tm: np.ndarray,
        oat: float,
        q_int: np.ndarray,
        g_air: np.ndarray,
        t_sup: np.ndarray,
        q_rh: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        numer = (
            ca_dt * ta
            + g_m_eff * tm
            + self.u_ext * oat
            + q_int
            + self.q_bias
            + q_rh
            + g_air * t_sup
        )
        ta_next = numer / (k_base + g_air)
        tm_next = (1.0 - gamma_m) * tm + gamma_m * ta_next
        return ta_next, tm_next

    def _observer_step(self, t_meas: np.ndarray) -> None:
        """
        Two-stage exact lag-compensated observer:
        - Step 0: obs_0 = T(init). Initialize X_0 = (t_meas, t_meas).
        - Step 1: obs_1 still = T(init). Re-anchor X_0 = (t_meas, t_meas), propagate X_0 -> X_1 using action_0.
        - Step k>=2: obs_k = T(X_{k-1}). Kalman + ID update X_{k-2} -> X_{k-1} using action_{k-2},
          then propagate X_{k-1} -> X_k forward 1 step using action_{k-1}!
        """
        if self.step_count == 0 or self.hist_km1 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            self.t_air_est = t_meas.copy()
            self.t_mass_est = t_meas.copy()
            return

        if self.step_count == 1 or self.hist_km2 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            h1 = self.hist_km1
            ta_now, tm_now = self._step_2state_implicit(
                ta=self.x_lag_air,
                tm=self.x_lag_mass,
                oat=h1["oat"],
                q_int=h1["q_int"],
                g_air=h1["g_air"],
                t_sup=h1["t_sup"],
                q_rh=h1["q_rh"],
            )
            self.t_air_est = ta_now
            self.t_mass_est = tm_now
            return

        # Stage 1: Fuse obs_k = T(X_{k-1}) with prediction from X_{k-2} using hist_km2 (= action_{k-2})
        h2 = self.hist_km2
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        g2 = h2["g_air"]
        k_tot = k_base + g2

        x_prev_air = self.x_lag_air.copy()
        x_prev_mass = self.x_lag_mass.copy()
        ta_pred, tm_pred = self._step_2state_implicit(
            ta=x_prev_air,
            tm=x_prev_mass,
            oat=h2["oat"],
            q_int=h2["q_int"],
            g_air=g2,
            t_sup=h2["t_sup"],
            q_rh=h2["q_rh"],
        )

        innov = np.clip(t_meas - ta_pred, -6.0, 6.0)
        self.err_ema = 0.88 * self.err_ema + 0.12 * np.abs(innov)

        a11 = ca_dt / k_tot
        a12 = g_m_eff / k_tot
        a21 = gamma_m * a11
        a22 = (1.0 - gamma_m) + gamma_m * a12

        p00 = self.kalman_P[:, 0, 0]
        p01 = self.kalman_P[:, 0, 1]
        p11 = self.kalman_P[:, 1, 1]

        ap00 = a11 * p00 + a12 * p01
        ap01 = a11 * p01 + a12 * p11
        ap10 = a21 * p00 + a22 * p01
        ap11 = a21 * p01 + a22 * p11

        pp00 = ap00 * a11 + ap01 * a12 + self.kf_q_air
        pp01 = ap00 * a21 + ap01 * a22
        pp11 = ap10 * a21 + ap11 * a22 + self.kf_q_mass

        s_inv = 1.0 / (pp00 + self.kf_r_meas)
        k0 = pp00 * s_inv
        k1 = pp01 * s_inv

        self.x_lag_air = ta_pred + k0 * innov
        self.x_lag_mass = tm_pred + k1 * innov

        self.kalman_P[:, 0, 0] = np.maximum(1e-5, (1.0 - k0) * pp00)
        self.kalman_P[:, 0, 1] = (1.0 - k0) * pp01
        self.kalman_P[:, 1, 0] = self.kalman_P[:, 0, 1]
        self.kalman_P[:, 1, 1] = np.maximum(1e-4, pp11 - k1 * pp01)

        # Stage 1b: Phase-aligned System Identification on (X_{k-2}, action_{k-2}) -> t_meas
        in_steady = np.abs(innov) < 2.0
        dq_bias = np.where(in_steady, 0.14 * k_tot * innov, 0.0)
        self.q_bias = np.clip(self.q_bias * 0.996 + dq_bias, -self.q_bias_limit, self.q_bias_limit)

        dt_step = t_meas - x_prev_air
        mask_c = (np.abs(dt_step) > 0.30) & ((g2 > 40.0) | (np.abs(h2["q_rh"]) > 600.0)) & (np.abs(x_prev_mass - ta_pred) < 5.0)
        if np.any(mask_c):
            grad_c = (x_prev_air[mask_c] - ta_pred[mask_c]) / (k_tot[mask_c] * DT_SEC)
            g_norm = grad_c * self.c_air[mask_c]
            step_rel = 0.08 * innov[mask_c] * g_norm / (g_norm * g_norm + 0.015)
            step_rel = np.clip(step_rel, -0.08, 0.08)
            self.c_air[mask_c] = np.clip(
                self.c_air[mask_c] * (1.0 + step_rel),
                self.c_air_min[mask_c],
                self.c_air_max[mask_c],
            )

        # Online air-to-wall conductance (g_am) identification during thermal transients
        dt_m = x_prev_mass - ta_pred
        mask_gam = (np.abs(dt_m) > 1.5) & (np.abs(innov) < 3.5)
        if np.any(mask_gam):
            cm_dt_g = self.c_mass[mask_gam] / DT_SEC
            dg_dgam = (cm_dt_g / (cm_dt_g + self.g_am[mask_gam])) ** 2
            grad_gam = dt_m[mask_gam] * dg_dgam / k_tot[mask_gam]
            gn_gam = grad_gam * self.g_am[mask_gam]
            step_gam = np.clip(0.08 * innov[mask_gam] * gn_gam / (gn_gam * gn_gam + 0.02), -0.08, 0.08)
            self.g_am[mask_gam] = np.clip(
                self.g_am[mask_gam] * (1.0 + step_gam),
                self.g_am_min[mask_gam],
                self.g_am_max[mask_gam],
            )

        dt_ext = h2["oat"] - ta_pred
        mask_u = np.abs(dt_ext) > 3.0
        if np.any(mask_u):
            grad_u = dt_ext[mask_u] / k_tot[mask_u]
            step_u = 0.08 * innov[mask_u] * grad_u / (grad_u * grad_u + 1e-4)
            step_u = np.clip(step_u, -0.15 * self.u_ext[mask_u], 0.15 * self.u_ext[mask_u])
            self.u_ext[mask_u] = np.clip(
                self.u_ext[mask_u] + step_u,
                self.u_ext_min[mask_u],
                self.u_ext_max[mask_u],
            )

        mask_m = (np.abs(dt_m) > 2.0) & (g2 < 120.0) & in_steady
        if np.any(mask_m):
            # d(Ta_pred)/d(C_mass) > 0 when Tm > Ta (larger C_mass holds Tm warmer)
            cm_dt_m = self.c_mass[mask_m] / DT_SEC
            denom_m = cm_dt_m + self.g_am[mask_m]
            dg_dcm = (self.g_am[mask_m] ** 2) / (denom_m ** 2 * DT_SEC)
            # Ta = (... + g_m*Tm)/(... + g_m), sign of gradient via (Tm - Ta)
            grad_cm = (x_prev_mass[mask_m] - ta_pred[mask_m]) * dg_dcm / k_tot[mask_m]
            gm_norm = grad_cm * self.c_mass[mask_m]
            step_cm = np.clip(0.03 * innov[mask_m] * gm_norm / (gm_norm * gm_norm + 0.02), -0.04, 0.04)
            self.c_mass[mask_m] = np.clip(
                self.c_mass[mask_m] * (1.0 + step_cm),
                self.c_mass_min[mask_m],
                self.c_mass_max[mask_m],
            )

        # Stage 2: Propagate filtered X_{k-1} -> true current state X_k via known action_{k-1}
        h1 = self.hist_km1
        ta_now, tm_now = self._step_2state_implicit(
            ta=self.x_lag_air,
            tm=self.x_lag_mass,
            oat=h1["oat"],
            q_int=h1["q_int"],
            g_air=h1["g_air"],
            t_sup=h1["t_sup"],
            q_rh=h1["q_rh"],
        )
        self.t_air_est = ta_now
        self.t_mass_est = tm_now

    def _simulate_pre_endpoint(
        self,
        ta0: np.ndarray,
        tm0: np.ndarray,
        oat_k: float,
        tw0: float,
        total_steps: int,
        wait_steps: int,
        heat_mask: np.ndarray,
        cool_mask: np.ndarray,
    ) -> np.ndarray:
        """Coupled 2R2C rollout from now until 06:00: coast `wait_steps`, then max feasible HVAC."""
        ta = ta0.copy()
        tm = tm0.copy()
        tw = tw0
        q_int_off = self.zone_area * 2.0

        # Per-AHU realistic full ramp capacity (short late ramp minimizes pre-06:00 wall soak & OAT loss)
        f_zone_h = np.zeros(self.num_zones, dtype=np.float64)
        f_zone_c = np.zeros(self.num_zones, dtype=np.float64)
        for ctrl in self.ahu_controllers:
            zi = ctrl["zone_indices"]
            nh = max(1, int(np.sum(heat_mask[zi])))
            nc = max(1, int(np.sum(cool_mask[zi])))
            f_zone_h[zi] = min(1.45, 0.85 * AHU_MAX_FLOW / nh)
            f_zone_c[zi] = min(1.45, 0.85 * AHU_MAX_FLOW / nc)

        g_zone_h = AIR_RHO_CP * f_zone_h
        g_zone_c = AIR_RHO_CP * f_zone_c

        for s in range(total_steps):
            if s < wait_steps:
                ta, tm = self._step_2state_implicit(
                    ta, tm, oat_k, q_int_off,
                    np.zeros(self.num_zones), ta, np.zeros(self.num_zones)
                )
            else:
                g_m_eff, gamma_m, k_base = self._implicit_coeffs()
                ca_dt = self.c_air / DT_SEC
                # Supply air mixed cap for heating, minimum/economizer for cooling
                t_mix_h = MAX_RECIRCULATION * ta + (1.0 - MAX_RECIRCULATION) * oat_k
                t_sup_h = np.minimum(self.sup_air_max, t_mix_h)
                t_sup_c = np.full(self.num_zones, self.sup_air_min, dtype=np.float64)

                # Coil max heat limited by 308.15 K discharge cap AND tank water flow
                n_heat_z = max(1, int(np.sum(heat_mask)))
                # Boiler holds/ramps at +2.5 K/step toward water_max once burner runs
                tw_step = min(self.water_max, max(tw, min(self.water_max, tw + (s + 1) * BOILER_HEAT_RATE_K_PER_STEP)))
                q_hyd = HYDRAULIC_CAP_COEFF * 0.95 * np.maximum(0.0, tw_step - t_sup_h)
                # Optimal g_air <= q_hyd / (308.15 - t_sup_h) so discharge hits 35 C without blowing excess cold air
                g_h_eff = np.where(
                    heat_mask,
                    np.minimum(g_zone_h, np.maximum(150.0, q_hyd / np.maximum(2.0, VAV_MAX_DISCHARGE_K - t_sup_h))),
                    0.0,
                )
                q_rh_max = np.where(
                    heat_mask,
                    np.minimum(q_hyd, g_h_eff * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_h)),
                    0.0,
                )
                g_step = np.where(heat_mask, g_h_eff, np.where(cool_mask, g_zone_c, 0.0))
                t_sup_step = np.where(heat_mask, t_sup_h, np.where(cool_mask, t_sup_c, ta))
                q_rh_step = np.where(heat_mask, q_rh_max, 0.0)
                if n_heat_z > 0:
                    tw = tw_step

                ta, tm = self._step_2state_implicit(ta, tm, oat_k, q_int_off, g_step, t_sup_step, q_rh_step)
        return ta

    def _compute_step_context(
        self,
        obs: np.ndarray,
        oat_k: float,
        water_temp_now: float,
        hour_f: float,
        day_i: int,
        comfort_now: bool,
        comfort_soon: bool,
        has_people: bool,
    ) -> dict[str, Any]:
        dt_h = DT_SEC / 3600.0
        step_tol = dt_h + 1e-4
        h_end = (hour_f + dt_h) % 24.0
        d_end = (day_i + (1 if hour_f + dt_h >= 24.0 else 0)) % 7
        is_weekday_now = day_i < 5
        is_weekday_end = d_end < 5

        near_morning_edge = (self.morning_start_hour - step_tol) <= hour_f < self.morning_start_hour
        near_evening_edge = (self.evening_start_hour - step_tol) <= hour_f < self.evening_start_hour

        if near_morning_edge:
            comfort_end = comfort_soon if self.comfort_soon_idx is not None else is_weekday_end
        elif near_evening_edge:
            comfort_end = False
        elif self.comfort_now_idx is not None:
            comfort_end = comfort_now
        else:
            comfort_end = is_weekday_end and (self.morning_start_hour <= h_end < self.evening_start_hour)

        empty_holiday = (
            comfort_now
            and (not self.workday_seen_occ)
            and (self.workday_zero_occ_steps >= int(_TUNE["hol_steps"]))
            and (hour_f >= self.morning_start_hour + 0.35)
        )
        seen_occ_ever = self.seen_noncomfort or (self.max_occ_obs > self.min_occ_obs + 1e-4)
        early_departed = (
            comfort_now
            and seen_occ_ever
            and self.workday_seen_occ
            and (not has_people)
            and (hour_f >= 13.0)
        )

        mins_to_morning = (self.morning_start_hour - hour_f) * 60.0
        if mins_to_morning < 0.0 and mins_to_morning > -60.0:
            mins_to_morning = 0.0
        in_pre_morning_window = (
            (not comfort_end)
            and is_weekday_now
            and (0.0 < mins_to_morning <= _TUNE["pre_win"])
            and ((self.comfort_soon_idx is None) or (mins_to_morning > 60.0) or comfort_soon)
        )

        def_lo, def_hi = self.comfort_window if comfort_end else self.eco_window
        band_lo, band_hi = self._read_custom_zone_bands(obs, def_lo, def_hi, comfort_end)

        if (not comfort_end and not in_pre_morning_window) or empty_holiday or early_departed:
            return {
                "mode": "IDLE",
                "comfort_end": False,
                "band_lo": band_lo,
                "band_hi": band_hi,
                "occ_weight": np.zeros(self.num_zones, dtype=np.float64),
                "target_lo": band_lo,
                "target_hi": band_hi,
                "need_boiler_prewarm": False,
                "prewarm_water_sp": self.water_min,
                "rem_occ_steps": 0,
                "horizon_steps": 1,
                "oat_k": oat_k,
            }

        if in_pre_morning_window:
            steps_to_6am = max(1, int(math.ceil(mins_to_morning / 5.0)))
            c_lo, c_hi = self.comfort_window
            pre_margin = np.clip(0.10 + 0.60 * self.err_ema, 0.10, 0.30)

            # Check zero-HVAC coast to 06:00
            ta_coast = self._simulate_pre_endpoint(
                self.t_air_est, self.t_mass_est, oat_k, water_temp_now,
                steps_to_6am, steps_to_6am,
                np.zeros(self.num_zones, dtype=bool),
                np.zeros(self.num_zones, dtype=bool),
            )
            heat_mask = ta_coast < (c_lo + pre_margin)
            cool_mask = ta_coast > (c_hi - pre_margin)

            need_heat = bool(np.any(heat_mask))
            max_h_def = float(np.max(np.maximum(0.0, (c_lo + pre_margin) - ta_coast)))
            target_tw_6am = float(np.clip(325.0 + 3.2 * max_h_def, self.water_min, self.water_max))
            steps_boiler_warm = max(0.0, (target_tw_6am - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP)

            # Decoupled AHU pre-conditioning: keep AHUs OFF until late tight window (pre_win_h / pre_win_c)
            # while boiler tank pre-warms independently at zero airflow so heat isn't lost to cold walls/OAT!
            allow_h_ahu = mins_to_morning <= float(_TUNE["pre_win_h"])
            allow_c_ahu = mins_to_morning <= float(_TUNE["pre_win_c"])
            miss_h = np.zeros(self.num_zones, dtype=bool)
            miss_c = np.zeros(self.num_zones, dtype=bool)
            if (need_heat and allow_h_ahu) or (bool(np.any(cool_mask)) and allow_c_ahu):
                if steps_to_6am <= 1:
                    miss_h = heat_mask & allow_h_ahu
                    miss_c = cool_mask & allow_c_ahu
                else:
                    ta_wait1 = self._simulate_pre_endpoint(
                        self.t_air_est, self.t_mass_est, oat_k, water_temp_now,
                        steps_to_6am, 1, heat_mask, cool_mask,
                    )
                    if allow_h_ahu:
                        miss_h = heat_mask & (ta_wait1 < (c_lo + pre_margin + 0.08))
                        if steps_to_6am == 2:
                            miss_h = miss_h | (heat_mask & ((c_lo + pre_margin - self.t_air_est) > 0.70))
                    if allow_c_ahu:
                        miss_c = cool_mask & (ta_wait1 > (c_hi - pre_margin - 0.08))
                        if steps_to_6am == 2:
                            miss_c = miss_c | (cool_mask & ((self.t_air_est - (c_hi - pre_margin)) > 0.70))

            active_pre = miss_h | miss_c
            must_start_now = bool(np.any(active_pre))

            need_boiler_prewarm = need_heat and (
                must_start_now or (steps_to_6am <= int(math.ceil(steps_boiler_warm)) + 2)
            )

            if not must_start_now:
                # Free pre-dawn economizer night flush: if slab is warm and dawn OAT is cool,
                # pre-cool building mass with ZERO chiller (100% outdoor air, P=200 Pa) to save afternoon peak AC!
                mean_tm = float(np.mean(self.t_mass_est))
                do_night_flush = (
                    (not need_heat)
                    and (mins_to_morning <= 75.0)
                    and (oat_k < c_lo + 0.5)
                    and (mean_tm > c_lo + 1.8)
                    and (oat_k < mean_tm - 2.5)
                    and bool(np.any(self.t_air_est > c_lo + 0.9))
                )
                return {
                    "mode": "NIGHT_FLUSH" if do_night_flush else "PRE_WAIT",
                    "comfort_end": False,
                    "band_lo": band_lo,
                    "band_hi": band_hi,
                    "occ_weight": np.zeros(self.num_zones, dtype=np.float64),
                    "target_lo": np.full(self.num_zones, c_lo + 0.65, dtype=np.float64) if do_night_flush else band_lo,
                    "target_hi": band_hi,
                    "need_boiler_prewarm": need_boiler_prewarm,
                    "prewarm_water_sp": target_tw_6am if need_boiler_prewarm else self.water_min,
                    "rem_occ_steps": 0,
                    "horizon_steps": 1,
                    "oat_k": oat_k,
                }

            # Smooth late ramp arriving cleanly at [c_lo + pre_margin, c_hi - pre_margin] by 06:00
            frac = min(1.0, 1.0 / max(1, steps_to_6am))
            goal_lo = c_lo + pre_margin + 0.08
            goal_hi = c_hi - pre_margin - 0.08
            t_lo = self.t_air_est + frac * np.maximum(0.0, goal_lo - self.t_air_est)
            t_hi = self.t_air_est - frac * np.maximum(0.0, self.t_air_est - goal_hi)

            # ONLY activate zones that truly must start now (prevents waking all zones for 1 cold corner!)
            base_w = 0.6 / max(1, self.num_zones)
            w_scale = 2.2 if steps_to_6am <= 2 else 1.4
            occ_w = np.where(active_pre, base_w * w_scale, 0.0)

            return {
                "mode": "PRE_ACTIVE",
                "comfort_end": False,
                "band_lo": np.where(miss_h, t_lo, band_lo),
                "band_hi": np.where(miss_c, t_hi, band_hi),
                "occ_weight": occ_w,
                "target_lo": np.where(miss_h, t_lo, band_lo),
                "target_hi": np.where(miss_c, t_hi, band_hi),
                "need_boiler_prewarm": need_boiler_prewarm,
                "prewarm_water_sp": target_tw_6am if need_boiler_prewarm else self.water_min,
                "rem_occ_steps": steps_to_6am,
                "horizon_steps": min(3, steps_to_6am),
                "oat_k": oat_k,
            }

        # Occupied COMFORT period
        mins_to_evening = max(0.0, (self.evening_start_hour - (hour_f + dt_h)) * 60.0)
        rem_occ_steps = max(1, int(math.floor(mins_to_evening / 5.0)) + 1)

        margin = np.clip(0.05 + 0.55 * self.err_ema, _TUNE["margin_min"], _TUNE["margin_max"])
        if rem_occ_steps <= 2:
            margin = np.minimum(margin, 0.03)

        target_lo = band_lo + margin
        target_hi = band_hi - margin

        w_occ = 0.6 / max(1, self.num_zones)
        occ_weight = np.full(self.num_zones, w_occ, dtype=np.float64)

        return {
            "mode": "COMFORT",
            "comfort_end": True,
            "band_lo": band_lo,
            "band_hi": band_hi,
            "occ_weight": occ_weight,
            "target_lo": target_lo,
            "target_hi": target_hi,
            "need_boiler_prewarm": False,
            "prewarm_water_sp": self.water_min,
            "rem_occ_steps": rem_occ_steps,
            "horizon_steps": min(int(_TUNE["horizon"]), rem_occ_steps),
            "oat_k": oat_k,
        }

    @staticmethod
    def _comfort_regret(temp: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        dev = np.maximum(0.0, np.maximum(lo - temp, temp - hi))
        lin = dev / 5.0
        quad = 1.0 + ((dev - 5.0) / 5.0) ** 2
        return np.where(dev <= 5.0, lin, quad)

    def _rollout_future_closed_loop(
        self,
        ta_start: np.ndarray,
        tm_start: np.ndarray,
        n_roll: int,
        oat_k: float,
        water_temp_now: float,
        t_ret_est: float,
        ca_dt: np.ndarray,
        cm_dt_z: np.ndarray,
        tm_ref_z: np.ndarray,
        g_m_eff_z: np.ndarray,
        gamma_m_z: np.ndarray,
        k_base_z: np.ndarray,
        u_ext_z: np.ndarray,
        q_int_z: np.ndarray,
        q_bias_z: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
        ow: np.ndarray,
        w_elec: float,
        w_gas: float,
        rem_occ_steps: int,
        is_comfort: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorized H-step closed-loop rollout over M candidates (shape (M, Z)).
        Returns (future_cost (M,), future_peak_t_w (M,)).
        """
        m_cnt = ta_start.shape[0]
        if n_roll <= 0:
            return np.zeros(m_cnt, dtype=np.float64), np.full(m_cnt, self.water_min, dtype=np.float64)

        ta = ta_start.copy()
        tm = tm_start.copy()
        env_const = (u_ext_z * oat_k + q_int_z + q_bias_z)[None, :]
        total_fut = np.zeros(m_cnt, dtype=np.float64)
        tw_peak = np.full(m_cnt, self.water_min, dtype=np.float64)

        # Representative best future supply air temp & boiler water temp
        t_mix_cap_f = MAX_RECIRCULATION * t_ret_est + (1.0 - MAX_RECIRCULATION) * oat_k
        # If cooling useful & economizer helps -> free outdoor air; else min recirc 0.70
        can_econ_f = (t_ret_est - oat_k) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
        t_sup_cool_f = max(self.sup_air_min, min(t_mix_cap_f, 286.0))
        r_cool_f = (
            np.clip((t_sup_cool_f - oat_k) / max(t_ret_est - oat_k, 1e-6), 0.0, MAX_RECIRCULATION)
            if (can_econ_f and t_sup_cool_f < t_mix_cap_f)
            else MAX_RECIRCULATION
        )
        t_mix_cool_f = r_cool_f * t_ret_est + (1.0 - r_cool_f) * oat_k
        t_sup_heat_f = min(self.sup_air_max, t_mix_cap_f)

        t_w_f = float(np.clip(water_temp_now, self.water_min, self.water_max))

        # Max per-zone capacity per AHU (approx balanced under AHU_MAX_FLOW)
        n_z = max(1, ta.shape[1])
        f_zone_cap = min(VAV_MAX_FLOW, AHU_MAX_FLOW / max(1.0, 0.45 * n_z))
        g_zone_cap = AIR_RHO_CP * f_zone_cap
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)

        for _step in range(n_roll):
            q_hyd_f = HYDRAULIC_CAP_COEFF * max(0.0, t_w_f - t_sup_heat_f)
            ta_f = (ca_dt[None, :] * ta + g_m_eff_z[None, :] * tm + env_const) / k_base_z[None, :]
            need_h = ta_f < t_lo[None, :]
            need_c = ta_f > t_hi[None, :]

            # Steady vs OFF: if no zone exits band on coast, future step coasts at 0 energy!
            any_act = np.any(need_h | need_c, axis=1, keepdims=True)  # (M, 1)

            # Cooling airflow requirement
            g_c = np.where(
                need_c & (t_sup_cool_f < t_hi[None, :] - 0.1),
                k_base_z[None, :] * (ta_f - t_hi[None, :]) / np.maximum(0.15, t_hi[None, :] - t_sup_cool_f),
                0.0,
            )
            # Heating coil requirement
            q_h_def = np.maximum(0.0, k_base_z[None, :] * (t_lo[None, :] - ta_f))
            free_h = need_h & (t_sup_heat_f > t_lo[None, :] + 0.15)
            g_h_free = np.where(
                free_h,
                q_h_def / np.maximum(0.15, t_sup_heat_f - t_lo[None, :]),
                0.0,
            )
            g_h_coil = np.where(
                need_h & (~free_h),
                q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo[None, :]),
                0.0,
            )
            # Cap heating airflow to coil hydraulic efficiency limit
            g_h_cap = np.maximum(60.0, q_hyd_f / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_heat_f))
            g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

            # Realistic idle 10% damper floor at the pressure needed by active zones on this AHU
            g_act_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
            f_max_active = np.max(g_act_raw / AIR_RHO_CP, axis=1, keepdims=True)
            f_min_step = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_active))
            g_req = np.where(any_act, np.maximum(AIR_RHO_CP * f_min_step, g_act_raw), 0.0)
            f_req = g_req / AIR_RHO_CP
            f_sum = np.sum(f_req, axis=1, keepdims=True)
            scale_ahu = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
            f_act = f_req * scale_ahu
            g_act = AIR_RHO_CP * f_act
            f_ahu = np.sum(f_act, axis=1)

            # Choose future T_sup & r per candidate depending on whether cooling dominates
            dom_cool = np.sum(need_c, axis=1, keepdims=True) > np.sum(need_h, axis=1, keepdims=True)
            t_sup_row = np.where(dom_cool, t_sup_cool_f, t_sup_heat_f)
            r_row = np.where(dom_cool[:, 0], r_cool_f, MAX_RECIRCULATION)
            t_mix_row = np.where(dom_cool[:, 0], t_mix_cool_f, t_mix_cap_f)

            # Reheat coil demand (including tempering cold idle zones)
            n_cur = ca_dt[None, :] * ta + g_m_eff_z[None, :] * tm + env_const
            q_rh_need = np.where(
                any_act & (g_act * t_sup_row + n_cur < (k_base_z[None, :] + g_act) * t_lo[None, :]),
                np.maximum(0.0, (k_base_z[None, :] + g_act) * t_lo[None, :] - n_cur - g_act * t_sup_row),
                0.0,
            )
            q_hyd_row = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f - t_sup_row)
            q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_row), q_hyd_row)
            q_rh = np.clip(q_rh_need, 0.0, q_rh_cap)

            ta_next = (n_cur + q_rh + g_act * t_sup_row) / (k_base_z[None, :] + g_act)
            tm_next = (1.0 - gamma_m_z[None, :]) * tm + gamma_m_z[None, :] * ta_next

            # Estimate effective static pressure for future step fan cost
            max_z_f = np.max(f_act, axis=1)
            p_f = np.clip(MAX_STATIC_PRESSURE_PA * (max_z_f / VAV_MAX_FLOW) ** 2, MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
            p_fan = f_ahu * p_f * (2.0 - r_row) / FAN_EFFICIENCY
            p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_row - t_sup_row[:, 0]) / COOLING_COP
            q_gas = np.sum(q_rh, axis=1)

            reg_k = np.sum(ow[None, :] * self._comfort_regret(ta_next, lo[None, :], hi[None, :]), axis=1)
            eng_k = w_elec * (p_fan + p_chill) + w_gas * q_gas
            total_fut += reg_k + eng_k

            # Track boiler temperature needed over next 2 steps
            if _step < 2:
                tw_k = np.max(t_sup_row + q_rh / np.maximum(HYDRAULIC_CAP_COEFF * 0.90, 1.0), axis=1)
                tw_peak = np.maximum(tw_peak, np.where(np.sum(q_rh, axis=1) > 20.0, tw_k, self.water_min))

            ta = ta_next
            tm = tm_next
            t_w_f = min(self.water_max, t_w_f + BOILER_HEAT_RATE_K_PER_STEP)

        # Conservative terminal thermal-storage valuation (both fast air + shallow wall mass)
        # Eliminates finite-horizon end-effect bias against drift-matched AHU pulse duty-cycling.
        if is_comfort and rem_occ_steps > n_roll + 2:
            ta_drift_end = (ca_dt[None, :] * ta + g_m_eff_z[None, :] * tm + env_const) / k_base_z[None, :] - ta
            band_span = np.maximum(0.0, t_hi[None, :] - t_lo[None, :])
            bank_h = np.where(ta_drift_end < -0.005, np.clip(ta - t_lo[None, :], 0.0, band_span), 0.0)
            bank_c = np.where(ta_drift_end > 0.005, np.clip(t_hi[None, :] - ta, 0.0, band_span), 0.0)
            # Differential wall-mass storage vs common OFF baseline tm_ref_z (strictly bounded <0.75 of direct cost)
            day_ret = min(1.0, float(rem_occ_steps - n_roll) / 36.0)
            bank_tm_h = np.where(ta_drift_end < -0.005, np.clip(tm - tm_ref_z[None, :], 0.0, 2.5), 0.0)
            bank_tm_c = np.where(ta_drift_end > 0.005, np.clip(tm_ref_z[None, :] - tm, 0.0, 2.5), 0.0)
            cool_free = can_econ_f and (t_mix_cool_f <= t_sup_cool_f + 0.15)
            c_unit = (0.15 if cool_free else 0.78) * (w_elec / COOLING_COP)
            val_bank = (
                0.78 * w_gas * np.sum(ca_dt[None, :] * bank_h + 0.55 * day_ret * cm_dt_z[None, :] * bank_tm_h, axis=1)
                + c_unit * np.sum(ca_dt[None, :] * bank_c + 0.55 * day_ret * cm_dt_z[None, :] * bank_tm_c, axis=1)
            )
            total_fut -= val_bank

        # Residual Bellman tail penalty if trajectory still hasn't reached [lo, hi] after H steps
        if is_comfort and rem_occ_steps > n_roll:
            tail_steps = min(5.0, 0.40 * float(rem_occ_steps - n_roll))
            tail_reg = tail_steps * np.sum(ow[None, :] * self._comfort_regret(ta, lo[None, :], hi[None, :]), axis=1)
            total_fut += tail_reg

        return total_fut, tw_peak

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_now: float,
        ctx: dict[str, Any],
        w_elec: float,
        w_gas: float,
    ) -> dict[str, Any]:
        z_idx = ctrl["zone_indices"]
        a_idx = ctrl["ahu_idx"]
        n_z = len(z_idx)
        ta = self.t_air_est[z_idx]
        tm = self.t_mass_est[z_idx]

        # Flow-weighted return air temperature from actual previous zone airflows
        f_prev = self.prev_zone_f_act[z_idx]
        f_prev_sum = float(np.sum(f_prev))
        t_ret_init = float(np.sum(f_prev * ta) / f_prev_sum) if f_prev_sum > 1e-4 else float(np.mean(ta)) if n_z > 0 else 294.0

        if n_z == 0 or ctx["mode"] in ("IDLE", "PRE_WAIT"):
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": self.water_min,
            }

        if ctx["mode"] == "NIGHT_FLUSH":
            # Free zero-chiller 100% outdoor-air slab pre-cooling at minimum fan static pressure (200 Pa)
            t_floor = ctx["target_lo"][z_idx]
            warm_z = (ta > t_floor + 0.2) & (oat_k < ta - 1.5)
            if not np.any(warm_z):
                return {
                    "run": 0,
                    "recirc": MAX_RECIRCULATION,
                    "t_sup_cmd": self.sup_air_max,
                    "t_sup_actual": t_ret_init,
                    "p_static": MIN_STATIC_PRESSURE_PA,
                    "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                    "g_air": np.zeros(n_z, dtype=np.float64),
                    "f_act": np.zeros(n_z, dtype=np.float64),
                    "reheat_w": np.zeros(n_z, dtype=np.float64),
                    "t_ret": t_ret_init,
                    "tw_future_need": self.water_min,
                }
            p_nf = MIN_STATIC_PRESSURE_PA
            fmax_nf = VAV_MAX_FLOW * math.sqrt(p_nf / MAX_STATIC_PRESSURE_PA)
            ca_dt_nf = self.c_air[z_idx] / DT_SEC
            g_want = np.where(
                warm_z,
                ca_dt_nf * np.maximum(0.0, ta - t_floor) / np.maximum(1.5, ta - oat_k),
                0.0,
            )
            d_nf = np.clip((g_want / AIR_RHO_CP) / max(fmax_nf, 1e-4), VAV_MIN_DAMPER, 0.85)
            f_unr = d_nf * fmax_nf
            f_act_nf = f_unr * min(1.0, AHU_MAX_FLOW / max(float(np.sum(f_unr)), 1e-6))
            f_sum_nf = float(np.sum(f_act_nf))
            t_ret_nf = float(np.sum(f_act_nf * ta) / f_sum_nf) if f_sum_nf > 1e-6 else t_ret_init
            return {
                "run": 1,
                "recirc": 0.0,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": min(oat_k, self.sup_air_max),
                "p_static": p_nf,
                "dampers": d_nf,
                "g_air": AIR_RHO_CP * f_act_nf,
                "f_act": f_act_nf,
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_nf,
                "tw_future_need": self.water_min,
            }

        lo = ctx["band_lo"][z_idx]
        hi = ctx["band_hi"][z_idx]
        t_lo = ctx["target_lo"][z_idx]
        t_hi = ctx["target_hi"][z_idx]
        ow = ctx["occ_weight"][z_idx]
        comfort_end = ctx["comfort_end"]

        ca_dt = self.c_air[z_idx] / DT_SEC
        cm_dt_z = self.c_mass[z_idx] / DT_SEC
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_eff_z = g_m_eff[z_idx]
        gamma_m_z = gamma_m[z_idx]
        k_base_z = k_base[z_idx]
        u_ext_z = self.u_ext[z_idx]
        q_bias_z = self.q_bias[z_idx]

        gain_w_m2 = 10.0 if comfort_end else 2.0
        q_int_z = self.zone_area[z_idx] * gain_w_m2 + (100.0 if comfort_end else 0.0)

        n_z_vec = ca_dt * ta + g_m_eff_z * tm + u_ext_z * oat_k + q_int_z + q_bias_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free

        # Fast cut if all zones stay cleanly inside [t_lo, t_hi] now and next step
        n_z_1_off = ca_dt * ta_free + g_m_eff_z * tm_free + u_ext_z * oat_k + q_int_z + q_bias_z
        ta_free_1 = n_z_1_off / k_base_z
        if np.all((ta_free >= t_lo) & (ta_free <= t_hi)) and np.all((ta_free_1 >= t_lo) & (ta_free_1 <= t_hi)):
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": self.water_min,
            }

        h_roll = max(0, int(ctx["horizon_steps"]) - 1)

        # Evaluate OFF at step 0 using the EXACT same closed-loop future rollout
        off_regret_0 = float(np.sum(ow * self._comfort_regret(ta_free, lo, hi)))
        off_fut, off_tw_fut = self._rollout_future_closed_loop(
            ta_free[None, :], tm_free[None, :], h_roll, oat_k, water_temp_now, t_ret_init,
            ca_dt, cm_dt_z, tm_free, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z, q_int_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, w_elec, w_gas, ctx["rem_occ_steps"], comfort_end,
        )
        cost_off = off_regret_0 + float(off_fut[0])

        # --- Build (P, T_cmd, recirc, burst_mode) candidates for ON ---
        t_ret = float(np.clip(t_ret_init, float(np.min(ta)) - 0.5, float(np.max(ta)) + 0.5))
        t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_k

        need_cool = ta_free > t_hi
        need_heat = ta_free < t_lo
        any_cool = bool(np.any(need_cool))
        any_heat = bool(np.any(need_heat))

        # Select T_cmd & recirc candidates efficiently per thermal regime
        t_cands_list: list[tuple[float, float]] = []  # (t_cmd, r_val)
        if not any_cool:
            # Pure heating or mild coast: no chiller wanted, set t_cmd >= t_mix_cap & r = 0.70!
            t_no_chill = float(np.clip(max(self.sup_air_max, t_mix_cap + 0.5), self.sup_air_min, self.sup_air_max))
            t_cands_list.append((t_no_chill, MAX_RECIRCULATION))
            if t_mix_cap > self.sup_air_min + 0.5 and t_mix_cap < self.sup_air_max - 0.5:
                t_cands_list.append((t_mix_cap, MAX_RECIRCULATION))
        else:
            t_grid = list(self._t_cmd_base)
            if self.sup_air_min + 0.1 < t_mix_cap < self.sup_air_max - 0.1:
                t_grid.append(round(t_mix_cap, 2))
            if self.sup_air_min + 0.1 < oat_k < self.sup_air_max - 0.1 and t_ret > oat_k + 1.0:
                t_grid.append(round(oat_k, 2))
            t_grid_arr = np.unique(np.asarray(t_grid, dtype=np.float64))
            econ_adv = t_ret - oat_k
            for tc in t_grid_arr:
                t_cands_list.append((float(tc), MAX_RECIRCULATION))
                if econ_adv > 0.3 and tc < t_ret and tc < t_mix_cap:
                    r_id = float(np.clip((tc - oat_k) / max(econ_adv, 1e-6), 0.0, MAX_RECIRCULATION))
                    if abs(r_id - MAX_RECIRCULATION) > 0.03:
                        t_cands_list.append((float(tc), r_id))
                    if any_heat and r_id < MAX_RECIRCULATION - 0.08:
                        t_cands_list.append((float(tc), 0.5 * (r_id + MAX_RECIRCULATION)))

        pairs = np.asarray(t_cands_list, dtype=np.float64)  # (N_tc, 2)
        n_p = len(self._p_vals)
        n_tc = len(pairs)

        # Steady boundary-tracking MPC candidates (empirically beats forced pulse duty-cycling
        # on both energy and comfort while cutting candidate evaluations by 3x!)
        p_g = np.repeat(self._p_vals, n_tc)[:, None]  # (M, 1)
        t_cmd_g = np.tile(pairs[:, 0], n_p)[:, None]  # (M, 1)
        r_g = np.tile(pairs[:, 1], n_p)[:, None]      # (M, 1)

        fmax_g = VAV_MAX_FLOW * np.sqrt(p_g / MAX_STATIC_PRESSURE_PA)  # (M, 1)
        t_mix_g = r_g * t_ret + (1.0 - r_g) * oat_k
        t_sup_g = np.minimum(t_mix_g, t_cmd_g)

        # TRUE current water temperature (NOT water+2.5 or 330!)
        t_w_avail = float(np.clip(water_temp_now, self.water_min, self.water_max))
        q_hyd_cap_g = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_g)

        t_goal_cool = np.maximum(t_lo[None, :] + 0.04, t_hi[None, :] - 0.03)  # (1, Z)
        t_goal_heat = np.minimum(t_hi[None, :] - 0.04, t_lo[None, :] + 0.03)  # (1, Z)

        need_c_2d = need_cool[None, :]
        need_h_2d = need_heat[None, :]

        can_air_cool = t_sup_g < (t_goal_cool - 0.12)
        g_cool = np.where(
            need_c_2d & can_air_cool,
            k_base_z[None, :] * (ta_free[None, :] - t_goal_cool) / np.maximum(0.15, t_goal_cool - t_sup_g),
            0.0,
        )

        free_air_heat = need_h_2d & (t_sup_g > t_goal_heat + 0.12)
        g_free_heat = np.where(
            free_air_heat,
            k_base_z[None, :] * (t_goal_heat - ta_free[None, :]) / np.maximum(0.15, t_sup_g - t_goal_heat),
            0.0,
        )
        q_heat_deficit = np.maximum(0.0, k_base_z[None, :] * (t_goal_heat - ta_free[None, :]))
        g_heat_coil_raw = np.where(
            need_h_2d & (~free_air_heat),
            q_heat_deficit / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_goal_heat),
            0.0,
        )
        # Never blow excess cold supply air beyond hydraulic coil max (35 C saturation optimal)
        g_coil_hyd_cap = np.maximum(60.0, q_hyd_cap_g / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_g))
        g_heat_coil = np.minimum(g_heat_coil_raw, g_coil_hyd_cap)

        g_req = np.where(need_c_2d, g_cool, np.where(need_h_2d, np.maximum(g_free_heat, g_heat_coil), 0.0))
        f_req = g_req / AIR_RHO_CP
        dampers = np.clip(f_req / np.maximum(fmax_g, 1e-4), VAV_MIN_DAMPER, 1.0)

        f_unres = dampers * fmax_g
        f_sum = np.sum(f_unres, axis=1, keepdims=True)
        flow_ratio = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
        f_act = f_unres * flow_ratio
        f_ahu = np.sum(f_act, axis=1)
        g_act = AIR_RHO_CP * f_act

        # Heating & anti-overcool reheat demand
        q_rh_for_heat = np.where(
            need_h_2d & (~free_air_heat),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_goal_heat - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        t_next_no_rh = (n_z_vec[None, :] + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        t_temper_lim = lo[None, :] + 0.05
        q_rh_temper = np.where(
            (~need_h_2d) & (t_next_no_rh < t_temper_lim),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_temper_lim - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        q_rh_need = q_rh_for_heat + q_rh_temper
        q_dis_cap = g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_g)
        q_rh_cap = np.minimum(q_dis_cap, q_hyd_cap_g)
        q_rh = np.clip(q_rh_need, 0.0, q_rh_cap)

        ta_next = (n_z_vec[None, :] + q_rh + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        tm_next = (1.0 - gamma_m_z[None, :]) * tm[None, :] + gamma_m_z[None, :] * ta_next

        regret_0 = np.sum(ow[None, :] * self._comfort_regret(ta_next, lo[None, :], hi[None, :]), axis=1)

        p_fan_w = f_ahu * p_g[:, 0] * (2.0 - r_g[:, 0]) / FAN_EFFICIENCY
        q_cool_w = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_g[:, 0] - t_sup_g[:, 0])
        p_chiller_w = q_cool_w / COOLING_COP
        q_gas_w = np.sum(q_rh, axis=1)
        energy_0 = w_elec * (p_fan_w + p_chiller_w) + w_gas * q_gas_w

        # Multi-step closed-loop rollout from step 0 -> H
        fut_cost, fut_tw = self._rollout_future_closed_loop(
            ta_next, tm_next, h_roll, oat_k, water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z, q_int_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, w_elec, w_gas, ctx["rem_occ_steps"], comfort_end,
        )

        total_cost_m = regret_0 + energy_0 + fut_cost
        best_m = int(np.argmin(total_cost_m))
        cost_on = float(total_cost_m[best_m])

        switch_pen = 5e-5
        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_pen
        else:
            choose_on = cost_on + switch_pen < cost_off

        if not choose_on:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": float(off_tw_fut[0]),
            }

        f_best = f_act[best_m]
        f_best_sum = float(np.sum(f_best))
        t_ret_weighted = float(np.sum(f_best * ta) / f_best_sum) if f_best_sum > 1e-6 else t_ret_init

        return {
            "run": 1,
            "recirc": float(r_g[best_m, 0]),
            "t_sup_cmd": float(t_cmd_g[best_m, 0]),
            "t_sup_actual": float(t_sup_g[best_m, 0]),
            "p_static": float(p_g[best_m, 0]),
            "dampers": dampers[best_m].copy(),
            "g_air": g_act[best_m].copy(),
            "f_act": f_best.copy(),
            "reheat_w": q_rh[best_m].copy(),
            "t_ret": t_ret_weighted,
            "tw_future_need": float(fut_tw[best_m]),
        }

    def _solve_hot_water_system(
        self,
        zone_reheat_w: np.ndarray,
        zone_t_sup: np.ndarray,
        water_temp_now: float,
        tw_future_need: float,
        ctx: dict[str, Any],
    ) -> tuple[int, float, float, np.ndarray, np.ndarray]:
        valves = np.zeros(self.num_zones, dtype=np.float64)
        total_reheat = float(np.sum(zone_reheat_w))

        if total_reheat <= 20.0:
            if ctx["need_boiler_prewarm"]:
                sp = ctx["prewarm_water_sp"]
            elif ctx["mode"] == "COMFORT" and tw_future_need > self.water_min + 1.0 and ctx["rem_occ_steps"] > 4:
                # Hold/pre-charge boiler for imminent upcoming duty-cycled heating step!
                sp = min(self.water_max, max(self.water_min, tw_future_need))
            else:
                sp = self.water_min
            return 0, float(np.clip(sp, self.water_min, self.water_max)), 0.0, valves, np.zeros(self.num_zones)

        t_w_need_zones = zone_t_sup + zone_reheat_w / np.maximum(HYDRAULIC_CAP_COEFF * 0.94, 1.0)
        t_w_need = float(np.clip(np.max(t_w_need_zones), self.water_min, self.water_max))

        # Simulator VAV coils see water_temp_now (before step burner change)
        t_w_eff = float(np.clip(water_temp_now, self.water_min, self.water_max))
        dt_coil = np.maximum(2.0, t_w_eff - zone_t_sup)
        fw_req = zone_reheat_w / (WATER_RHO_CP * dt_coil)
        max_fw = float(np.max(fw_req))
        dp_needed = (max_fw * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2
        dp_bar = float(np.clip(dp_needed, max(0.005, self.dp_min), self.dp_max))

        denom_v = VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
        valves = np.clip(fw_req / max(denom_v, 1e-9), 0.0, 1.0)

        fw_actual = valves * denom_v
        actual_reheat = np.minimum(
            zone_reheat_w,
            WATER_RHO_CP * fw_actual * np.maximum(0.0, t_w_eff - zone_t_sup),
        )

        # Smart water_sp: set target = max(current need, near-future MPC need) + safety buffer.
        # Prevent tank collapse during morning recovery when zones are still below target_lo!
        tw_goal = max(t_w_need + _TUNE["w_extra"], tw_future_need + 0.5)
        max_cold_def = float(np.max(np.maximum(0.0, ctx["target_lo"] - self.t_air_est)))
        if ctx["mode"] == "PRE_ACTIVE":
            tw_goal = max(tw_goal, ctx["prewarm_water_sp"], min(self.water_max, water_temp_now - 1.0))
        elif ctx["mode"] == "COMFORT" and max_cold_def > 0.25 and ctx["rem_occ_steps"] > 10:
            floor_tw = min(self.water_max, max(334.0, water_temp_now - 1.5)) if max_cold_def > 0.6 else min(338.0, water_temp_now - 2.0)
            tw_goal = max(tw_goal, floor_tw)
        water_sp = float(np.clip(tw_goal, self.water_min, self.water_max))

        # Near closing time: drain remaining useful tank energy cleanly so no paid heat stays at 19:00
        if ctx["mode"] == "COMFORT" and ctx["rem_occ_steps"] <= 5:
            stored_useful_j = max(0.0, water_temp_now - t_w_need) * BOILER_TANK_CAP_J_PER_K
            rem_need_j = total_reheat * DT_SEC * max(0.5, 0.7 * ctx["rem_occ_steps"])
            if stored_useful_j > rem_need_j or ctx["rem_occ_steps"] <= 2:
                water_sp = self.water_min

        return 1, water_sp, dp_bar, valves, actual_reheat

    @staticmethod
    def _norm(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return -1.0
        return float(np.clip(2.0 * (val - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        if self.num_zones == 0 or self.num_ahus == 0:
            return {"continuous_action": continuous, "discrete_action": discrete}

        hour_f, day_i = self._decode_time(obs_arr)
        is_weekday = day_i < 5
        in_work_hours = is_weekday and (self.morning_start_hour <= hour_f < self.evening_start_hour)

        comfort_now = (
            bool(obs_arr[self.comfort_now_idx] > 0.5)
            if self.comfort_now_idx is not None
            else in_work_hours
        )
        comfort_soon = (
            bool(obs_arr[self.comfort_soon_idx] > 0.5)
            if self.comfort_soon_idx is not None
            else (is_weekday and (self.morning_start_hour - 1.0 <= hour_f < self.evening_start_hour - 1.0))
        )
        has_people = self._update_occupancy_state(obs_arr, day_i, comfort_now)

        t_meas = np.array(
            [
                self._to_kelvin(float(obs_arr[idx]), self.zone_temp_mean, self.zone_temp_std)
                for idx in self._z_temp_obs
            ],
            dtype=np.float64,
        )

        if self.global_oat_idx is not None:
            oat_k = self._to_kelvin(float(obs_arr[self.global_oat_idx]), self.oat_mean, self.oat_std)
        else:
            oat_k = self.prev_oat

        if self.hws_temp_sensor_idx is not None:
            w_raw = float(obs_arr[self.hws_temp_sensor_idx])
            if math.isfinite(w_raw) and w_raw > 250.0:
                water_temp_now = w_raw
            elif math.isfinite(w_raw) and abs(w_raw) < 10.0:
                water_temp_now = w_raw * 20.0 + 330.0
            else:
                water_temp_now = self.prev_water_temp
        else:
            water_temp_now = self.prev_water_temp

        # Lag-compensated state reconstruction (X_{k-2} -> X_{k-1} + obs_k -> X_k)
        self._observer_step(t_meas)

        ctx = self._compute_step_context(
            obs=obs_arr,
            oat_k=oat_k,
            water_temp_now=water_temp_now,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
        )

        w_elec, w_gas = self._energy_weights(hour_f, is_weekday)
        zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)
        zone_t_sup = np.full(self.num_zones, 293.0, dtype=np.float64)
        zone_g_air = np.zeros(self.num_zones, dtype=np.float64)
        zone_f_act = np.zeros(self.num_zones, dtype=np.float64)
        tw_future_need = self.water_min

        for ctrl in self.ahu_controllers:
            a_idx = ctrl["ahu_idx"]
            ahu_oat = oat_k
            if ctrl["oat_obs_idx"] is not None:
                ahu_oat = self._to_kelvin(
                    float(obs_arr[ctrl["oat_obs_idx"]]), self.oat_mean, self.oat_std
                )

            sol = self._optimize_ahu(
                ctrl=ctrl,
                oat_k=ahu_oat,
                water_temp_now=water_temp_now,
                ctx=ctx,
                w_elec=w_elec,
                w_gas=w_gas,
            )

            discrete[ctrl["run_discrete_idx"]] = int(sol["run"])
            continuous[ctrl["temp_act_idx"]] = self._norm(
                sol["t_sup_cmd"], self.sup_air_min, self.sup_air_max
            )
            if ctrl["pressure_act_idx"] is not None:
                p_cmd = sol["p_static"] if sol["run"] == 1 else self.static_p_min
                continuous[ctrl["pressure_act_idx"]] = self._norm(
                    p_cmd, self.static_p_min, self.static_p_max
                )
            if ctrl["recirc_act_idx"] is not None:
                continuous[ctrl["recirc_act_idx"]] = self._norm(sol["recirc"], 0.0, 1.0)

            z_idx = ctrl["zone_indices"]
            for k_local, z_i in enumerate(z_idx):
                d_act_idx = self._z_damper_act[z_i]
                if d_act_idx is not None:
                    d_val = float(sol["dampers"][k_local]) if sol["run"] == 1 else 0.0
                    continuous[d_act_idx] = self._norm(d_val, 0.0, 1.0)
                zone_reheat_w[z_i] = float(sol["reheat_w"][k_local])
                zone_t_sup[z_i] = float(sol["t_sup_actual"])
                zone_g_air[z_i] = float(sol["g_air"][k_local])
                zone_f_act[z_i] = float(sol["f_act"][k_local])

            self.prev_ahu_on[a_idx] = int(sol["run"])
            self.prev_ahu_t_ret[a_idx] = float(sol["t_ret"])
            if sol["tw_future_need"] > tw_future_need:
                tw_future_need = float(sol["tw_future_need"])

        hws_run, water_sp, dp_bar, zone_valves, actual_reheat = self._solve_hot_water_system(
            zone_reheat_w=zone_reheat_w,
            zone_t_sup=zone_t_sup,
            water_temp_now=water_temp_now,
            tw_future_need=tw_future_need,
            ctx=ctx,
        )

        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = int(hws_run)
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = self._norm(water_sp, self.water_min, self.water_max)
        if self.water_dp_idx is not None:
            continuous[self.water_dp_idx] = self._norm(dp_bar, self.dp_min, self.dp_max)

        for z_i in range(self.num_zones):
            r_act_idx = self._z_reheat_act[z_i]
            if r_act_idx is not None:
                continuous[r_act_idx] = self._norm(float(zone_valves[z_i]), 0.0, 1.0)

        # Shift causal 2-step buffer for next step's observer
        gain_w_m2 = 10.0 if comfort_now else 2.0
        occ_gain = 100.0 if (comfort_now and has_people) else 0.0
        q_int_cur = self.zone_area * gain_w_m2 + occ_gain

        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
        }
        self.prev_zone_f_act = zone_f_act
        self.prev_oat = oat_k
        self.prev_water_temp = water_temp_now
        self.step_count += 1

        continuous = np.nan_to_num(continuous, nan=-1.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }


if __name__ == "__main__":
    _candidates = [
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
        Path("/kaggle/input/neurips-2026-smart-buildings"),
    ]
    DATA_ROOT = next((p for p in _candidates if (p / "kaggle_evaluation").exists()), None)
    if DATA_ROOT is None:
        raise FileNotFoundError(
            "Data folder not found. Please attach neurips-2026-smart-buildings."
        )

    sys.path.insert(0, str(DATA_ROOT))
    sys.path.insert(0, str(DATA_ROOT / "kaggle_evaluation"))

    from kaggle_evaluation import smart_buildings_inference_server

    class SubmissionPolicy(TransferPolicy, smart_buildings_inference_server.Policy):
        def __init__(self, building_meta_data, action_spec):
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
            TransferPolicy.__init__(self, building_meta_data, action_spec)

    smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=str(DATA_ROOT)
    )
