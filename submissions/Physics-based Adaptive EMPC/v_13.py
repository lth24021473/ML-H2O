from __future__ import annotations

from collections import deque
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

# Exact physical boiler constants matching smart_control/simulator/boiler.py
BOILER_HEAT_RATE_K_PER_STEP = 2.5
BOILER_TANK_CAP_J_PER_K = 1.5 * WATER_RHO_CP  # 6.27e6 J/K
BOILER_TANK_UA_W_PER_K = (
    2.0 * math.pi * 2.0 / (math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56))
)  # ~6.2508 W/K
HYDRAULIC_CAP_COEFF = WATER_RHO_CP * (VAV_REHEAT_KV * math.sqrt(DEF_DP_MAX_BAR) / 3600.0)  # 560.8 W/K

# Occupancy & internal gain physics matching simulator_flexible_floor_plan.py
OCC_SENSIBLE_HEAT_W = 70.0
OCC_ARRIVAL_PROB_PER_STEP = 1.0 / 36.0
PRE_BOILER_WINDOW_MIN = 105.0
PRE_MAX_WINDOW_MIN = 75.0
PRE_POST_HORIZON_STEPS = 18

ASHP_MAX_CAPACITY_W = 180000.0

_TUNE_DEFAULTS = {
    "economic_off_rollout": 0,
    "horizon": 5,           # Multi-step MPC rollout steps during occupied period
    "hol_steps": 4,         # Workday 0-occupant fallback steps before holiday shutdown
    "margin_min": 0.015,    # Minimum Newsvendor comfort safety buffer (K)
    "margin_max": 0.28,     # Maximum Newsvendor comfort safety buffer (K)
    "err_floor": 0.02,      # Calibrated 1-step error floor (K)
    "fast_bias": 1,         # Gated dual-timescale disturbance observer on sustained same-sign error
    "tight_goal": 1,        # Adaptive t_goal offset proportional to err_ema
    "no_mfloor": 1,         # Drop redundant cold-day m_floor override
    "exact_tret": 1,        # Candidate flow-weighted return temp + low-load ASHP detection
    "thaw_v9": 1,           # Physics-invariant tau_rec_min-gated low-P thaw + early boiler prewarm
    "thaw_win": 360.0,      # Deep-freeze pre-thaw max lookahead (min before morning_start_hour)
    "thaw_p": 250.0,        # Low-pressure cap (Pa) during deep-freeze frozen-zone pre-thaw
    "thaw_tau": 240.0,      # Min required recovery time (min) to wake AHU early for deep-freeze thaw
    "thaw_zone": 6.0,       # Per-zone cold deficit (K) required to heat a specific zone during pre-thaw
    "ctrl_v9": 1,           # Exact EOD rem_occ_steps & post-19:00 tail fix
    "use_tank_drain": 1,    # All-climate EOD boiler tank drain
    "ood_v9": 1,            # Step-1 instant ASHP detection + holiday comfort_soon guard & Bayesian posterior
    "use_shoulder_opt": 0,  # Internal flag toggled dynamically by use_l4_shoulder
    # --- Tier 1: Proven Pure-Physics Foundation Upgrades ---
    "use_l2_bias": 1,       # Preserve negative q_bias overnight + cold-miss rejection
    "use_l4_shoulder": 1,   # Mixed-mode shoulder neutral-supply candidate
    "exact_geom": 1,        # Cardinal 4-connected wall-face geometry + calibrated U_ext
    "exact_geom_uext_k": 0.95,  # W/(m^2 K) prior multiplier under exact_geom
    "fix_occ_decode": 1,    # Exact NUM_OCCUPANTS linear un-scaling
    "obs_3r3c": 1,          # Coupled implicit 3R3C (T_air, T_mass, T_ext) physics + observer
    "fast_holiday_bayes": 1, # Fast Bayesian zero-occupancy holiday probability + shutdown
    "pre_tau_gate": 1,      # Bottleneck-gated tau_z morning preheat (oat_k >= 263 K)
    # --- Tier 2: Deep Physics Energy Upgrades (toggleable for ablation) ---
    "shared_mat_id": 0,     # Precision-weighted building-wide material multiplier pooling
    "partload_duty": 0,     # Burst-and-coast deadband candidates under part-load COMFORT
    "tight_temper": 0,      # Tight VAV non-heating tempering margin
    "staggered_preheat": 0, # Backwards-compat combined pre_tau_gate + tight_temper
    "plant_coopt": 0,       # Boiler multi-step pump-vs-loss + 1-outlier pump relief + ASHP cap
    "tou_precool": 0,       # Active TOU + carbon-aware chiller night pre-cooling in hot climates
    # --- Tier 3: Horizon-to-Close Pure-Physics DP Macro-Planner ---
    "htc_plan": 0,          # 15-min macro-step DP slab-target planner to next 19:00
    # --- v9_plus Pure-Physics Orthogonal Pillars (0 ML, 0 RL) ---
    "pgrid_v9": 1,          # Dense low-P critical-zone static pressure reset
    "temper_v9": 0,         # _err_neg_ema-scaled non-heating tempering margin
    "thaw_ramp_v9": 0,      # Adaptive urgency ramp on thaw_v9 low_p_cap (250->900 Pa)
    "fw_tret_pre_v9": 0,    # Flow-weighted return temp in pre-morning rollout
    "sym_bank_v9": 0,       # Smooth cold_str blend + gentle symmetric slab-drain terminal value
    "uext_id_v9": 1,        # 1D isothermal free-drift WLS u_ext ID at step 12
    "newsvendor_v9": 0,     # Horizon-amortized g_eff_term + L2 miss guard + neg_ema pre_margin
    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
    # --- v11_physics Zero-Tuning Pure-Physics Upgrade: Multi-AHU Decoupled Preheat & All-OAT Staggered Gating ---
    "v11_lean_preheat": 1,   # Per-AHU ahu_cold force_cold bugfix + all-OAT pre_tau_gate (keeps v_9_plus occ_w & thresholds)
    "storage_aware_gas": 0, # Price burner heat and the opportunity cost of using stored hot water
    "causal_internal_gains": 1,
    "symmetric_conduction_rls": 0,
}
_TUNE = dict(_TUNE_DEFAULTS)
_raw_tune = os.environ.get("V13_TUNE", "").strip()
if _raw_tune:
    _overrides = json.loads(_raw_tune)
    if not isinstance(_overrides, dict):
        raise ValueError("V13_TUNE must be a JSON object")
    _unknown = _overrides.keys() - _TUNE.keys()
    if _unknown:
        raise ValueError(f"Unknown V13_TUNE keys: {', '.join(sorted(_unknown))}")
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in _overrides.values()):
        raise ValueError("V13_TUNE values must be finite numbers")
    _TUNE.update(_overrides)


def _label_4connected_np(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure-NumPy 4-connected component labeling fallback when SciPy is unavailable."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]
    next_id = 1
    for r in range(h):
        row = mask[r]
        c = 0
        while c < w:
            if not row[c]:
                c += 1
                continue
            c0 = c
            while c < w and row[c]:
                c += 1
            up_labels = set()
            if r > 0:
                up_slice = labels[r - 1, c0:c]
                for v in np.unique(up_slice):
                    if v > 0:
                        up_labels.add(int(v))
            if not up_labels:
                lbl = next_id
                parent.append(lbl)
                next_id += 1
            else:
                roots = []
                for v in up_labels:
                    while parent[v] != v:
                        parent[v] = parent[parent[v]]
                        v = parent[v]
                    roots.append(v)
                lbl = min(roots)
                for rt in roots:
                    parent[rt] = lbl
            labels[r, c0:c] = lbl
    if next_id == 1:
        return labels, 0
    remap = np.zeros(next_id, dtype=np.int32)
    final_id = 0
    root_to_final: dict[int, int] = {}
    for i in range(1, next_id):
        v = i
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if v not in root_to_final:
            final_id += 1
            root_to_final[v] = final_id
        remap[i] = root_to_final[v]
    return remap[labels], final_id


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of 1D arrays (falls back to unweighted median on degenerate weights)."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
    if len(v) == 0:
        return 1.0
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.median(v))
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    cdf = np.cumsum(w[order]) / w_sum
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    return float(v_s[min(idx, len(v_s) - 1)])


class TransferPolicy:
    """Multi-zone 3R3C economic MPC with independent physics ablations."""

    name = "v_13_physics"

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

        # Static ASHP detection hint from metadata (also detected online via tank step response)
        self.is_ashp = any("ashp" in str(k).lower() for k in self.field_names) or any(
            "ashp" in str(k).lower() for k in act_norm.keys()
        )
        self.last_water_sp_cmd: float | None = None

        self._build_index_tables()
        self._init_thermal_model_and_observer()
        self._build_ahu_search_grids()

        self.step_count = 0
        self.action_fallbacks = 0
        self.prev_oat = 293.0
        self.d_oat_ema = 0.0
        self.prev_water_temp = 340.0
        self.oat_hist_24h: deque[float] = deque(maxlen=288)
        self.reheat_avg_w = 0.0

        # Scale-invariant occupancy tracking
        self.min_occ_obs = float("inf")
        self.max_occ_obs = float("-inf")
        self.zero_occ_ref = float("inf")
        self.seen_noncomfort = False
        self.workday_zero_occ_steps = 0
        self.workday_seen_occ = False
        self.last_day_idx = -1
        self.occ_per_zone_est = 1.5
        self.est_total_occ = max(10, int(round(1.5 * self.num_zones)))
        self.observed_peak_occ = 0

        # 2-step causal history for 1-step zone sensor lag compensation:
        # obs_s measures T_air(end of step s-2), while hws/oat are at step s.
        self.hist_km1: dict[str, Any] | None = None
        self.hist_km2: dict[str, Any] | None = None
        self.prev_ahu_on = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_t_ret = np.full(self.num_ahus, 294.0, dtype=np.float64)
        self.prev_zone_f_act = np.zeros(self.num_zones, dtype=np.float64)
        self._err_neg_ema = np.full(self.num_zones, 0.05, dtype=np.float64)
        self._cold_miss_streak = np.zeros(self.num_zones, dtype=np.int32)
        self._htc_cache: dict[str, Any] = {}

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

    def _extract_geometry_priors(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract floor area, exterior wall area, interior wall area, and inter-zone wall adjacency matrix."""
        areas = np.full(self.num_zones, 65.0, dtype=np.float64)
        ext_wall_areas = np.full(self.num_zones, 20.0, dtype=np.float64)
        adj_wall_area = np.zeros((self.num_zones, self.num_zones), dtype=np.float64)

        grid = self.metadata.get("zone_map")
        if grid is None:
            grid = self.metadata.get("floor_plan")
        if grid is None or (_scipy_ndimage is None and not int(_TUNE["exact_geom"])) or self.num_zones == 0:
            return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

        try:
            arr = np.asarray(grid)
            if arr.ndim != 2:
                return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

            interior = arr == 0
            exterior = arr == 2
            use_exact = bool(int(_TUNE["exact_geom"]))
            if _scipy_ndimage is not None:
                labeled, n_comp = _scipy_ndimage.label(interior)
            elif use_exact:
                labeled, n_comp = _label_4connected_np(interior)
            else:
                return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area
            if n_comp <= 0:
                return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

            cv_size_m = 0.2
            cv_area_m2 = cv_size_m * cv_size_m
            wall_height_m = 3.0
            edge_wall_m2 = cv_size_m * wall_height_m

            comp_sizes = np.bincount(labeled.ravel())
            if use_exact:
                h_g, w_g = arr.shape
                pad_arr = np.pad(arr, 3, mode="constant", constant_values=2)
                comp_ext_faces = np.zeros(n_comp + 1, dtype=np.float64)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    n1 = pad_arr[3 + dr : h_g + 3 + dr, 3 + dc : w_g + 3 + dc]
                    n2 = pad_arr[3 + 2 * dr : h_g + 3 + 2 * dr, 3 + 2 * dc : w_g + 3 + 2 * dc]
                    n3 = pad_arr[3 + 3 * dr : h_g + 3 + 3 * dr, 3 + 3 * dc : w_g + 3 + 3 * dc]
                    f0 = interior & (n1 == 2)
                    f1 = interior & (n1 == 1) & (n2 == 2)
                    f2 = interior & (n1 == 1) & (n2 == 1) & (n3 == 2)
                    exposed = f0 | f1 | f2
                    if np.any(exposed):
                        comp_ext_faces += np.bincount(labeled[exposed].ravel(), minlength=n_comp + 1)
            else:
                ext_border = _scipy_ndimage.binary_dilation(exterior, iterations=2) & interior
                ext_outer = _scipy_ndimage.binary_dilation(exterior, iterations=3) & interior
                comp_ext_b = np.bincount(labeled[ext_border].ravel(), minlength=n_comp + 1)
                comp_ext_o = np.bincount(labeled[ext_outer].ravel(), minlength=n_comp + 1)

            comp_to_z = np.full(n_comp + 1, -1, dtype=np.int32)
            for i, z in enumerate(self.zones):
                rnum = z["room_num"]
                if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                    comp_to_z[rnum] = i
                    areas[i] = max(18.0, float(comp_sizes[rnum]) * cv_area_m2)
                    if use_exact:
                        ext_wall_areas[i] = max(0.0, float(comp_ext_faces[rnum]) * edge_wall_m2)
                    else:
                        ext_px = 0.65 * float(comp_ext_b[rnum]) + 0.35 * float(comp_ext_o[rnum])
                        ext_len_m = ext_px * cv_size_m * 0.45
                        ext_wall_areas[i] = max(0.0, ext_len_m * wall_height_m)

            wall = arr == 1
            for shift_fn in (
                lambda: (labeled[:, :-2], labeled[:, 2:], wall[:, 1:-1]),
                lambda: (labeled[:-2, :], labeled[2:, :], wall[1:-1, :]),
                lambda: (labeled[:, :-3], labeled[:, 3:], wall[:, 1:-2] & wall[:, 2:-1]),
                lambda: (labeled[:-3, :], labeled[3:, :], wall[1:-2, :] & wall[2:-1, :]),
            ):
                ca, cb, mid = shift_fn()
                valid = mid & (ca > 0) & (cb > 0) & (ca != cb)
                if np.any(valid):
                    za = comp_to_z[ca[valid]]
                    zb = comp_to_z[cb[valid]]
                    ok = (za >= 0) & (zb >= 0) & (za != zb)
                    if np.any(ok):
                        np.add.at(adj_wall_area, (za[ok], zb[ok]), edge_wall_m2)
                        np.add.at(adj_wall_area, (zb[ok], za[ok]), edge_wall_m2)

            np.fill_diagonal(adj_wall_area, 0.0)
        except Exception:
            pass

        int_wall_areas = np.sum(adj_wall_area, axis=1)
        return areas, ext_wall_areas, int_wall_areas, adj_wall_area

    def _refresh_adj_conductance(self) -> None:
        if self.num_zones == 0:
            self.adj_g = np.zeros((0, 0), dtype=np.float64)
            self.adj_g_sum = np.zeros(0, dtype=np.float64)
            return
        u_pair = 0.5 * (self.u_int[:, None] + self.u_int[None, :])
        self.adj_g = u_pair * self.adj_wall_area
        np.fill_diagonal(self.adj_g, 0.0)
        self.adj_g_sum = np.sum(self.adj_g, axis=1)

    def _init_thermal_model_and_observer(self) -> None:
        """Initialize coupled multi-zone 2R2C priors, RLS matrices, and Kalman state."""
        (
            self.zone_area,
            self.zone_ext_area,
            self.zone_int_wall_area,
            self.adj_wall_area,
        ) = self._extract_geometry_priors()

        self.c_air = np.clip(self.zone_area * 5.5e3, 8.0e4, 2.5e6)
        self.c_air_min = np.clip(self.zone_area * 3.0e3, 4.5e4, 1.2e6)
        self.c_air_max = np.clip(self.zone_area * 1.8e4, 3.0e5, 6.0e6)

        self.c_mass = np.clip(self.zone_area * 6.5e4, 9.0e5, 2.2e7)
        self.c_mass_min = np.clip(self.zone_area * 2.5e4, 4.0e5, 8.0e6)
        self.c_mass_max = np.clip(self.zone_area * 2.4e5, 3.5e6, 6.5e7)

        self.g_am = np.clip(self.zone_area * 11.0 + self.zone_int_wall_area * 2.5, 180.0, 6500.0)
        self.g_am_min = np.clip(self.zone_area * 4.0, 60.0, 2000.0)
        self.g_am_max = np.clip(self.zone_area * 30.0, 400.0, 15000.0)

        uext_k = float(_TUNE["exact_geom_uext_k"]) if int(_TUNE["exact_geom"]) else 1.45
        self.u_ext = np.clip(self.zone_ext_area * uext_k, 0.5, 600.0)
        self.u_ext_min = np.maximum(0.2, self.zone_ext_area * 0.30)
        self.u_ext_max = np.maximum(40.0, self.zone_ext_area * 10.0 + 25.0)

        self.u_int = np.full(self.num_zones, 0.45, dtype=np.float64)
        self.u_int_min = np.full(self.num_zones, 0.05, dtype=np.float64)
        self.u_int_max = np.full(self.num_zones, 2.50, dtype=np.float64)
        self._refresh_adj_conductance()

        # Precompute static AHU cross-zone adjacency masks for fast intra-AHU rollout
        for ctrl in self.ahu_controllers:
            zi = ctrl["zone_indices"]
            ctrl["adj_sub"] = self.adj_g[np.ix_(zi, zi)].copy() if len(zi) > 0 else np.zeros((0, 0))

        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 12.0, 200.0, 1200.0)
        self._consec_active = np.zeros(self.num_zones, dtype=np.int32)
        self._prev_innov = np.zeros(self.num_zones, dtype=np.float64)
        self.te_est = np.full(self.num_zones, 294.0, dtype=np.float64)

        self.rls_theta0 = np.column_stack(
            [self.c_air / 1.0e5, self.g_am / 1.0e2, self.u_ext / 10.0, self.u_int]
        )
        self.rls_theta_min = np.column_stack(
            [self.c_air_min / 1.0e5, self.g_am_min / 1.0e2, self.u_ext_min / 10.0, self.u_int_min]
        )
        self.rls_theta_max = np.column_stack(
            [self.c_air_max / 1.0e5, self.g_am_max / 1.0e2, self.u_ext_max / 10.0, self.u_int_max]
        )
        self._rls_theta_geom = self.rls_theta0.copy()
        self._rls_updates_z = np.zeros(self.num_zones, dtype=np.int32)
        self._shared_mat_mult = np.ones(3, dtype=np.float64)
        self.rls_theta = self.rls_theta0.copy()
        p0_diag = np.maximum(1e-2, (0.5 * self.rls_theta0) ** 2)
        self.rls_P0 = np.zeros((self.num_zones, 4, 4), dtype=np.float64)
        for d in range(4):
            self.rls_P0[:, d, d] = p0_diag[:, d]
        self.rls_P = self.rls_P0.copy()

        self.x_lag_air = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.x_lag_mass = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.x_lag_ext = np.full(self.num_zones, 294.0, dtype=np.float64)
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
        self._fd_ta: list[np.ndarray] = []
        self._fd_oat: list[float] = []
        self._fd_done = False
        self._fd_aborted = False
        self._vav_max_flow = self._detect_vav_max_flow() if int(_TUNE["dynamic_vav_cap_v9"]) else VAV_MAX_FLOW

    def _run_uext_free_drift_id(self) -> None:
        """Closed-form 1D isothermal free-drift WLS identification of building u_ext multiplier."""
        t_len = len(self._fd_ta)
        if t_len < 6 or self.num_zones == 0:
            return
        ta_obs = np.asarray(self._fd_ta, dtype=np.float64)  # (T, V)
        oat_arr = np.asarray(self._fd_oat, dtype=np.float64)  # (T,)
        has_ext = self.zone_ext_area > 0.1
        if int(np.sum(has_ext)) < 2:
            return
        start_idx = 1 if t_len >= 3 else 0
        ta0 = ta_obs[start_idx]
        if float(np.mean(np.abs(ta0[has_ext] - oat_arr[0]))) < 3.0:
            return
        if float(np.max(np.abs(ta_obs[-1, has_ext] - ta0[has_ext]))) < 0.08:
            return

        mu_g = np.concatenate([np.geomspace(0.75, 1.85, 19), [1.0]])
        g_cnt = len(mu_g)
        v_cnt = self.num_zones

        u_ext_g = np.clip(self.u_ext[None, :] * mu_g[:, None], self.u_ext_min[None, :], self.u_ext_max[None, :])
        ca_dt = (self.c_air / DT_SEC)[None, :]
        cm_dt = (self.c_mass / DT_SEC)[None, :]
        g_am = self.g_am[None, :]
        denom_m = cm_dt + g_am
        g_m_eff = (cm_dt * g_am) / denom_m
        gamma_m = g_am / denom_m

        c_ext_g = np.maximum(1.0, self.zone_ext_area * 1.65e5)[None, :]
        ce_dt = c_ext_g / DT_SEC
        g_ae = 2.0 * u_ext_g
        g_eo = 2.0 * u_ext_g
        denom_e = np.maximum(ce_dt + g_ae + g_eo, 1e-9)
        has_ext_2d = has_ext[None, :]
        g_e_air = np.where(has_ext_2d, g_ae * (ce_dt + g_eo) / denom_e, u_ext_g)
        alpha_e = np.where(has_ext_2d, g_ae / denom_e, 0.0)
        beta_e = np.where(has_ext_2d, ce_dt / denom_e, 0.0)
        gamma_eo = np.where(has_ext_2d, g_eo / denom_e, 0.0)
        c_e_te = np.where(has_ext_2d, g_ae * beta_e, 0.0)
        c_e_oat = np.where(has_ext_2d, g_ae * gamma_eo, u_ext_g)

        adj_t = self.adj_g.T
        adj_sum = self.adj_g_sum[None, :]
        k_base = ca_dt + g_m_eff + g_e_air + adj_sum
        inv_k = 1.0 / k_base
        q_int_off = (self.zone_area * 2.0)[None, :]
        one_minus_gamma = 1.0 - gamma_m

        ta = np.broadcast_to(ta0[None, :], (g_cnt, v_cnt)).copy()
        tm = ta.copy()
        te = ta.copy()

        w_z = np.where(has_ext, 1.0, 0.25)
        w_z_norm = w_z / np.maximum(np.sum(w_z), 1e-6)
        mse = np.zeros(g_cnt, dtype=np.float64)
        n_eval = max(1, t_len - (start_idx + 1))

        for k in range(start_idx + 1, t_len):
            oat_lag = float(oat_arr[max(0, k - 2)])
            numer = (
                ca_dt * ta
                + g_m_eff * tm
                + c_e_te * te
                + c_e_oat * oat_lag
                + (ta @ adj_t)
                + q_int_off
            )
            ta = numer * inv_k
            tm = one_minus_gamma * tm + gamma_m * ta
            te = np.where(has_ext_2d, alpha_e * ta + beta_e * te + gamma_eo * oat_lag, ta)
            diff = ta - ta_obs[k][None, :]
            mse += np.sum((diff * diff) * w_z_norm[None, :], axis=1)

        mse /= float(n_eval)
        reg = 8.0e-4 * (np.log(mu_g) ** 2)
        loss = mse + reg
        loss_base = float(loss[-1])
        best_i = int(np.argmin(loss[:-1]))
        loss_best = float(loss[best_i])
        if loss_best >= 0.88 * loss_base:
            return

        conf = float(np.clip((loss_base - loss_best) / max(loss_base, 1e-6), 0.0, 1.0))
        shrink = float(np.clip(0.20 + 0.35 * conf, 0.0, 0.55))
        mu_eff = 1.0 + shrink * (float(mu_g[best_i]) - 1.0)

        self.u_ext = np.clip(self.u_ext * mu_eff, self.u_ext_min, self.u_ext_max)
        self.rls_theta[:, 2] = self.u_ext / 10.0
        self.rls_theta0[:, 2] = np.clip(self.rls_theta0[:, 2] * mu_eff, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2])
        self._rls_theta_geom[:, 2] = self.rls_theta0[:, 2].copy()
        self.rls_P[:, 2, 2] *= 0.70

    def _detect_vav_max_flow(self) -> float:
        """Detect per-VAV max airflow from metadata if provided; fallback VAV_MAX_FLOW."""
        cand = self.metadata.get("vav_max_flow")
        if cand is not None:
            try:
                v = float(cand)
                if 0.5 <= v <= 10.0:
                    return v
            except (TypeError, ValueError):
                pass
        act_norm = self.metadata.get("action_normalization_metadata", {})
        if isinstance(act_norm, Mapping):
            for k, v in act_norm.items():
                if "air_flow" in str(k).lower() and isinstance(v, Mapping):
                    hi = float(v.get("max_native_value", VAV_MAX_FLOW))
                    if 0.5 <= hi <= 10.0:
                        return hi
        return VAV_MAX_FLOW

    def _energy_weights(
        self, hour_f: float, is_weekday: bool, oat_k: float
    ) -> tuple[float, float]:
        """Exact reward cost + carbon weights per Watt for electricity and heating source."""
        h_idx = int(hour_f) % 24
        p_e = float(WEEKDAY_ELEC_CENTS[h_idx] if is_weekday else WEEKEND_ELEC_CENTS[h_idx])
        c_e = float(ELEC_CARBON_KG_MWH[h_idx])
        max_cost = ELEC_SCALE_PER_AHU * p_e + GAS_SCALE_PER_AHU * GAS_EQUIV_CENTS_KWH
        max_carb = ELEC_SCALE_PER_AHU * c_e + GAS_SCALE_PER_AHU * GAS_CARBON_KG_MWH
        w_elec = (0.2 * p_e / max_cost + 0.2 * c_e / max_carb) / self._k_ahus
        if self.is_ashp:
            # Matches air_source_heat_pump.py: nominal_cop=3.2 at 7 C, slope 0.05/K, clamped [1.0, 5.0]
            cop_ashp = float(np.clip(3.2 + ((oat_k - 273.15) - 7.0) * 0.05, 1.0, 5.0))
            w_heat = w_elec / cop_ashp
        else:
            w_heat = (
                0.2 * GAS_EQUIV_CENTS_KWH / max_cost + 0.2 * GAS_CARBON_KG_MWH / max_carb
            ) / self._k_ahus
        return w_elec, w_heat

    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal OAT forecast blending damped short-term slope and 24-hour diurnal cycle."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        if len(self.oat_hist_24h) >= 288:
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta = trend_delta
        return oat_now + np.clip(delta, -max_delta, max_delta)


    def _future_tariff_seq(
        self, hour_f: float, day_i: int, oat_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact time-varying (w_elec, w_heat) sequences for k=1..len(oat_seq)."""
        dt_h = DT_SEC / 3600.0
        n = len(oat_seq)
        we = np.empty(n, dtype=np.float64)
        wh = np.empty(n, dtype=np.float64)
        for k in range(n):
            h_tot = hour_f + (k + 1) * dt_h
            d_k = (day_i + int(h_tot // 24.0)) % 7
            we[k], wh[k] = self._energy_weights(h_tot % 24.0, d_k < 5, float(oat_seq[k]))
        return we, wh

    def _build_ahu_search_grids(self) -> None:
        self._p_anchors = np.array([200.0, 360.0, 750.0, 1400.0, 2000.0], dtype=np.float64)
        self._t_cmd_base = np.array(
            [self.sup_air_min, 287.5, 290.5, 294.0, self.sup_air_max], dtype=np.float64
        )
        self._p_min_eff = float(max(MIN_STATIC_PRESSURE_PA, self.static_p_min))
        self._p_max_eff = float(max(self._p_min_eff, self.static_p_max))
        self._p_anchors = np.clip(self._p_anchors, self._p_min_eff, self._p_max_eff)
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
        """Scale-invariant occupancy & US-holiday tracker + per-zone occupant count estimate."""
        if day_i != self.last_day_idx:
            self.last_day_idx = day_i
            self.workday_zero_occ_steps = 0
            self.workday_seen_occ = False

        if self.num_occ_idx is None:
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0
            return comfort_now

        occ_raw = float(obs[self.num_occ_idx])
        if not math.isfinite(occ_raw):
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0
            return comfort_now

        if occ_raw < self.min_occ_obs:
            self.min_occ_obs = occ_raw
        if occ_raw > self.max_occ_obs:
            self.max_occ_obs = occ_raw

        if not comfort_now:
            self.seen_noncomfort = True
            if occ_raw < self.zero_occ_ref:
                self.zero_occ_ref = occ_raw

        if self.seen_noncomfort or (self.max_occ_obs > self.min_occ_obs + 1e-4):
            zero_floor = min(self.min_occ_obs, self.zero_occ_ref)
            has_people = occ_raw > (zero_floor + 1e-4)
            if int(_TUNE["fix_occ_decode"]):
                if -1.0 < zero_floor < -0.5:
                    c_hat = -zero_floor / max(1e-4, 1.0 + zero_floor)
                    n_occ_now = max(0.0, (occ_raw - zero_floor) * (c_hat + 1.0))
                else:
                    n_occ_now = max(0.0, occ_raw - zero_floor)
                n_occ_int = int(round(n_occ_now))
                if n_occ_int > self.observed_peak_occ:
                    self.observed_peak_occ = n_occ_int
                if self.observed_peak_occ > 0:
                    self.est_total_occ = self.observed_peak_occ
            if not has_people:
                self.occ_per_zone_est = 0.0
            elif occ_raw > 2.5:
                self.occ_per_zone_est = max(0.2, occ_raw / max(1, self.num_zones))
                self.est_total_occ = max(self.est_total_occ, int(round(occ_raw)))
            else:
                span = max(1e-4, self.max_occ_obs - zero_floor)
                ratio = float(np.clip((occ_raw - zero_floor) / span, 0.0, 1.0))
                self.occ_per_zone_est = 1.5 * ratio
        else:
            has_people = comfort_now
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0

        if comfort_now:
            if has_people:
                self.workday_seen_occ = True
                self.workday_zero_occ_steps = 0
            else:
                self.workday_zero_occ_steps += 1
        return has_people

    def _decode_observed_occupants(self, obs: np.ndarray) -> int | None:
        """Decode the public aggregate count for the just-completed interval."""
        if self.num_occ_idx is None:
            return None
        raw_count = float(obs[self.num_occ_idx])
        if not math.isfinite(raw_count):
            return None
        scale = self.metadata.get("occupancy_normalization_constant")
        if scale is None:
            # Public metadata may omit normalization. A non-comfort observation
            # at the zero-occupancy floor identifies its offset and denominator.
            empty = self.zero_occ_ref
            scale = -empty / (1.0 + empty) if -1.0 < empty < 0.0 else 0.0
        scale = float(scale)
        if not math.isfinite(scale) or scale < 0.0:
            return None
        return max(0, round(raw_count * (scale + 1.0) + scale))

    def _internal_gain(self, comfort_now: bool, occupants: int | None) -> np.ndarray:
        """Equipment follows the schedule. Aggregate people heat is shared across zones."""
        occupancy_per_zone = (1.5 if comfort_now else 0.0)
        if occupants is not None:
            occupancy_per_zone = occupants / max(1, self.num_zones)
        return self.zone_area * (10.0 if comfort_now else 2.0) + OCC_SENSIBLE_HEAT_W * occupancy_per_zone

    def _sync_previous_internal_gain(self, observed_occupants: int | None) -> None:
        # Observation at t reports occupants in [t-1,t]. The delayed temperature
        # observer predicts through this history entry to reach its current state.
        if self.hist_km1 is not None and observed_occupants is not None:
            previous_comfort = self.hist_km1["comfort_now"]
            self.hist_km1["q_int"] = self._internal_gain(previous_comfort, observed_occupants)

    def _rollout_internal_gain(
        self, hour_f: float, comfort_now: bool, comfort_soon: bool, observed_occupants: int | None,
    ) -> np.ndarray:
        # The short rollout starts one interval after the action being chosen.
        dt_hours = DT_SEC / 3600.0
        comfort_next = comfort_now
        if self.morning_start_hour - dt_hours - 1e-4 <= hour_f < self.morning_start_hour:
            comfort_next = comfort_soon
        elif self.evening_start_hour - dt_hours - 1e-4 <= hour_f < self.evening_start_hour:
            comfort_next = False
        return self._internal_gain(comfort_next, observed_occupants if comfort_next else 0)

    # Coupled Multi-Zone 2R2C/3R3C Physics & Regularized RLS Observer
    def _ext_coeffs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact implicit exterior-wall Schur complement coefficients."""
        has_ext = self.zone_ext_area > 0.1
        c_ext = np.maximum(1.0, self.zone_ext_area * 1.65e5)
        ce_dt = c_ext / DT_SEC
        g_ae = 2.0 * self.u_ext
        g_eo = 2.0 * self.u_ext
        denom_e = np.maximum(ce_dt + g_ae + g_eo, 1e-9)
        g_e_air = np.where(has_ext, g_ae * (ce_dt + g_eo) / denom_e, self.u_ext)
        alpha_e = np.where(has_ext, g_ae / denom_e, 0.0)
        beta_e = np.where(has_ext, ce_dt / denom_e, 0.0)
        gamma_e_o = np.where(has_ext, g_eo / denom_e, 0.0)
        c_e_te = np.where(has_ext, g_ae * beta_e, 0.0)
        c_e_oat = np.where(has_ext, g_ae * gamma_e_o, self.u_ext)
        return g_e_air, c_e_te, c_e_oat, alpha_e, beta_e, gamma_e_o, has_ext

    def _implicit_coeffs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cm_dt = self.c_mass / DT_SEC
        denom_m = cm_dt + self.g_am
        g_m_eff = (cm_dt * self.g_am) / denom_m
        gamma_m = self.g_am / denom_m
        if int(_TUNE["obs_3r3c"]):
            g_e_air, _, _, _, _, _, _ = self._ext_coeffs()
        else:
            g_e_air = self.u_ext
        k_base = (self.c_air / DT_SEC) + g_m_eff + g_e_air + self.adj_g_sum
        return g_m_eff, gamma_m, k_base

    def _step_3state_implicit(
        self,
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        oat: float,
        q_int: np.ndarray,
        g_air: np.ndarray,
        t_sup: np.ndarray,
        q_rh: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        _, c_e_te, c_e_oat, alpha_e, beta_e, gamma_e_o, has_ext = self._ext_coeffs()
        ca_dt = self.c_air / DT_SEC
        q_inter_in = self.adj_g @ ta
        numer = (
            ca_dt * ta
            + g_m_eff * tm
            + c_e_te * te
            + c_e_oat * oat
            + q_inter_in
            + q_int
            + self.q_bias
            + q_rh
            + g_air * t_sup
        )
        ta_next = numer / (k_base + g_air)
        tm_next = (1.0 - gamma_m) * tm + gamma_m * ta_next
        te_next = np.where(has_ext, alpha_e * ta_next + beta_e * te + gamma_e_o * oat, ta_next)
        return ta_next, tm_next, te_next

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
        q_inter_in = self.adj_g @ ta
        numer = (
            ca_dt * ta
            + g_m_eff * tm
            + self.u_ext * oat
            + q_inter_in
            + q_int
            + self.q_bias
            + q_rh
            + g_air * t_sup
        )
        ta_next = numer / (k_base + g_air)
        tm_next = (1.0 - gamma_m) * tm + gamma_m * ta_next
        return ta_next, tm_next

    def _interzone_regression(
        self, t_meas: np.ndarray, x_prev_air: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the local coefficient and fixed neighbor term in the RLS balance."""
        area = self.adj_wall_area
        local = 0.5 * (area.sum(axis=1) * t_meas - area @ x_prev_air)
        neighbor = 0.5 * ((area @ self.u_int) * t_meas - area @ (self.u_int * x_prev_air))
        return local, neighbor

    def _observer_step(self, t_meas: np.ndarray, oat_k: float | None = None) -> None:
        use_3r = bool(int(_TUNE["obs_3r3c"]))
        init_te = (
            np.where(self.zone_ext_area > 0.1, 0.5 * (t_meas + float(oat_k)), t_meas)
            if (use_3r and oat_k is not None)
            else t_meas
        )
        if self.step_count == 0 or self.hist_km1 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            self.x_lag_ext = init_te.copy()
            self.t_air_est = t_meas.copy()
            self.t_mass_est = t_meas.copy()
            if use_3r:
                self.te_est = init_te.copy()
            return

        if self.step_count == 1 or self.hist_km2 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            self.x_lag_ext = init_te.copy()
            h1 = self.hist_km1
            if use_3r:
                ta_now, tm_now, te_now = self._step_3state_implicit(
                    ta=self.x_lag_air,
                    tm=self.x_lag_mass,
                    te=self.x_lag_ext,
                    oat=h1["oat"],
                    q_int=h1["q_int"],
                    g_air=h1["g_air"],
                    t_sup=h1["t_sup"],
                    q_rh=h1["q_rh"],
                )
                self.te_est = te_now
            else:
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

        h2 = self.hist_km2
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        g2 = h2["g_air"]
        k_tot = k_base + g2

        x_prev_air = self.x_lag_air.copy()
        x_prev_mass = self.x_lag_mass.copy()
        x_prev_ext = self.x_lag_ext.copy()
        if use_3r:
            ta_pred, tm_pred, te_pred = self._step_3state_implicit(
                ta=x_prev_air,
                tm=x_prev_mass,
                te=x_prev_ext,
                oat=h2["oat"],
                q_int=h2["q_int"],
                g_air=g2,
                t_sup=h2["t_sup"],
                q_rh=h2["q_rh"],
            )
        else:
            ta_pred, tm_pred = self._step_2state_implicit(
                ta=x_prev_air,
                tm=x_prev_mass,
                oat=h2["oat"],
                q_int=h2["q_int"],
                g_air=g2,
                t_sup=h2["t_sup"],
                q_rh=h2["q_rh"],
            )
            te_pred = x_prev_ext
        innov = np.clip(t_meas - ta_pred, -6.0, 6.0)

        err_floor = float(_TUNE["err_floor"]) if int(_TUNE["tight_goal"]) else 0.04
        active_z = (g2 > 20.0) | (np.abs(h2["q_rh"]) > 200.0)
        self.err_ema = np.where(active_z, 0.90 * self.err_ema + 0.10 * np.abs(innov), self.err_ema)
        self.err_ema = np.clip(self.err_ema, err_floor, 1.2)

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
        if use_3r:
            has_ext_z = self.zone_ext_area > 0.1
            k_ext_gain = np.where(has_ext_z, 0.08 * k0, 0.0)
            self.x_lag_ext = np.where(has_ext_z, te_pred + k_ext_gain * innov, self.x_lag_air)

        self.kalman_P[:, 0, 0] = np.maximum(1e-5, (1.0 - k0) * pp00)
        self.kalman_P[:, 0, 1] = (1.0 - k0) * pp01
        self.kalman_P[:, 1, 0] = self.kalman_P[:, 0, 1]
        self.kalman_P[:, 1, 1] = np.maximum(1e-4, pp11 - k1 * pp01)

        # Stage 1b: Vectorized Regularized RLS Parameter Identification
        cm_dt = self.c_mass / DT_SEC
        alpha_m = cm_dt / (cm_dt + self.g_am)
        y_w = h2["q_rh"] + g2 * (h2["t_sup"] - t_meas) + h2["q_int"] + self.q_bias
        if int(_TUNE["symmetric_conduction_rls"]):
            adj_ta_diff, neighbor_loss = self._interzone_regression(t_meas, x_prev_air)
            y_w -= neighbor_loss
        else:
            adj_ta_diff = np.sum(self.adj_wall_area, axis=1) * t_meas - (self.adj_wall_area @ x_prev_air)
        phi_ext = (
            np.where(self.zone_ext_area > 0.1, 2.0 * (t_meas - te_pred), t_meas - h2["oat"])
            if use_3r
            else (t_meas - h2["oat"])
        ) * 10.0
        phi = np.column_stack(
            [
                ((t_meas - x_prev_air) / DT_SEC) * 1.0e5,
                alpha_m * (t_meas - x_prev_mass) * 1.0e2,
                phi_ext,
                adj_ta_diff,
            ]
        )
        err_w = y_w - np.sum(phi * self.rls_theta, axis=1)
        r_rls = (25.0 * np.maximum(20.0, self.zone_area)) ** 2
        p_phi = np.einsum("zij,zj->zi", self.rls_P, phi)
        quad = np.sum(phi * p_phi, axis=1)
        valid_rls = (
            (np.abs(innov) < 3.0)
            & (np.abs(err_w) < 120.0 * self.zone_area)
            & (quad > 1e-4 * r_rls)
        )
        if np.any(valid_rls):
            lam = 0.994
            denom_r = lam * r_rls + quad
            k_rls = p_phi / np.maximum(denom_r, 1e-6)[:, None]
            d_theta = np.clip(
                k_rls * err_w[:, None] + 2e-4 * (self.rls_theta0 - self.rls_theta),
                -0.12 * self.rls_theta,
                0.12 * self.rls_theta,
            )
            theta_cand = np.clip(
                self.rls_theta + d_theta,
                self.rls_theta_min,
                self.rls_theta_max,
            )
            p_cand = (self.rls_P - np.einsum("zi,zj->zij", k_rls, p_phi)) / lam
            p_cand = 0.5 * (p_cand + np.swapaxes(p_cand, 1, 2))
            p_cand = 0.996 * p_cand + 0.004 * self.rls_P0

            mask_v = valid_rls[:, None]
            self.rls_theta = np.where(mask_v, theta_cand, self.rls_theta)
            self.rls_P = np.where(valid_rls[:, None, None], p_cand, self.rls_P)
            self._rls_updates_z = np.where(valid_rls, self._rls_updates_z + 1, self._rls_updates_z)

            if int(_TUNE["shared_mat_id"]) and self.step_count >= 12:
                exc_z = self._rls_updates_z >= 4
                if int(np.sum(exc_z)) >= max(3, self.num_zones // 5):
                    w_exc = np.clip(self._rls_updates_z[exc_z].astype(np.float64), 1.0, 48.0)
                    for col_i in range(3):
                        ratios = self.rls_theta[exc_z, col_i] / np.maximum(self._rls_theta_geom[exc_z, col_i], 1e-6)
                        self._shared_mat_mult[col_i] = float(np.clip(_weighted_median(ratios, w_exc), 0.45, 2.2))
                    tgt_th0 = np.clip(
                        self._rls_theta_geom[:, :3] * self._shared_mat_mult[None, :],
                        self.rls_theta_min[:, :3],
                        self.rls_theta_max[:, :3],
                    )
                    self.rls_theta0[:, :3] = 0.95 * self.rls_theta0[:, :3] + 0.05 * tgt_th0
                    unexc = ~exc_z
                    if np.any(unexc):
                        self.rls_theta[unexc, :3] = np.clip(
                            0.90 * self.rls_theta[unexc, :3] + 0.10 * tgt_th0[unexc],
                            self.rls_theta_min[unexc, :3],
                            self.rls_theta_max[unexc, :3],
                        )

            self.c_air = self.rls_theta[:, 0] * 1.0e5
            self.g_am = self.rls_theta[:, 1] * 1.0e2
            self.u_ext = self.rls_theta[:, 2] * 10.0
            self.u_int = self.rls_theta[:, 3]
            self._refresh_adj_conductance()
            for ctrl in self.ahu_controllers:
                zi = ctrl["zone_indices"]
                ctrl["adj_sub"] = self.adj_g[np.ix_(zi, zi)].copy() if len(zi) > 0 else np.zeros((0, 0))

        # Stage 1c: Slow slab capacitance adaptation (C_mass) during quiet drift
        dt_m = x_prev_mass - ta_pred
        in_steady = np.abs(innov) < 1.5
        mask_m = (np.abs(dt_m) > 2.0) & (g2 < 120.0) & in_steady
        if np.any(mask_m):
            cm_dt_m = self.c_mass[mask_m] / DT_SEC
            denom_m = cm_dt_m + self.g_am[mask_m]
            dg_dcm = (self.g_am[mask_m] ** 2) / (denom_m ** 2 * DT_SEC)
            grad_cm = dt_m[mask_m] * dg_dcm / k_tot[mask_m]
            gm_norm = grad_cm * self.c_mass[mask_m]
            step_cm = np.clip(0.03 * innov[mask_m] * gm_norm / (gm_norm * gm_norm + 0.02), -0.04, 0.04)
            self.c_mass[mask_m] = np.clip(
                self.c_mass[mask_m] * (1.0 + step_cm),
                self.c_mass_min[mask_m],
                self.c_mass_max[mask_m],
            )

        self._qb_before_step = self.q_bias.copy()
        # Stage 1d: Damped, strictly bounded dual-timescale disturbance observer
        dq_bias = np.where(in_steady, 0.04 * k_base * innov, 0.0)
        decay_qb = np.where(g2 < 20.0, 0.96, 0.99)
        self.q_bias = np.clip(self.q_bias * decay_qb + dq_bias, -self.q_bias_limit, self.q_bias_limit)
        if np.all(g2 < 20.0):
            self.q_bias = (self.q_bias * 0.90).clip(-0.5 * self.q_bias_limit, 0.5 * self.q_bias_limit)

        same_sign = np.zeros(self.num_zones, dtype=bool)
        if int(_TUNE["fast_bias"]):
            self._consec_active = np.where(active_z & in_steady, self._consec_active + 1, 0)
            same_sign = (self._consec_active >= 2) & ((innov * self._prev_innov) > 0.0) & (np.abs(innov) > 0.03)
            if np.any(same_sign):
                extra_dq = np.where(same_sign, 0.14 * k_base * innov, 0.0)
                self.q_bias = np.clip(self.q_bias + extra_dq, -self.q_bias_limit, self.q_bias_limit)
            self._prev_innov = np.where(active_z, innov, 0.0)

        # Stage 2: Propagate filtered X_{k-1} -> true current state X_k via known action_{k-1}
        h1 = self.hist_km1
        if use_3r:
            ta_now, tm_now, te_now = self._step_3state_implicit(
                ta=self.x_lag_air,
                tm=self.x_lag_mass,
                te=self.x_lag_ext,
                oat=h1["oat"],
                q_int=h1["q_int"],
                g_air=h1["g_air"],
                t_sup=h1["t_sup"],
                q_rh=h1["q_rh"],
            )
            self.te_est = te_now
        else:
            ta_now, tm_now = self._step_2state_implicit(
                ta=self.x_lag_air,
                tm=self.x_lag_mass,
                oat=h1["oat"],
                q_int=h1["q_int"],
                g_air=h1["g_air"],
                t_sup=h1["t_sup"],
                q_rh=h1["q_rh"],
            )
        if int(_TUNE["fast_bias"]) and np.any(same_sign):
            ta_now = ta_now + np.where(same_sign, np.clip(0.35 * innov, -0.40, 0.40), 0.0)
        self.t_air_est = ta_now
        self.t_mass_est = tm_now

        if (int(_TUNE["temper_v9"]) or int(_TUNE["newsvendor_v9"])) and (not int(_TUNE["use_l2_bias"])):
            self._err_neg_ema = np.clip(
                np.where(active_z, 0.88 * self._err_neg_ema + 0.12 * np.maximum(0.0, -innov), self._err_neg_ema),
                0.01,
                1.2,
            )

        if int(_TUNE["use_l2_bias"]):
            self._err_neg_ema = np.where(
                active_z,
                0.88 * self._err_neg_ema + 0.12 * np.maximum(0.0, -innov),
                self._err_neg_ema,
            )
            self._err_neg_ema = np.clip(self._err_neg_ema, 0.01, 1.2)
            prev_qb = getattr(self, "_qb_before_step", None)
            if prev_qb is not None and np.all(g2 < 20.0) and np.any(prev_qb < 0.0):
                dq_term = (self.q_bias / 0.90) - (0.96 * prev_qb)
                gentle_qb = np.clip(0.988 * prev_qb + dq_term, -1.2 * self.q_bias_limit, 0.5 * self.q_bias_limit)
                self.q_bias = np.where(prev_qb < 0.0, gentle_qb, self.q_bias)
            c_lo_w = float(self.comfort_window[0])
            cold_miss = active_z & (t_meas < c_lo_w + 0.02) & (innov < -0.02)
            self._cold_miss_streak = np.where(cold_miss, self._cold_miss_streak + 1, 0)
            boost_m = (self._cold_miss_streak >= 2) & (np.abs(innov) < 1.5)
            if np.any(boost_m):
                extra_qb = np.where(boost_m, 0.25 * k_base * innov, 0.0)
                self.q_bias = np.clip(self.q_bias + extra_qb, -1.5 * self.q_bias_limit, self.q_bias_limit)
            if np.all(g2 < 20.0) or np.any(boost_m):
                if use_3r:
                    ta_n2, tm_n2, te_n2 = self._step_3state_implicit(
                        ta=self.x_lag_air, tm=self.x_lag_mass, te=self.x_lag_ext, oat=h1["oat"],
                        q_int=h1["q_int"], g_air=h1["g_air"], t_sup=h1["t_sup"], q_rh=h1["q_rh"],
                    )
                    self.te_est = te_n2
                else:
                    ta_n2, tm_n2 = self._step_2state_implicit(
                        ta=self.x_lag_air, tm=self.x_lag_mass, oat=h1["oat"],
                        q_int=h1["q_int"], g_air=h1["g_air"], t_sup=h1["t_sup"], q_rh=h1["q_rh"],
                    )
                if np.any(boost_m):
                    ta_n2 = ta_n2 + np.where(boost_m, np.clip(0.55 * innov, -0.50, 0.0), 0.0)
                self.t_air_est = ta_n2
                self.t_mass_est = tm_n2

    def _compute_pump_power(
        self, q_rh: np.ndarray, t_sup: np.ndarray, t_w: np.ndarray | float
    ) -> np.ndarray:
        """Exact water pump electrical power (W) matching pump.py & hot_water_system.py."""
        dt_coil = np.maximum(2.0, t_w - t_sup)
        fw = q_rh / (WATER_RHO_CP * dt_coil)
        tot_q = q_rh.sum(1)
        dp_bar = np.where(
            tot_q > 20.0,
            ((fw.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(0.005, self.dp_max),
            0.0,
        )
        return fw.sum(1) * dp_bar * PASCALS_PER_BAR / PUMP_EFFICIENCY

    def _boiler_storage_credit_w(
        self,
        zone_indices: np.ndarray,
        water_temp_now: float,
        oat_k: float,
        rem_heat_steps: int,
    ) -> float:
        """Return the marginal reheat power covered by surplus tank inventory."""
        tail_steps = max(0, rem_heat_steps - 1)
        reserve_temp = self.water_min
        background_draw = 0.0
        if self.hist_km1 is not None:
            previous_draw = self.hist_km1["q_rh"]
            background_draw = max(0.0, float(previous_draw.sum() - previous_draw[zone_indices].sum()))
            if tail_steps:
                previous_supply_temp = self.hist_km1["t_sup"]
                required = previous_supply_temp + previous_draw / (0.94 * HYDRAULIC_CAP_COEFF)
                reserve_temp = float(np.clip(required.max(), self.water_min, self.water_max))

        previous_setpoint = self.last_water_sp_cmd
        if previous_setpoint is None:
            previous_setpoint = self.water_min
        setpoint = max(self.water_min, min(water_temp_now, self.water_max, previous_setpoint))
        tank_w_per_k = BOILER_TANK_CAP_J_PER_K / DT_SEC
        tank_loss = BOILER_TANK_UA_W_PER_K * max(0.0, water_temp_now - oat_k)
        unavoidable_draw = background_draw + tank_loss
        forecast_draw = 0.50 * self.reheat_avg_w * tail_steps

        # The tank can supply more heat without firing until it reaches the
        # reference setpoint, and without using reserved energy until its post-
        # draw inventory reaches the predicted remaining demand. The first
        # limit reached makes any further draw cost one watt per watt.
        burner_headroom = tank_w_per_k * (water_temp_now - setpoint) - unavoidable_draw
        reserve_headroom = tank_w_per_k * (water_temp_now - reserve_temp) - unavoidable_draw - forecast_draw
        return max(0.0, min(burner_headroom, reserve_headroom))

    def _rollout_pre_ahu_batch(
        self,
        ctrl: dict[str, Any],
        ta_coast_traj: np.ndarray,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        tw0: float,
        unocc_steps: int,
        wait_specs: list[tuple[int, bool]],
        c_lo: float,
        c_hi: float,
        pre_margin: np.ndarray,
        ow_base: float,
    ) -> np.ndarray:
        """Vectorized evaluation of exact economic objective J across (W,) wait specs for one AHU."""
        w_cnt = len(wait_specs)
        zi = ctrl["zone_indices"]
        n_z = len(zi)
        if n_z == 0 or w_cnt == 0:
            return np.zeros(w_cnt, dtype=np.float64)

        use_3r = bool(int(_TUNE["obs_3r3c"]))
        ta0 = self.t_air_est[zi]
        tm0 = self.t_mass_est[zi]
        ta = np.broadcast_to(ta0, (w_cnt, n_z)).copy()
        tm = np.broadcast_to(tm0, (w_cnt, n_z)).copy()
        if use_3r:
            te0 = self.te_est[zi]
            te = np.broadcast_to(te0, (w_cnt, n_z)).copy()
            _, c_e_te_all, c_e_oat_all, alpha_e_all, beta_e_all, gamma_eo_all, has_ext_all = self._ext_coeffs()
            c_e_te_2d = c_e_te_all[zi][None, :]
            c_e_oat_z = c_e_oat_all[zi]
            alpha_e_2d = alpha_e_all[zi][None, :]
            beta_e_2d = beta_e_all[zi][None, :]
            gamma_eo_2d = gamma_eo_all[zi][None, :]
            has_ext_2d = has_ext_all[zi][None, :]
        tw = np.full(w_cnt, tw0, dtype=np.float64)

        adj_sub_t = ctrl["adj_sub"].T
        ca_dt = self.c_air[zi] / DT_SEC
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_z = g_m_eff[zi]
        gamma_z = gamma_m[zi]
        k_base_z = k_base[zi]
        inv_k_base_z = 1.0 / k_base_z
        u_ext_z = self.u_ext[zi]
        q_bias_z = self.q_bias[zi]
        area_z = self.zone_area[zi]

        ca_dt_2d = ca_dt[None, :]
        g_m_2d = g_m_z[None, :]
        gamma_2d = gamma_z[None, :]
        one_minus_gamma_2d = 1.0 - gamma_2d
        k_base_2d = k_base_z[None, :]

        cross_mask = np.ones(self.num_zones, dtype=bool)
        cross_mask[zi] = False
        has_cross = bool(cross_mask.any())
        adj_cross = self.adj_g[zi][:, cross_mask] if has_cross else None

        goal_lo = c_lo + pre_margin[zi]
        goal_hi = c_hi - pre_margin[zi]
        goal_lo_2d = goal_lo[None, :]
        goal_hi_2d = goal_hi[None, :]
        ta0_2d = ta0[None, :]
        def_lo_0 = np.maximum(0.0, goal_lo_2d - ta0_2d)
        def_hi_0 = np.maximum(0.0, ta0_2d - goal_hi_2d)
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)
        inv_nz = 1.0 / n_z

        wait_arr = np.array([w for w, _ in wait_specs], dtype=np.int32)
        ramp_arr = np.array([r for _, r in wait_specs], dtype=bool)
        # Exact arrival at s == unocc_steps (step before morning evaluation ends at 06:00)
        rem_ramp_arr = np.maximum(1, (unocc_steps + 1) - wait_arr).astype(np.float64)
        inv_pump_den = 3600.0 / (0.99 * VAV_REHEAT_KV)
        pump_coeff = PASCALS_PER_BAR / PUMP_EFFICIENCY
        inv_f_vav = 1.0 / VAV_MAX_FLOW

        total_j = np.zeros(w_cnt, dtype=np.float64)
        total_steps = unocc_steps + PRE_POST_HORIZON_STEPS
        n_occ_est = max(10, self.est_total_occ)
        q_int_off = area_z * 2.0 + q_bias_z
        q_int_occ = area_z * 10.0 + (1.5 * OCC_SENSIBLE_HEAT_W) + q_bias_z
        len_oat = len(oat_seq) - 1
        len_we = len(we_seq) - 1
        len_wh = len(wh_seq) - 1
        len_ct = len(ta_coast_traj) - 1
        min_wait = int(wait_arr.min())
        use_fw_tret = bool(int(_TUNE["fw_tret_pre_v9"]))
        f_prev_b = np.ones((w_cnt, n_z), dtype=np.float64)

        for s in range(total_steps):
            oat_s = float(oat_seq[s if s < len_oat else len_oat])
            we_s = float(we_seq[s if s < len_we else len_we])
            wh_s = float(wh_seq[s if s < len_wh else len_wh])
            q_cross = (adj_cross @ ta_coast_traj[s if s < len_ct else len_ct][cross_mask]) if has_cross else 0.0
            is_occ = s >= unocc_steps
            u_oat_term = (c_e_oat_z * oat_s) if use_3r else (u_ext_z * oat_s)
            base_env = (u_oat_term + q_cross + (q_int_occ if is_occ else q_int_off))[None, :]
            if use_3r:
                base_env = base_env + c_e_te_2d * te

            n_vec = ca_dt_2d * ta + g_m_2d * tm + (ta @ adj_sub_t) + base_env
            ta_free = n_vec * inv_k_base_z[None, :]
            tw_avail_s = self.water_max if self.is_ashp else np.minimum(self.water_max, tw + BOILER_HEAT_RATE_K_PER_STEP)

            if s < min_wait:
                ta_next = ta_free
            else:
                if is_occ:
                    t_lo_s = goal_lo_2d
                    t_hi_s = goal_hi_2d
                else:
                    frac = ((s - wait_arr + 1) / rem_ramp_arr).clip(0.0, 1.0)[:, None]
                    use_r = ramp_arr[:, None]
                    t_lo_s = np.where(use_r, ta0_2d + frac * def_lo_0, goal_lo_2d)
                    t_hi_s = np.where(use_r, ta0_2d - frac * def_hi_0, goal_hi_2d)

                need_h = ta_free < t_lo_s
                need_c = ta_free > t_hi_s
                act_z = need_h | need_c
                run_row = (s >= wait_arr) & act_z.any(1)

                if not run_row.any():
                    ta_next = ta_free
                else:
                    n_act_z = np.maximum(1, act_z.sum(1))
                    g_zone_cap = (AIR_RHO_CP * np.minimum(VAV_MAX_FLOW, AHU_MAX_FLOW / n_act_z))[:, None]

                    t_ret = ((f_prev_b * ta).sum(1) / np.maximum(f_prev_b.sum(1), 1e-6)) if use_fw_tret else (ta.sum(1) * inv_nz)
                    t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_h = np.minimum(self.sup_air_max, t_mix_cap)
                    t_sup_c = np.maximum(self.sup_air_min, np.minimum(t_mix_cap, 286.0))
                    can_econ = (t_ret - oat_s) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
                    r_c = np.where(
                        can_econ & (t_sup_c < t_mix_cap),
                        ((t_sup_c - oat_s) / np.maximum(t_ret - oat_s, 1e-6)).clip(0.0, MAX_RECIRCULATION),
                        MAX_RECIRCULATION,
                    )
                    t_mix_c = r_c * t_ret + (1.0 - r_c) * oat_s

                    dom_cool = need_c.sum(1) > need_h.sum(1)
                    t_sup = np.where(dom_cool, t_sup_c, t_sup_h)[:, None]
                    r_use = np.where(dom_cool, r_c, MAX_RECIRCULATION)
                    t_mix = np.where(dom_cool, t_mix_c, t_mix_cap)

                    t_w_avail = (
                        np.full((w_cnt, 1), self.water_max, dtype=np.float64)
                        if self.is_ashp
                        else tw.clip(self.water_min, self.water_max)[:, None]
                    )
                    q_hyd = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup)

                    g_c = np.where(
                        need_c & (t_sup < t_hi_s - 0.1),
                        k_base_2d * (ta_free - t_hi_s) / np.maximum(0.15, t_hi_s - t_sup),
                        0.0,
                    )
                    q_h_def = np.maximum(0.0, k_base_2d * (t_lo_s - ta_free))
                    free_h = need_h & (t_sup > t_lo_s + 0.15)
                    g_h_free = np.where(free_h, q_h_def / np.maximum(0.15, t_sup - t_lo_s), 0.0)
                    g_h_coil = np.where(need_h & (~free_h), q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo_s), 0.0)
                    g_h_cap = np.maximum(60.0, q_hyd / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup))
                    g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

                    g_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
                    f_raw = g_raw * (1.0 / AIR_RHO_CP)
                    f_max_act = f_raw.max(1)
                    f_min_s = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_act))[:, None]
                    f_req = np.maximum(f_min_s, f_raw)
                    f_act = f_req * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_req.sum(1, keepdims=True), 1e-6))
                    if use_fw_tret:
                        f_prev_b = np.where(run_row[:, None], f_act, f_prev_b)
                    g_act = AIR_RHO_CP * f_act
                    f_ahu = f_act.sum(1)

                    q_rh_need = np.maximum(0.0, (k_base_2d + g_act) * t_lo_s - n_vec - g_act * t_sup)
                    q_rh_need = np.where(need_h, q_rh_need, np.where(g_act * t_sup + n_vec < (k_base_2d + g_act) * t_lo_s, q_rh_need, 0.0))
                    q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup), q_hyd)
                    q_rh = q_rh_need.clip(0.0, q_rh_cap)

                    ta_act = (n_vec + q_rh + g_act * t_sup) / (k_base_2d + g_act)
                    ta_next = np.where(run_row[:, None], ta_act, ta_free)

                    p_f = (MAX_STATIC_PRESSURE_PA * (f_act.max(1) * inv_f_vav) ** 2).clip(MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
                    p_fan = f_ahu * p_f * (2.0 - r_use) / FAN_EFFICIENCY
                    p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix - t_sup[:, 0]) / COOLING_COP
                    q_gas = q_rh.sum(1)
                    dt_c = np.maximum(2.0, t_w_avail - t_sup)
                    fw = q_rh / (WATER_RHO_CP * dt_c)
                    dp_b = np.where(q_gas > 20.0, ((fw.max(1) * inv_pump_den) ** 2).clip(0.005, self.dp_max), 0.0)
                    p_pump = fw.sum(1) * dp_b * pump_coeff
                    step_eng = we_s * (p_fan + p_chill + p_pump) + wh_s * q_gas
                    total_j += np.where(run_row, step_eng, 0.0)

            tm_next = one_minus_gamma_2d * tm + gamma_2d * ta_next
            if use_3r:
                te = np.where(has_ext_2d, alpha_e_2d * ta_next + beta_e_2d * te + gamma_eo_2d * oat_s, ta_next)
            if not self.is_ashp:
                tw = tw_avail_s

            if is_occ:
                k_occ = s - unocc_steps
                p_occ = 1.0 - (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** (n_occ_est * (k_occ + 1))
                dev = np.maximum(0.0, np.maximum(c_lo - ta_next, ta_next - c_hi))
                reg_2d = dev * 0.2 if dev.max() <= 5.0 else np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
                total_j += (p_occ * ow_base) * reg_2d.sum(1)

            ta = ta_next
            tm = tm_next

        oat_end = float(oat_seq[-1])
        we_end = float(we_seq[-1])
        eta_air = ca_dt / k_base_z
        cm_dt = self.c_mass[zi] / DT_SEC
        frac_keep = self.g_am[zi] / np.maximum(self.g_am[zi] + u_ext_z, 1.0)
        eta_mass = frac_keep * eta_air
        if oat_end > c_hi:
            d_ta_c = np.maximum(0.0, ta0_2d - np.maximum(ta, c_lo))
            d_tm_c = np.maximum(0.0, tm0[None, :] - np.maximum(tm, c_lo))
            total_j -= (we_end / COOLING_COP) * ((eta_air * ca_dt)[None, :] * d_ta_c + (eta_mass * cm_dt)[None, :] * d_tm_c).sum(1)

        dev_end = np.maximum(0.0, np.maximum(c_lo - ta, ta - c_hi))
        if dev_end.max() > 1e-4:
            n_rec = np.minimum(48.0, dev_end / 0.15)
            reg_end = dev_end * 0.2 if dev_end.max() <= 5.0 else np.where(dev_end <= 5.0, dev_end * 0.2, 1.0 + ((dev_end - 5.0) * 0.2) ** 2)
            total_j += ow_base * (0.5 * n_rec * reg_end).sum(1)

        return total_j

    def _rollout_pre_ahu_branch(
        self,
        ctrl: dict[str, Any],
        ta_coast_traj: np.ndarray,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        tw0: float,
        unocc_steps: int,
        wait_steps: int,
        c_lo: float,
        c_hi: float,
        pre_margin: np.ndarray,
        ow_base: float,
        use_ramp: bool = True,
    ) -> float:
        """Evaluate exact economic objective J for one AHU from now through 06:00 + 90 min."""
        return float(
            self._rollout_pre_ahu_batch(
                ctrl, ta_coast_traj, oat_seq, we_seq, wh_seq,
                tw0, unocc_steps, [(wait_steps, use_ramp)],
                c_lo, c_hi, pre_margin, ow_base,
            )[0]
        )

    @staticmethod
    def _norm_ppf(p_upper: np.ndarray) -> np.ndarray:
        """Fast normal inverse CDF z = Phi^{-1}(p_upper) for p_upper in [0.54, 0.98]."""
        rho = np.clip(1.0 - p_upper, 0.01, 0.48)
        t = np.sqrt(-2.0 * np.log(rho))
        num = 2.515517 + 0.802853 * t + 0.010328 * t * t
        den = 1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
        return np.maximum(0.05, t - num / den)

    def _run_htc_dp_planner(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        comfort_end: bool,
        oat_day_max: float,
    ) -> dict[int, float]:
        """Tier 3: Pure-physics Horizon-to-Close 15-min macro-step DP slab target per AHU.

        Solves a lightweight 1D backward DP over aggregated AHU slab temperature T_m up to
        the end of the next occupied shift (19:00), incorporating ventilation-aware marginal
        gas cost, TOU electricity tariff, hourly carbon intensity, and diurnal OAT forecast.
        Returns a mapping {ahu_idx: recommended_target_shift_K} (bounded inside [-0.6, +0.6] K).
        """
        cache = self._htc_cache
        if (
            cache
            and cache.get("comfort_end") == comfort_end
            and (self.step_count - int(cache.get("step", -999))) < 3
        ):
            return cache.get("shifts", {})

        shifts: dict[int, float] = {}
        try:
            c_lo, c_hi = self.comfort_window
            is_wd = day_i < 5
            if not is_wd:
                self._htc_cache = {"step": self.step_count, "comfort_end": comfort_end, "shifts": shifts}
                return shifts

            hours_to_close = (self.evening_start_hour - hour_f) if hour_f < self.evening_start_hour else 0.0
            n_macro = min(48, max(2, int(round(hours_to_close * 4.0))))
            if n_macro < 2:
                self._htc_cache = {"step": self.step_count, "comfort_end": comfort_end, "shifts": shifts}
                return shifts

            dt_macro = 900.0  # 15 minutes
            oat_5m = self._forecast_oat_seq(oat_k, n_macro * 3, max_delta=10.0)
            oat_m = oat_5m[1::3][:n_macro]
            we_m = np.empty(n_macro, dtype=np.float64)
            wh_m = np.empty(n_macro, dtype=np.float64)
            occ_m = np.zeros(n_macro, dtype=np.float64)
            for k in range(n_macro):
                h_k = (hour_f + (k + 0.5) * 0.25) % 24.0
                d_k = (day_i + int((hour_f + (k + 0.5) * 0.25) // 24.0)) % 7
                we_m[k], wh_m[k] = self._energy_weights(h_k, d_k < 5, float(oat_m[k]))
                if d_k < 5 and self.morning_start_hour <= h_k < self.evening_start_hour:
                    occ_m[k] = 1.0

            grid_tm = np.linspace(c_lo - 2.0, c_hi + 1.5, 25, dtype=np.float64)
            n_g = len(grid_tm)
            act_fracs = np.array([-1.0, -0.45, 0.0, 0.45, 1.0], dtype=np.float64)

            for ctrl in self.ahu_controllers:
                ai = ctrl["ahu_idx"]
                zi = ctrl["zone_indices"]
                if len(zi) == 0:
                    continue
                c_m_tot = float(np.sum(self.c_mass[zi]))
                g_am_tot = float(np.sum(self.g_am[zi]))
                u_ext_tot = float(np.sum(self.u_ext[zi]))
                q_cap_w = float(len(zi)) * 6500.0
                g_eff = (g_am_tot * u_ext_tot) / max(g_am_tot + u_ext_tot, 1.0)
                alpha_m = dt_macro / max(c_m_tot, 1.0e5)
                q_grid = act_fracs[None, :] * q_cap_w  # (1, A)

                V = np.zeros(n_g, dtype=np.float64)
                best_act_0 = np.zeros(n_g, dtype=np.int32)
                for k in range(n_macro - 1, -1, -1):
                    oat_s = float(oat_m[k])
                    we_s = float(we_m[k])
                    wh_s = float(wh_m[k])
                    is_occ_s = occ_m[k] > 0.5
                    # Ventilation-aware marginal gas efficiency factor (30% mandatory fresh air)
                    vent_ratio = 0.30 * max(0.0, c_lo - oat_s) / max(3.0, VAV_MAX_DISCHARGE_K - c_lo)
                    wh_eff = wh_s * (1.0 + min(1.2, vent_ratio))
                    wc_eff = we_s / COOLING_COP * (1.0 + 0.30 * max(0.0, oat_s - c_hi) / 10.0)

                    q_loss = g_eff * (grid_tm[:, None] - oat_s)
                    tm_next = np.clip(grid_tm[:, None] + alpha_m * (q_grid - q_loss), grid_tm[0], grid_tm[-1])
                    eng = np.where(q_grid >= 0.0, wh_eff * q_grid, wc_eff * (-q_grid)) * 3.0
                    if is_occ_s:
                        dev = np.maximum(0.0, np.maximum(c_lo - tm_next, tm_next - c_hi))
                        pen = 0.6 * (dev / 5.0) * 3.0
                    else:
                        pen = 0.0
                    v_next = np.interp(tm_next, grid_tm, V)
                    tot_c = eng + pen + v_next
                    best_i = np.argmin(tot_c, axis=1)
                    V = tot_c[np.arange(n_g), best_i]
                    if k == 0:
                        best_act_0 = best_i

                tm_cur = float(np.mean(self.t_mass_est[zi]))
                idx_cur = int(np.argmin(np.abs(grid_tm - tm_cur)))
                a0 = float(act_fracs[best_act_0[idx_cur]])
                if math.isfinite(a0):
                    # Positive a0 -> preheat/bank warmth (+shift); negative a0 -> precool/bank cool (-shift)
                    shifts[ai] = float(np.clip(0.35 * a0, -0.40, 0.40))
        except Exception:
            shifts = {}

        self._htc_cache = {"step": self.step_count, "comfort_end": comfort_end, "shifts": shifts}
        return shifts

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
        w_elec: float,
        w_heat: float,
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

        p_hol_now = 0.0
        if int(_TUNE["fast_holiday_bayes"]):
            if comfort_now and (not self.workday_seen_occ):
                pi_hol = 0.0385
                n_occ_eff = max(12, self.observed_peak_occ if self.observed_peak_occ > 0 else 2 * self.num_zones)
                m_trials = max(0, self.workday_zero_occ_steps - 1)
                if m_trials >= 1:
                    lik_work = (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** (m_trials * n_occ_eff)
                    p_hol_now = pi_hol / max(pi_hol + (1.0 - pi_hol) * lik_work, 1e-12)
                empty_holiday = (
                    (m_trials >= 2)
                    and (p_hol_now >= 0.88)
                    and (hour_f >= self.morning_start_hour + 0.14)
                )
            else:
                empty_holiday = False
        elif int(_TUNE["ood_v9"]):
            if comfort_now and (not self.workday_seen_occ):
                pi_hol = 0.0385
                n_occ_eff = max(8, self.est_total_occ)
                m_trials = max(0, self.workday_zero_occ_steps - 1)
                if m_trials >= 1:
                    lik_work = (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** (m_trials * n_occ_eff)
                    p_hol_now = pi_hol / max(pi_hol + (1.0 - pi_hol) * lik_work, 1e-12)
                empty_holiday = (
                    (m_trials >= 2)
                    and (p_hol_now >= 0.92)
                    and (hour_f >= self.morning_start_hour + 0.16)
                )
            else:
                empty_holiday = False
        else:
            empty_holiday = (
                comfort_now
                and (not self.workday_seen_occ)
                and (
                    self.workday_zero_occ_steps
                    >= (3 if (self.est_total_occ >= 45 and int(_TUNE["hol_steps"]) == 4) else int(_TUNE["hol_steps"]))
                )
                and (hour_f >= self.morning_start_hour + 0.25)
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
        if -60.0 < mins_to_morning < 0.0:
            mins_to_morning = 0.0
        c_lo_w, _ = self.comfort_window
        cold_z = np.maximum(0.0, c_lo_w - self.t_air_est)
        cold_def = float(cold_z.max())
        dyn_w = (
            min(150.0, max(75.0, math.ceil(cold_def / 0.85) * 5.0 + 15.0))
            if (is_weekday_now and cold_def > 5.0)
            else PRE_MAX_WINDOW_MIN
        )
        cold_ext = is_weekday_now and ((mins_to_morning <= 60.0 and comfort_soon) or cold_def > 12.0)
        eff_max_win = max(120.0, dyn_w) if cold_ext else PRE_MAX_WINDOW_MIN
        eff_boiler_win = (dyn_w + 45.0) if cold_ext else PRE_BOILER_WINDOW_MIN

        respect_soon = (self.comfort_soon_idx is None) or (mins_to_morning > 60.0) or comfort_soon
        if not int(_TUNE["ood_v9"]):
            respect_soon = respect_soon or (cold_def > 12.0)

        in_pre_morning_window = (
            (not comfort_end)
            and is_weekday_now
            and (0.0 < mins_to_morning <= eff_boiler_win)
            and respect_soon
        )
        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )
        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)

        def_lo, def_hi = self.comfort_window if comfort_end else self.eco_window
        band_lo, band_hi = self._read_custom_zone_bands(obs, def_lo, def_hi, comfort_end)

        thaw_on = bool(int(_TUNE["thaw_v9"]))
        thaw_win = float(_TUNE["thaw_win"])
        thaw_tau = float(_TUNE["thaw_tau"])
        thaw_zone = float(_TUNE["thaw_zone"])
        blr_early = False
        is_pre_mon_eve = (day_i == 6) and (hour_f >= 22.0)

        if (
            thaw_on
            and (not comfort_end)
            and (is_weekday_now or is_pre_mon_eve)
            and (not empty_holiday)
            and (not early_departed)
            and (cold_def > 12.0)
        ):
            if is_weekday_now and hour_f < self.morning_start_hour:
                mins_to_thaw_m = (self.morning_start_hour - hour_f) * 60.0
            elif is_pre_mon_eve:
                mins_to_thaw_m = (24.0 - hour_f + self.morning_start_hour) * 60.0
            else:
                mins_to_thaw_m = 9999.0

            soon_ok_thaw = (not int(_TUNE["ood_v9"])) or (self.comfort_soon_idx is None) or (mins_to_thaw_m > 60.0) or comfort_soon
            if soon_ok_thaw and 0.0 < mins_to_thaw_m <= thaw_win + 80.0:
                e_air_z = self.c_air * cold_z
                e_mass_z = self.c_mass * np.maximum(0.0, (c_lo_w - 1.5) - self.t_mass_est)
                e_need_z = e_air_z + 0.85 * e_mass_z
                t_mix_ref = MAX_RECIRCULATION * 290.0 + (1.0 - MAX_RECIRCULATION) * oat_k
                t_mid_z = 0.5 * (np.minimum(self.t_air_est, c_lo_w) + c_lo_w)
                q_hyd_max = HYDRAULIC_CAP_COEFF * max(10.0, self.water_max - t_mix_ref)
                q_air_max = AIR_RHO_CP * VAV_MAX_FLOW * np.maximum(2.0, VAV_MAX_DISCHARGE_K - t_mid_z)
                q_coil_net = np.minimum(
                    q_hyd_max * np.maximum(0.15, (VAV_MAX_DISCHARGE_K - t_mid_z) / max(1.0, VAV_MAX_DISCHARGE_K - t_mix_ref)),
                    q_air_max,
                )
                q_net_z = np.maximum(2500.0, 0.85 * q_coil_net - self.u_ext * np.maximum(0.0, t_mid_z - oat_k))
                tau_rec_min = (e_need_z / q_net_z) / 60.0
                max_tau_rec = float(tau_rec_min.max())

                blr_early = bool((not self.is_ashp) and (cold_def > 16.0) and (max_tau_rec > thaw_tau))

                if (cold_def > 16.0) and (150.0 < mins_to_thaw_m <= thaw_win):
                    ahu_modes_th: list[str] = []
                    miss_h_th = np.zeros(self.num_zones, dtype=bool)
                    eco_lo = float(self.eco_window[0])
                    t_th = np.full(self.num_zones, eco_lo, dtype=np.float64)
                    max_urg_th = 0.0
                    for ctrl in self.ahu_controllers:
                        zi = ctrl["zone_indices"]
                        if len(zi) > 0:
                            ahu_tau = float(tau_rec_min[zi].max())
                            ahu_cmax = float(cold_z[zi].max())
                            if (ahu_tau > thaw_tau) and (ahu_cmax > 16.0) and (ahu_tau >= 0.65 * mins_to_thaw_m):
                                ahu_modes_th.append("PRE_ACTIVE")
                                max_urg_th = max(max_urg_th, ahu_tau / max(mins_to_thaw_m, 1.0))
                                miss_h_th[zi] = (tau_rec_min[zi] > 150.0) & (cold_z[zi] > thaw_zone)
                                t_th[zi] = np.where(miss_h_th[zi], c_lo_w, eco_lo)
                            else:
                                ahu_modes_th.append("PRE_WAIT")
                        else:
                            ahu_modes_th.append("PRE_WAIT")

                    if any(am == "PRE_ACTIVE" for am in ahu_modes_th) and bool(miss_h_th.any()):
                        steps_to_6am = max(1, int(math.ceil(mins_to_thaw_m / 5.0)))
                        ow_base = 0.6 / max(1, self.num_zones)
                        oat_th = self._forecast_oat_seq(oat_k, 1, max_delta=4.0)
                        we_th, wh_th = self._future_tariff_seq(hour_f, day_i, oat_th)
                        low_p_th = float(_TUNE["thaw_p"])
                        if int(_TUNE["thaw_ramp_v9"]):
                            urg_f = float(np.clip((max_urg_th - 0.85) / 0.55, 0.0, 1.0))
                            low_p_th = low_p_th + urg_f * (900.0 - low_p_th)
                        return {
                            "mode": "PRE_ACTIVE",
                            "ahu_modes": ahu_modes_th,
                            "comfort_end": False,
                            "band_lo": t_th,
                            "band_hi": band_hi,
                            "occ_weight": np.where(miss_h_th, ow_base * 6.0, 0.0),
                            "target_lo": t_th,
                            "target_hi": band_hi,
                            "need_boiler_prewarm": blr_early,
                            "prewarm_water_sp": self.water_max if blr_early else self.water_min,
                            "rem_occ_steps": steps_to_6am,
                            "rem_day_heat_steps": steps_to_6am + 156,
                            "horizon_steps": 2,
                            "oat_k": oat_k,
                            "hour_f": hour_f,
                            "day_i": day_i,
                            "w_elec": w_elec,
                            "w_heat": w_heat,
                            "oat_day_max": oat_day_max,
                            "is_cold_all_day": is_cold_all_day,
                            "oat_seq": oat_th,
                            "we_seq": we_th,
                            "wh_seq": wh_th,
                            "low_p_cap": low_p_th,
                        }

        if (not comfort_end and not in_pre_morning_window) or empty_holiday or early_departed:
            return {
                "mode": "IDLE",
                "ahu_modes": ["IDLE"] * self.num_ahus,
                "comfort_end": False,
                "band_lo": band_lo,
                "band_hi": band_hi,
                "occ_weight": np.zeros(self.num_zones, dtype=np.float64),
                "target_lo": band_lo,
                "target_hi": band_hi,
                "need_boiler_prewarm": blr_early,
                "prewarm_water_sp": self.water_max if blr_early else self.water_min,
                "rem_occ_steps": 0,
                "rem_day_heat_steps": 0,
                "horizon_steps": 1,
                "oat_k": oat_k,
                "hour_f": hour_f,
                "day_i": day_i,
                "w_elec": w_elec,
                "w_heat": w_heat,
                "oat_day_max": oat_day_max,
                "is_cold_all_day": is_cold_all_day,
            }

        if in_pre_morning_window:
            steps_to_6am = max(1, int(math.ceil(mins_to_morning / 5.0)))
            unocc_steps = max(0, steps_to_6am - 2)
            unocc_cold = max(0, steps_to_6am - 1)
            coast_steps = steps_to_6am
            day_occ_steps = max(1, int(round((self.evening_start_hour - self.morning_start_hour) * 12.0)))
            rem_day_heat_steps = unocc_steps + day_occ_steps
            c_lo, c_hi = self.comfort_window
            if int(_TUNE["newsvendor_v9"]):
                pre_margin = np.clip(
                    np.maximum(1.25 * self.err_ema, 1.55 * self._err_neg_ema),
                    0.10,
                    float(_TUNE["margin_max"]),
                )
            else:
                pre_margin = np.clip(1.25 * self.err_ema, 0.08, float(_TUNE["margin_max"]))

            n_pre_tot = max(unocc_steps, unocc_cold) + PRE_POST_HORIZON_STEPS
            oat_pre_seq = self._forecast_oat_seq(oat_k, n_pre_tot, max_delta=8.0)
            we_pre_seq, wh_pre_seq = self._future_tariff_seq(hour_f, day_i, oat_pre_seq)

            ta_coast_traj = np.empty((coast_steps + 1, self.num_zones), dtype=np.float64)
            ta_c = self.t_air_est.copy()
            tm_c = self.t_mass_est.copy()
            te_c = self.te_est.copy()
            ta_coast_traj[0] = ta_c
            q_int_off = self.zone_area * 2.0
            zeros_z = np.zeros(self.num_zones, dtype=np.float64)
            use_3r_pre = bool(int(_TUNE["obs_3r3c"]))
            for s in range(coast_steps):
                oat_cs = float(oat_pre_seq[min(s, len(oat_pre_seq) - 1)])
                if use_3r_pre:
                    ta_c, tm_c, te_c = self._step_3state_implicit(
                        ta_c, tm_c, te_c, oat_cs, q_int_off, zeros_z, ta_c, zeros_z
                    )
                else:
                    ta_c, tm_c = self._step_2state_implicit(
                        ta_c, tm_c, oat_cs, q_int_off, zeros_z, ta_c, zeros_z
                    )
                ta_coast_traj[s + 1] = ta_c

            heat_mask = ta_c < (c_lo + pre_margin)
            cool_mask = ta_c > (c_hi - pre_margin)
            need_heat = bool(heat_mask.any())

            g_m_eff, gamma_m_all, k_base = self._implicit_coeffs()
            def_k = np.maximum(0.0, (c_lo + pre_margin) - ta_c)
            t_mix_6 = MAX_RECIRCULATION * c_lo + (1.0 - MAX_RECIRCULATION) * float(oat_pre_seq[min(coast_steps - 1, len(oat_pre_seq) - 1)])
            t_sup_6 = min(self.sup_air_max, t_mix_6)
            q_6am = np.where(heat_mask, k_base * def_k, 0.0)
            tw_6_zones = t_sup_6 + q_6am / (0.90 * HYDRAULIC_CAP_COEFF)
            target_tw_6am = float(
                np.clip(
                    float(tw_6_zones.max()) if need_heat else self.water_min,
                    self.water_min,
                    self.water_max,
                )
            )
            steps_boiler_warm = (
                0.0
                if (self.is_ashp or not need_heat)
                else max(0.0, (target_tw_6am - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP)
            )

            ow_base = 0.6 / max(1, self.num_zones)
            ahu_modes: list[str] = []
            miss_h = np.zeros(self.num_zones, dtype=bool)
            miss_c = np.zeros(self.num_zones, dtype=bool)
            goal_lo = c_lo + pre_margin
            goal_hi = c_hi - pre_margin
            pre_t_lo = goal_lo.copy()
            pre_t_hi = goal_hi.copy()

            we_peak_13, _ = self._energy_weights(13.0, True, oat_k)
            ca_dt = self.c_air / DT_SEC
            cm_dt = self.c_mass / DT_SEC
            eta_air = ca_dt / k_base
            frac_keep = self.g_am / np.maximum(self.g_am + self.u_ext, 1.0)
            use_cold_mw = cold_ext and (
                (mins_to_morning <= 60.0 and comfort_soon)
                or (cold_def > 12.0 and mins_to_morning <= dyn_w)
            )

            ahu_p_caps_pre: list[float | None] = [None] * self.num_ahus
            eco_lo_pre = float(self.eco_window[0])
            t_mix_r_pre = MAX_RECIRCULATION * 290.0 + (1.0 - MAX_RECIRCULATION) * oat_k
            q_hyd_pre = HYDRAULIC_CAP_COEFF * max(10.0, self.water_max - t_mix_r_pre)
            for ctrl in self.ahu_controllers:
                ai = ctrl["ahu_idx"]
                zi = ctrl["zone_indices"]
                if len(zi) == 0:
                    ahu_modes.append("PRE_WAIT")
                    continue

                ahu_m = "PRE_WAIT"
                ahu_has_heat = bool(heat_mask[zi].any())
                if (mins_to_morning <= eff_max_win) and (ahu_has_heat or cool_mask[zi].any()):
                    if ahu_has_heat:
                        if use_cold_mw:
                            w_cands = [w for w in (1, 2, 3, 5, 8) if w <= unocc_cold]
                            if not w_cands:
                                w_cands = [1]
                            specs = [(0, True), (0, False)] + [(w, False) for w in w_cands]
                            jv = self._rollout_pre_ahu_batch(
                                ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                water_temp_now, unocc_cold, specs, c_lo, c_hi, pre_margin, ow_base,
                            )
                            j_start = float(min(jv[0], jv[1]))
                            j_wait = float(jv[2:].min())
                            ahu_cold = float(np.maximum(0.0, c_lo - self.t_air_est[zi]).max())
                            pick_full = (steps_to_6am <= 1) or ((ahu_cold > 12.5) and (jv[1] <= jv[0]))
                            if int(_TUNE["v11_lean_preheat"]):
                                force_cold = (ahu_cold > 7.0) and (
                                    steps_to_6am <= max(6, int(math.ceil(ahu_cold * 0.90)))
                                )
                            else:
                                force_cold = (cold_def > 7.0) and (
                                    steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90)))
                                )
                            should_start = (j_start <= j_wait) or force_cold
                        else:
                            if unocc_steps > 0:
                                specs = [(0, False), (1, False), (0, True), (1, True)]
                                jv = self._rollout_pre_ahu_batch(
                                    ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                    water_temp_now, unocc_steps, specs, c_lo, c_hi, pre_margin, ow_base,
                                )
                                j_start = float(min(jv[0], jv[2]))
                                j_wait = float(min(jv[1], jv[3]))
                                pick_full = jv[0] <= jv[2]
                            else:
                                jv = self._rollout_pre_ahu_batch(
                                    ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                    water_temp_now, unocc_steps, [(0, False), (1, False)],
                                    c_lo, c_hi, pre_margin, ow_base,
                                )
                                j_start = float(jv[0])
                                j_wait = float(jv[1])
                                pick_full = False
                            should_start = j_start < j_wait
                    else:
                        jv = self._rollout_pre_ahu_batch(
                            ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                            water_temp_now, unocc_steps, [(0, False), (1, False)],
                            c_lo, c_hi, pre_margin, ow_base,
                        )
                        pick_full = False
                        should_start = jv[0] < jv[1]

                    if should_start:
                        ahu_m = "PRE_ACTIVE"
                        miss_h[zi] = heat_mask[zi]
                        miss_c[zi] = cool_mask[zi]
                        if pick_full:
                            pre_t_lo[zi] = goal_lo[zi]
                            pre_t_hi[zi] = goal_hi[zi]
                        else:
                            frac = 1.0 if (steps_to_6am <= 1 and ahu_has_heat) else min(1.0, 1.0 / max(1, steps_to_6am))
                            pre_t_lo[zi] = self.t_air_est[zi] + frac * np.maximum(0.0, goal_lo[zi] - self.t_air_est[zi])
                            pre_t_hi[zi] = self.t_air_est[zi] - frac * np.maximum(0.0, self.t_air_est[zi] - goal_hi[zi])
                        if ahu_has_heat and steps_to_6am == 1:
                            pre_t_lo[zi] = np.maximum(pre_t_lo[zi], goal_lo[zi])

                        if (
                            (int(_TUNE["pre_tau_gate"]) or int(_TUNE["staggered_preheat"]))
                            and ahu_has_heat
                            and steps_to_6am > 2
                            and mins_to_morning > 10.0
                            and (oat_k >= 220.0 if int(_TUNE["v11_lean_preheat"]) else oat_k >= 263.0)
                        ):
                            ta_z_s = self.t_air_est[zi]
                            tm_z_s = self.t_mass_est[zi]
                            cold_zz_s = np.maximum(0.0, c_lo - ta_z_s)
                            if float(cold_zz_s.max()) > 0.2:
                                t_mid_zs = 0.5 * (np.minimum(ta_z_s, c_lo) + c_lo)
                                q_air_zs = AIR_RHO_CP * VAV_MAX_FLOW * np.maximum(2.0, VAV_MAX_DISCHARGE_K - t_mid_zs)
                                q_coil_zs = np.minimum(
                                    q_hyd_pre * np.maximum(0.15, (VAV_MAX_DISCHARGE_K - t_mid_zs) / max(1.0, VAV_MAX_DISCHARGE_K - t_mix_r_pre)),
                                    q_air_zs,
                                )
                                q_net_zs = np.maximum(2500.0, 0.85 * q_coil_zs - self.u_ext[zi] * np.maximum(0.0, t_mid_zs - oat_k))
                                e_need_zs = self.c_air[zi] * cold_zz_s + 0.35 * self.c_mass[zi] * np.maximum(0.0, (c_lo - 2.0) - tm_z_s)
                                tau_zs = (e_need_zs / q_net_zs) / 60.0
                                eff_mins_s = max(mins_to_morning - 5.0, 5.0)
                                keep_stag = heat_mask[zi] & ((tau_zs >= 0.70 * eff_mins_s) | (cold_zz_s > 6.0))
                                if not bool(keep_stag.any()):
                                    ahu_m = "PRE_WAIT"
                                    miss_h[zi] = False
                                else:
                                    miss_h[zi] = keep_stag
                                    pre_t_lo[zi] = np.where(keep_stag, pre_t_lo[zi], eco_lo_pre)

                if ahu_m == "PRE_WAIT" and (not need_heat) and oat_k < float(self.t_air_est[zi].mean()) - 1.5:
                    ta_z = self.t_air_est[zi]
                    tm_z = self.t_mass_est[zi]
                    fmax_nf = VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)
                    t_floor = np.maximum(c_lo + pre_margin[zi], oat_k + 0.5)
                    warm_z = ta_z > t_floor + 0.15
                    if warm_z.any():
                        g_want = np.where(
                            warm_z,
                            ca_dt[zi] * np.maximum(0.0, ta_z - t_floor) / np.maximum(1.2, ta_z - oat_k),
                            0.0,
                        )
                        d_nf = ((g_want / AIR_RHO_CP) / max(fmax_nf, 1e-4)).clip(VAV_MIN_DAMPER, 0.85)
                        f_unr = d_nf * fmax_nf
                        f_act = f_unr * min(1.0, AHU_MAX_FLOW / max(float(f_unr.sum()), 1e-6))
                        g_act = AIR_RHO_CP * f_act
                        q_inter_z = self.adj_g[zi] @ self.t_air_est
                        if int(_TUNE["obs_3r3c"]):
                            _, c_e_te_nf, c_e_oat_nf, _, _, _, _ = self._ext_coeffs()
                            q_ext_nf = c_e_te_nf[zi] * self.te_est[zi] + c_e_oat_nf[zi] * oat_k
                        else:
                            q_ext_nf = self.u_ext[zi] * oat_k
                        n_vec = ca_dt[zi] * ta_z + g_m_eff[zi] * tm_z + q_ext_nf + q_inter_z + q_int_off[zi] + self.q_bias[zi]
                        ta_fl = (n_vec + g_act * oat_k) / (k_base[zi] + g_act)
                        tm_fl = (1.0 - gamma_m_all[zi]) * tm_z + gamma_m_all[zi] * ta_fl
                        ta_no = n_vec / k_base[zi]
                        tm_no = (1.0 - gamma_m_all[zi]) * tm_z + gamma_m_all[zi] * ta_no

                        d_ta = np.maximum(0.0, ta_no - ta_fl)
                        d_tm = np.maximum(0.0, tm_no - tm_fl)
                        dq_stored = float((
                            ca_dt[zi] * d_ta * eta_air[zi]
                            + cm_dt[zi] * d_tm * frac_keep[zi] * eta_air[zi]
                        ).sum())
                        val_saved = (we_peak_13 / COOLING_COP) * dq_stored
                        fan_cost = w_elec * float(f_act.sum()) * MIN_STATIC_PRESSURE_PA * 2.0 / FAN_EFFICIENCY
                        if val_saved > fan_cost and np.all(ta_fl >= c_lo + pre_margin[zi]):
                            ahu_m = "NIGHT_FLUSH"

                if (
                    int(_TUNE["tou_precool"])
                    and ahu_m == "PRE_WAIT"
                    and (not need_heat)
                    and oat_day_max > (c_hi + 2.0)
                    and oat_k >= float(self.t_air_est[zi].mean()) - 1.5
                    and mins_to_morning <= 90.0
                ):
                    # Tier 2: Active TOU + carbon-aware chiller night pre-cooling into slab T_mass
                    ta_z = self.t_air_est[zi]
                    tau_m_z = self.c_mass[zi] / np.maximum(self.g_am[zi], 1.0)
                    ret_f = float(np.mean(frac_keep[zi] * np.exp(-(7.0 * 3600.0) / np.maximum(tau_m_z, 3600.0))))
                    t_mix_now = MAX_RECIRCULATION * float(ta_z.mean()) + (1.0 - MAX_RECIRCULATION) * oat_k
                    t_mix_pk = MAX_RECIRCULATION * c_hi + (1.0 - MAX_RECIRCULATION) * oat_day_max
                    vent_adv = max(1.0, (t_mix_pk - 286.0) / max(2.0, t_mix_now - 286.0))
                    if (we_peak_13 * ret_f * min(1.35, vent_adv) > w_elec * 1.12) and float(ta_z.min()) > (c_lo + 0.65):
                        ahu_m = "TOU_PRECOOL"

                ahu_modes.append(ahu_m)

            active_pre = miss_h | miss_c
            any_pre_active = any(m == "PRE_ACTIVE" for m in ahu_modes)
            any_flush = any(m in ("NIGHT_FLUSH", "TOU_PRECOOL") for m in ahu_modes)

            need_boiler_prewarm = (need_heat and (not self.is_ashp) and (
                any_pre_active or (steps_to_6am <= int(math.ceil(steps_boiler_warm)) + 2)
            )) or blr_early
            pre_tw_sp = self.water_max if blr_early else (target_tw_6am if need_boiler_prewarm else self.water_min)

            occ_w = np.where(active_pre, ow_base * (2.2 if steps_to_6am <= 2 else (1.5 if steps_to_6am <= 5 else 1.2)), 0.0)
            pre_h_steps = min(3, steps_to_6am) if any_pre_active else 1
            pre_h_roll = max(0, pre_h_steps - 1)
            oat_pre_c = oat_pre_seq[:pre_h_roll] if len(oat_pre_seq) >= pre_h_roll else self._forecast_oat_seq(oat_k, pre_h_roll, max_delta=4.0)
            we_pre_c, wh_pre_c = (we_pre_seq[:pre_h_roll], wh_pre_seq[:pre_h_roll]) if len(we_pre_seq) >= pre_h_roll else self._future_tariff_seq(hour_f, day_i, oat_pre_c)

            top_mode = "PRE_ACTIVE" if any_pre_active else ("NIGHT_FLUSH" if any_flush else "PRE_WAIT")
            return {
                "mode": top_mode,
                "ahu_modes": ahu_modes,
                "comfort_end": False,
                "band_lo": np.where(miss_h, pre_t_lo, band_lo),
                "band_hi": np.where(miss_c, pre_t_hi, band_hi),
                "occ_weight": occ_w,
                "target_lo": np.where(miss_h, pre_t_lo, np.where(any_flush, goal_lo, band_lo)),
                "target_hi": np.where(miss_c, pre_t_hi, band_hi),
                "need_boiler_prewarm": need_boiler_prewarm,
                "prewarm_water_sp": pre_tw_sp,
                "rem_occ_steps": steps_to_6am if any_pre_active else 0,
                "rem_day_heat_steps": rem_day_heat_steps,
                "horizon_steps": pre_h_steps,
                "oat_k": oat_k,
                "hour_f": hour_f,
                "day_i": day_i,
                "w_elec": w_elec,
                "w_heat": w_heat,
                "oat_day_max": oat_day_max,
                "is_cold_all_day": is_cold_all_day,
                "oat_seq": oat_pre_c,
                "we_seq": we_pre_c,
                "wh_seq": wh_pre_c,
            }

        # Occupied COMFORT period: Chance-Constrained Newsvendor Adaptive Safety Margin
        mins_to_evening = max(0.0, (self.evening_start_hour - (hour_f + dt_h)) * 60.0)
        if int(_TUNE["ctrl_v9"]):
            rem_occ_steps = max(1, int(round(mins_to_evening / 5.0)))
        else:
            rem_occ_steps = max(1, int(math.floor(mins_to_evening / 5.0)) + 1)

        lam_c = 0.12 / max(1, self.num_zones)
        ca_dt = self.c_air / DT_SEC
        if int(_TUNE["newsvendor_v9"]):
            h_amort = float(min(max(rem_occ_steps, 1), 6))
            g_eff_term = self.u_ext + (0.12 * self.g_am + 0.15 * ca_dt) / h_amort
        else:
            g_eff_term = self.u_ext + 0.12 * self.g_am + 0.15 * ca_dt
        if oat_k < np.mean(band_lo):
            c_e_z = w_heat * g_eff_term * (1.0 + 0.04 * np.maximum(0.0, band_lo - oat_k))
        elif oat_k > np.mean(band_hi):
            c_e_z = (w_elec / COOLING_COP) * g_eff_term * (1.0 + 0.04 * np.maximum(0.0, oat_k - band_hi))
        else:
            c_e_z = np.minimum(w_heat, w_elec / COOLING_COP) * 0.4 * g_eff_term

        rho = np.clip(c_e_z / max(lam_c, 1e-6), 0.02, 0.46)
        z_q = np.clip(self._norm_ppf(1.0 - rho), 0.15, 1.80)
        margin_lo = np.clip(z_q * self.err_ema, float(_TUNE["margin_min"]), float(_TUNE["margin_max"]))
        margin_hi = margin_lo

        if rem_occ_steps <= 4:
            taper = max(0.20, float(rem_occ_steps) / 4.0)
            margin_lo = np.minimum(margin_lo * taper, 0.06 if rem_occ_steps > 2 else 0.02)
            margin_lo = np.maximum(margin_lo, float(_TUNE["margin_min"]))
            margin_hi = np.minimum(margin_hi * taper, 0.06 if rem_occ_steps > 2 else 0.02)
            margin_hi = np.maximum(margin_hi, float(_TUNE["margin_min"]))

        target_lo = band_lo + margin_lo
        target_hi = band_hi - margin_hi
        if (not int(_TUNE["no_mfloor"])) and oat_k < float(band_lo.mean()) - 2.0:
            m_floor = (
                np.clip(1.30 * self.err_ema, 0.085, 0.28)
                if is_cold_all_day
                else np.clip(1.15 * self.err_ema, 0.055, 0.28)
            )
            target_lo = np.minimum(band_hi - 0.10, np.maximum(target_lo, band_lo + m_floor))

        w_occ = 0.6 / max(1, self.num_zones)
        if int(_TUNE["fast_holiday_bayes"]) and (not self.workday_seen_occ) and p_hol_now > 0.0:
            w_occ *= max(0.05, 1.0 - p_hol_now)
        elif int(_TUNE["ood_v9"]) and (not self.workday_seen_occ) and p_hol_now > 0.0:
            w_occ *= max(0.15, 1.0 - 0.85 * p_hol_now)
        occ_weight = np.full(self.num_zones, w_occ, dtype=np.float64)
        h_steps = min(int(_TUNE["horizon"]), rem_occ_steps)
        h_roll = max(0, h_steps - 1)
        oat_seq = self._forecast_oat_seq(oat_k, h_roll, max_delta=4.0)
        we_seq, wh_seq = self._future_tariff_seq(hour_f, day_i, oat_seq)

        if int(_TUNE["use_l2_bias"]) and oat_k < float(band_lo.mean()):
            ta_l2 = self.t_air_est
            c_lo_l2 = self.comfort_window[0]
            m_cur_l2 = np.maximum(0.0, target_lo - band_lo)
            cold_push = np.where(ta_l2 < c_lo_l2 + 0.35, 1.35 * self._err_neg_ema, 0.90 * self._err_neg_ema)
            if int(_TUNE["newsvendor_v9"]):
                m_keep = np.where((self._cold_miss_streak >= 1) | self.is_ashp, m_cur_l2, m_cur_l2 * 0.92)
                m_new_l2 = np.clip(np.maximum(m_keep, cold_push), 0.015, 0.34)
            else:
                m_new_l2 = np.clip(np.maximum(m_cur_l2 * 0.92, cold_push), 0.015, 0.34)
            if hour_f >= 9.0 and np.all(ta_l2 > c_lo_l2 + 0.15):
                m_new_l2 = np.clip(np.minimum(m_cur_l2, np.maximum(0.015, 1.15 * self._err_neg_ema)), 0.015, 0.24)
            target_lo = np.minimum(band_hi - 0.20, band_lo + m_new_l2)

        if int(_TUNE["htc_plan"]):
            htc_shifts = self._run_htc_dp_planner(oat_k, hour_f, day_i, True, oat_day_max)
            for ctrl in self.ahu_controllers:
                ai = ctrl["ahu_idx"]
                sh = float(htc_shifts.get(ai, 0.0))
                if abs(sh) > 1e-4:
                    zi = ctrl["zone_indices"]
                    if sh > 0.0:
                        target_lo[zi] = np.minimum(target_hi[zi] - 0.15, target_lo[zi] + sh)
                    else:
                        target_hi[zi] = np.maximum(target_lo[zi] + 0.15, target_hi[zi] + sh)

        return {
            "mode": "COMFORT",
            "ahu_modes": ["COMFORT"] * self.num_ahus,
            "comfort_end": True,
            "band_lo": band_lo,
            "band_hi": band_hi,
            "occ_weight": occ_weight,
            "target_lo": target_lo,
            "target_hi": target_hi,
            "need_boiler_prewarm": False,
            "prewarm_water_sp": self.water_min,
            "rem_occ_steps": rem_occ_steps,
            "rem_day_heat_steps": rem_occ_steps,
            "horizon_steps": h_steps,
            "oat_k": oat_k,
            "hour_f": hour_f,
            "day_i": day_i,
            "w_elec": w_elec,
            "w_heat": w_heat,
            "oat_day_max": oat_day_max,
            "is_cold_all_day": is_cold_all_day,
            "oat_seq": oat_seq,
            "we_seq": we_seq,
            "wh_seq": wh_seq,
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
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        water_temp_now: float,
        t_ret_est: float,
        ca_dt: np.ndarray,
        cm_dt_z: np.ndarray,
        tm_ref_z: np.ndarray,
        g_am_z: np.ndarray,
        g_m_eff_z: np.ndarray,
        gamma_m_z: np.ndarray,
        k_base_z: np.ndarray,
        u_ext_z: np.ndarray,
        adj_sub: np.ndarray,
        q_inter_ext_z: np.ndarray,
        q_int_z: np.ndarray,
        q_bias_z: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
        ow: np.ndarray,
        rem_occ_steps: int,
        is_comfort: bool,
        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized time-varying H-step closed-loop rollout over M candidates (shape (M, Z))."""
        m_cnt = ta_start.shape[0]
        if n_roll <= 0:
            return np.zeros(m_cnt, dtype=np.float64), np.full(m_cnt, self.water_min, dtype=np.float64)

        use_3r = bool(int(_TUNE["obs_3r3c"])) and (te_z is not None) and (ext_area_z is not None)
        ta = ta_start.copy()
        tm = tm_start.copy()
        total_fut = np.zeros(m_cnt, dtype=np.float64)
        tw_peak = np.full(m_cnt, self.water_min, dtype=np.float64)

        t_w_f = np.full(
            m_cnt,
            self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )

        n_z = max(1, ta.shape[1])
        inv_nz = 1.0 / n_z
        f_zone_cap = min(VAV_MAX_FLOW, AHU_MAX_FLOW / max(1.0, 0.45 * n_z))
        g_zone_cap = AIR_RHO_CP * f_zone_cap
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)

        ca_dt_2d = ca_dt[None, :]
        g_m_2d = g_m_eff_z[None, :]
        gamma_2d = gamma_m_z[None, :]
        one_minus_gamma_2d = 1.0 - gamma_2d
        k_base_2d = k_base_z[None, :]
        inv_k_base_2d = 1.0 / k_base_2d
        u_ext_2d = u_ext_z[None, :]
        q_fix_2d = (q_inter_ext_z + q_int_z + q_bias_z)[None, :]
        lo_2d = lo[None, :]
        hi_2d = hi[None, :]
        t_lo_2d = t_lo[None, :]
        t_hi_2d = t_hi[None, :]
        ow_2d = ow[None, :]
        adj_sub_t = adj_sub.T
        inv_pump_den = 3600.0 / (0.99 * VAV_REHEAT_KV)
        pump_coeff = PASCALS_PER_BAR / PUMP_EFFICIENCY
        inv_f_vav = 1.0 / VAV_MAX_FLOW
        tw_cap_div = 1.0 / max(HYDRAULIC_CAP_COEFF * 0.90, 1.0)

        for _step in range(n_roll):
            oat_s = float(oat_seq[_step])
            we_s = float(we_seq[_step])
            wh_s = float(wh_seq[_step])

            t_ret_row = (ta.sum(1) * inv_nz).clip(float(ta.min()) - 0.5, float(ta.max()) + 0.5)
            t_mix_cap_f = MAX_RECIRCULATION * t_ret_row + (1.0 - MAX_RECIRCULATION) * oat_s
            can_econ_f = (t_ret_row - oat_s) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            t_sup_cool_f = np.maximum(self.sup_air_min, np.minimum(t_mix_cap_f, 286.0))
            r_cool_f = np.where(
                can_econ_f & (t_sup_cool_f < t_mix_cap_f),
                ((t_sup_cool_f - oat_s) / np.maximum(t_ret_row - oat_s, 1e-6)).clip(0.0, MAX_RECIRCULATION),
                MAX_RECIRCULATION,
            )
            t_mix_cool_f = r_cool_f * t_ret_row + (1.0 - r_cool_f) * oat_s
            t_sup_heat_f = np.minimum(self.sup_air_max, t_mix_cap_f)
            if use_3r:
                if _step == 0:
                    c_ext_f = np.maximum(1.0, ext_area_z * 1.65e5)
                    ce_dt_f = c_ext_f / DT_SEC
                    g_ae_f = 2.0 * u_ext_z
                    g_eo_f = 2.0 * u_ext_z
                    den_ef = np.maximum(ce_dt_f + g_ae_f + g_eo_f, 1e-9)
                    has_ext_f = (ext_area_z > 0.1)[None, :]
                    alpha_ef = np.where(has_ext_f, (g_ae_f / den_ef)[None, :], 0.0)
                    beta_ef = np.where(has_ext_f, (ce_dt_f / den_ef)[None, :], 0.0)
                    gamma_eof = np.where(has_ext_f, (g_eo_f / den_ef)[None, :], 0.0)
                    c_ete_f = np.where(has_ext_f, (g_ae_f * ce_dt_f / den_ef)[None, :], 0.0)
                    c_eoat_f = np.where(has_ext_f, (g_ae_f * g_eo_f / den_ef)[None, :], u_ext_2d)
                    te_roll = np.broadcast_to(te_z[None, :], (m_cnt, n_z)).copy()
                env_const = c_ete_f * te_roll + c_eoat_f * oat_s + (ta @ adj_sub_t) + q_fix_2d
            else:
                env_const = u_ext_2d * oat_s + (ta @ adj_sub_t) + q_fix_2d

            q_hyd_f = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f - t_sup_heat_f)[:, None]
            ta_f = (ca_dt_2d * ta + g_m_2d * tm + env_const) * inv_k_base_2d
            need_h = ta_f < t_lo_2d
            need_c = ta_f > t_hi_2d
            any_act = (need_h | need_c).any(1, keepdims=True)

            g_c = np.where(
                need_c & (t_sup_cool_f[:, None] < t_hi_2d - 0.1),
                k_base_2d * (ta_f - t_hi_2d) / np.maximum(0.15, t_hi_2d - t_sup_cool_f[:, None]),
                0.0,
            )
            q_h_def = np.maximum(0.0, k_base_2d * (t_lo_2d - ta_f))
            free_h = need_h & (t_sup_heat_f[:, None] > t_lo_2d + 0.15)
            g_h_free = np.where(free_h, q_h_def / np.maximum(0.15, t_sup_heat_f[:, None] - t_lo_2d), 0.0)
            g_h_coil = np.where(need_h & (~free_h), q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo_2d), 0.0)
            g_h_cap = np.maximum(60.0, q_hyd_f / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_heat_f[:, None]))
            g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

            g_act_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
            f_act_raw = g_act_raw * (1.0 / AIR_RHO_CP)
            f_max_active = f_act_raw.max(1, keepdims=True)
            f_min_step = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_active))
            f_req = np.where(any_act, np.maximum(f_min_step, f_act_raw), 0.0)
            f_sum = f_req.sum(1, keepdims=True)
            f_act = f_req * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
            g_act = AIR_RHO_CP * f_act
            f_ahu = f_act.sum(1)

            dom_cool = need_c.sum(1) > need_h.sum(1)
            t_sup_row = np.where(dom_cool, t_sup_cool_f, t_sup_heat_f)[:, None]
            r_row = np.where(dom_cool, r_cool_f, MAX_RECIRCULATION)
            t_mix_row = np.where(dom_cool, t_mix_cool_f, t_mix_cap_f)

            n_cur = ca_dt_2d * ta + g_m_2d * tm + env_const
            q_rh_need = np.where(
                any_act & (g_act * t_sup_row + n_cur < (k_base_2d + g_act) * t_lo_2d),
                np.maximum(0.0, (k_base_2d + g_act) * t_lo_2d - n_cur - g_act * t_sup_row),
                0.0,
            )
            q_hyd_row = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f[:, None] - t_sup_row)
            q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_row), q_hyd_row)
            q_rh = q_rh_need.clip(0.0, q_rh_cap)

            ta_next = (n_cur + q_rh + g_act * t_sup_row) / (k_base_2d + g_act)
            tm_next = one_minus_gamma_2d * tm + gamma_2d * ta_next

            if is_comfort and int(_TUNE["economic_off_rollout"]):
                # A full AHU's minimum airflow is avoidable when free drift
                # stays inside the scored band through both relevant steps.
                coast = any_act[:, 0] & ((ta_f >= lo_2d) & (ta_f <= hi_2d)).all(1)
                if coast.any():
                    tm_off = one_minus_gamma_2d * tm + gamma_2d * ta_f
                    if rem_occ_steps > _step + 2:
                        oat_next = float(oat_seq[min(_step + 1, n_roll - 1)])
                        env_off_next = (ta_f @ adj_sub_t) + q_fix_2d
                        if use_3r:
                            te_off = np.where(
                                has_ext_f,
                                alpha_ef * ta_f + beta_ef * te_roll + gamma_eof * oat_s,
                                ta_f,
                            )
                            env_off_next += c_ete_f * te_off + c_eoat_f * oat_next
                        else:
                            env_off_next += u_ext_2d * oat_next
                        ta_off_next = (ca_dt_2d * ta_f + g_m_2d * tm_off + env_off_next) * inv_k_base_2d
                        coast &= ((ta_off_next >= lo_2d) & (ta_off_next <= hi_2d)).all(1)

                    ta_next[coast] = ta_f[coast]
                    tm_next[coast] = tm_off[coast]
                    q_rh[coast] = 0.0
                    f_ahu[coast] = 0.0

            max_z_f = f_act.max(1)
            p_f = (MAX_STATIC_PRESSURE_PA * (max_z_f * inv_f_vav) ** 2).clip(MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
            p_fan = f_ahu * p_f * (2.0 - r_row) / FAN_EFFICIENCY
            p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_row - t_sup_row[:, 0]) / COOLING_COP
            q_gas = q_rh.sum(1)
            dt_coil = np.maximum(2.0, t_w_f[:, None] - t_sup_row)
            fw = q_rh / (WATER_RHO_CP * dt_coil)
            dp_bar = np.where(q_gas > 20.0, ((fw.max(1) * inv_pump_den) ** 2).clip(0.005, self.dp_max), 0.0)
            p_pump = fw.sum(1) * dp_bar * pump_coeff

            dev = np.maximum(0.0, np.maximum(lo_2d - ta_next, ta_next - hi_2d))
            reg_mat = dev * 0.2 if dev.max() <= 5.0 else np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
            reg_k = (ow_2d * reg_mat).sum(1)
            eng_k = we_s * (p_fan + p_chill + p_pump) + wh_s * q_gas
            total_fut += reg_k + eng_k

            if _step < 2:
                tw_k = (t_sup_row + q_rh * tw_cap_div).max(1)
                tw_peak = np.maximum(tw_peak, np.where(q_gas > 20.0, tw_k, self.water_min))

            if use_3r:
                te_roll = np.where(has_ext_f, alpha_ef * ta_next + beta_ef * te_roll + gamma_eof * oat_s, ta_next)
            ta = ta_next
            tm = tm_next
            if not self.is_ashp:
                q_loss_s = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, t_w_f - oat_s)
                tw_heat = np.minimum(self.water_max, t_w_f + BOILER_HEAT_RATE_K_PER_STEP)
                tw_idle = np.maximum(self.water_min, t_w_f - q_loss_s * DT_SEC / BOILER_TANK_CAP_J_PER_K)
                t_w_f = np.where(q_gas > 20.0, tw_heat, tw_idle)

        if is_comfort and rem_occ_steps > n_roll + 2:
            oat_end = float(oat_seq[-1])
            we_end = float(we_seq[-1])
            wh_end = float(wh_seq[-1])
            if use_3r:
                env_end = c_ete_f * te_roll + c_eoat_f * oat_end + (ta @ adj_sub_t) + q_fix_2d
            else:
                env_end = u_ext_2d * oat_end + (ta @ adj_sub_t) + q_fix_2d
            ta_drift_end = (ca_dt_2d * ta + g_m_2d * tm + env_end) * inv_k_base_2d - ta

            band_span = np.maximum(0.0, t_hi_2d - t_lo_2d)
            bank_h = np.where(ta_drift_end < -0.005, np.minimum(np.maximum(ta - t_lo_2d, 0.0), band_span), 0.0)
            bank_c = np.where(ta_drift_end > 0.005, np.minimum(np.maximum(t_hi_2d - ta, 0.0), band_span), 0.0)
            tm_ref_2d = tm_ref_z[None, :]
            bank_tm_h = np.where(ta_drift_end < -0.005, (tm - tm_ref_2d).clip(0.0, 2.5), 0.0)
            bank_tm_c = np.where(ta_drift_end > 0.005, (tm_ref_2d - tm).clip(0.0, 2.5), 0.0)

            eta_air = ca_dt * (1.0 / k_base_z)
            t_rem_sec = float(rem_occ_steps - n_roll) * DT_SEC
            tau_m = c_mass_z_sec(cm_dt_z, g_am_z)
            frac_keep = g_am_z / np.maximum(g_am_z + u_ext_z, 1.0)
            u_rem = 1.0 - np.exp(-t_rem_sec / np.maximum(tau_m, DT_SEC))

            t_ret_end = float(ta.sum() / (m_cnt * n_z))
            t_mix_end = MAX_RECIRCULATION * t_ret_end + (1.0 - MAX_RECIRCULATION) * oat_end
            cool_free = (t_ret_end - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA) and (t_mix_end <= 286.15)

            if int(_TUNE["sym_bank_v9"]):
                cold_str = float(np.clip((float(np.mean(lo)) - oat_day_max) / 8.0, 0.0, 1.0))
                d_tm_h = np.where(
                    ta_drift_end < -0.005,
                    np.where(tm >= tm_ref_2d, tm - tm_ref_2d, 0.45 * (tm - tm_ref_2d)).clip(-0.8, 2.5),
                    0.0,
                )
                d_tm_c = np.where(
                    ta_drift_end > 0.005,
                    np.where(tm_ref_2d >= tm, tm_ref_2d - tm, 0.45 * (tm_ref_2d - tm)).clip(-0.6, 2.5),
                    0.0,
                )
                eta_air_h = (0.85 + 0.15 * cold_str) * eta_air
                eta_mass_h = eta_air_h * frac_keep * (0.65 + 0.35 * cold_str) * u_rem
                wh_bank = (0.85 + 0.15 * cold_str) * wh_end
                eta_air_c = eta_air_h
                eta_mass_c = eta_mass_h
                if is_cold_all_day:
                    c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)
                else:
                    c_cool_fut = (
                        ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))
                        if cool_free
                        else 0.85 * (we_end / COOLING_COP)
                    )
                val_bank = (
                    wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * d_tm_h).sum(1)
                    + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * d_tm_c).sum(1)
                )
            else:
                if is_cold_all_day:
                    eta_air_h = eta_air
                    eta_mass_h = eta_air * frac_keep * u_rem
                    wh_bank = wh_end
                    eta_air_c = eta_air
                    eta_mass_c = eta_mass_h
                    c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)
                else:
                    eta_air_h = 0.85 * eta_air
                    eta_mass_h = eta_air_h * frac_keep * (0.65 * u_rem)
                    wh_bank = 0.85 * wh_end
                    eta_air_c = eta_air_h
                    eta_mass_c = eta_mass_h
                    c_cool_fut = (
                        ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))
                        if cool_free
                        else 0.85 * (we_end / COOLING_COP)
                    )

                val_bank = (
                    wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                    + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
                )
            total_fut -= val_bank

        tail_min_rem = (n_roll + 1) if int(_TUNE["ctrl_v9"]) else n_roll
        if is_comfort and rem_occ_steps > tail_min_rem:
            dev_end = np.maximum(0.0, np.maximum(lo_2d - ta, ta - hi_2d))
            tail_steps = np.minimum(float(rem_occ_steps - n_roll), 2.5 + dev_end / 0.3)
            reg_e = dev_end * 0.2 if dev_end.max() <= 5.0 else np.where(dev_end <= 5.0, dev_end * 0.2, 1.0 + ((dev_end - 5.0) * 0.2) ** 2)
            total_fut += (tail_steps * ow_2d * reg_e).sum(1)

        return total_fut, tw_peak

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_now: float,
        ctx: dict[str, Any],
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        z_idx = ctrl["zone_indices"]
        a_idx = ctrl["ahu_idx"]
        n_z = len(z_idx)
        ta = self.t_air_est[z_idx]
        tm = self.t_mass_est[z_idx]

        f_prev = self.prev_zone_f_act[z_idx]
        f_prev_sum = float(np.sum(f_prev))
        t_ret_init = float(np.sum(f_prev * ta) / f_prev_sum) if f_prev_sum > 1e-4 else float(np.mean(ta)) if n_z > 0 else 294.0

        ahu_mode = ctx["ahu_modes"][a_idx] if a_idx < len(ctx["ahu_modes"]) else ctx["mode"]
        p_cap_ov = ctx.get("low_p_cap")
        if (not ctx.get("_p_cap_applied", False)) and p_cap_ov is not None and float(p_cap_ov) < self._p_max_eff:
            old_pmax_eff, old_p_anc = self._p_max_eff, self._p_anchors
            self._p_max_eff = max(self._p_min_eff, float(p_cap_ov))
            self._p_anchors = np.clip(old_p_anc, self._p_min_eff, self._p_max_eff)
            try:
                sub_ctx = {**ctx, "low_p_cap": None, "_p_cap_applied": True}
                return self._optimize_ahu(ctrl, oat_k, water_temp_now, sub_ctx, w_elec, w_heat)
            finally:
                self._p_max_eff, self._p_anchors = old_pmax_eff, old_p_anc
        if (
            int(_TUNE["use_l4_shoulder"])
            and (not ctx.get("_shoulder_done", False))
            and n_z > 0
            and ahu_mode == "COMFORT"
            and oat_k < self.comfort_window[1]
        ):
            lo_sh = ctx["band_lo"][z_idx]
            t_hi_sh = ctx["target_hi"][z_idx]
            if bool(np.any(ta < lo_sh + 0.80)) and bool(np.any(ta > t_hi_sh - 0.25)):
                old_sh = int(_TUNE["use_shoulder_opt"])
                old_tbase = self._t_cmd_base
                old_pmax_s, old_panc_s = self._p_max_eff, self._p_anchors
                _TUNE["use_shoulder_opt"] = 1
                try:
                    extra_t = np.array([291.5, 293.0, 294.5], dtype=np.float64)
                    self._t_cmd_base = np.unique(
                        np.clip(np.concatenate([old_tbase, extra_t]), self.sup_air_min, self.sup_air_max)
                    )
                    self._p_max_eff = max(self._p_min_eff, min(self._p_max_eff, 450.0))
                    self._p_anchors = np.clip(old_panc_s, self._p_min_eff, self._p_max_eff)
                    sub_sh = {**ctx, "_shoulder_done": True}
                    return self._optimize_ahu(ctrl, oat_k, water_temp_now, sub_sh, w_elec, w_heat)
                finally:
                    _TUNE["use_shoulder_opt"] = old_sh
                    self._t_cmd_base = old_tbase
                    self._p_max_eff, self._p_anchors = old_pmax_s, old_panc_s
        if n_z == 0 or ahu_mode in ("IDLE", "PRE_WAIT"):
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

        if ahu_mode == "NIGHT_FLUSH":
            t_floor = np.maximum(ctx["target_lo"][z_idx], oat_k + 0.5)
            warm_z = (ta > t_floor + 0.15) & (oat_k < ta - 1.0)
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
                ca_dt_nf * np.maximum(0.0, ta - t_floor) / np.maximum(1.2, ta - oat_k),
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

        if ahu_mode == "TOU_PRECOOL":
            t_floor_pc = ctx["target_lo"][z_idx] + 0.35
            warm_pc = ta > t_floor_pc + 0.20
            if not np.any(warm_pc):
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
            p_pc = MIN_STATIC_PRESSURE_PA
            fmax_pc = VAV_MAX_FLOW * math.sqrt(p_pc / MAX_STATIC_PRESSURE_PA)
            t_sup_pc = float(np.clip(286.0, self.sup_air_min, self.sup_air_max))
            ca_dt_pc = self.c_air[z_idx] / DT_SEC
            g_want_pc = np.where(
                warm_pc,
                ca_dt_pc * np.maximum(0.0, ta - t_floor_pc) / np.maximum(1.5, ta - t_sup_pc),
                0.0,
            )
            d_pc = np.clip((g_want_pc / AIR_RHO_CP) / max(fmax_pc, 1e-4), VAV_MIN_DAMPER, 0.85)
            f_unr_pc = d_pc * fmax_pc
            f_act_pc = f_unr_pc * min(1.0, AHU_MAX_FLOW / max(float(np.sum(f_unr_pc)), 1e-6))
            f_sum_pc = float(np.sum(f_act_pc))
            t_ret_pc = float(np.sum(f_act_pc * ta) / f_sum_pc) if f_sum_pc > 1e-6 else t_ret_init
            t_mix_pc = MAX_RECIRCULATION * t_ret_pc + (1.0 - MAX_RECIRCULATION) * oat_k
            return {
                "run": 1,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": t_sup_pc,
                "t_sup_actual": min(t_mix_pc, t_sup_pc),
                "p_static": p_pc,
                "dampers": d_pc,
                "g_air": AIR_RHO_CP * f_act_pc,
                "f_act": f_act_pc,
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_pc,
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
        g_am_z = self.g_am[z_idx]
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_eff_z = g_m_eff[z_idx]
        gamma_m_z = gamma_m[z_idx]
        k_base_z = k_base[z_idx]
        u_ext_z = self.u_ext[z_idx]
        adj_sub = ctrl["adj_sub"]
        q_inter_z = self.adj_g[z_idx] @ self.t_air_est
        q_inter_ext_z = q_inter_z - (adj_sub @ ta)
        q_bias_z = self.q_bias[z_idx]

        gain_w_m2 = 10.0 if comfort_end else 2.0
        occ_w_zone = 100.0 if comfort_end else 0.0
        q_int_z = self.zone_area[z_idx] * gain_w_m2 + occ_w_zone
        q_int_roll_z = q_int_z
        if int(_TUNE["causal_internal_gains"]):
            q_int_z = ctx["internal_gain_now"][z_idx]
            q_int_roll_z = ctx["internal_gain_rollout"][z_idx]

        use_3r_opt = bool(int(_TUNE["obs_3r3c"]))
        if use_3r_opt:
            _, c_e_te_o, c_e_oat_o, alpha_e_o, beta_e_o, gamma_eo_o, has_ext_o = self._ext_coeffs()
            q_ext_o0 = c_e_te_o[z_idx] * self.te_est[z_idx] + c_e_oat_o[z_idx] * oat_k
        else:
            q_ext_o0 = u_ext_z * oat_k
        n_z_vec = ca_dt * ta + g_m_eff_z * tm + q_ext_o0 + q_inter_z + q_int_z + q_bias_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free
        if use_3r_opt:
            te_free = np.where(
                has_ext_o[z_idx],
                alpha_e_o[z_idx] * ta_free + beta_e_o[z_idx] * self.te_est[z_idx] + gamma_eo_o[z_idx] * oat_k,
                ta_free,
            )
            q_ext_o1 = c_e_te_o[z_idx] * te_free + c_e_oat_o[z_idx] * oat_k
        else:
            q_ext_o1 = u_ext_z * oat_k

        # Fast cut if all zones stay cleanly inside [t_lo, t_hi] now and next step
        q_inter_1 = adj_sub @ ta_free + q_inter_ext_z
        n_z_1_off = ca_dt * ta_free + g_m_eff_z * tm_free + q_ext_o1 + q_inter_1 + q_int_z + q_bias_z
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
        if (
            "oat_seq" in ctx
            and len(ctx["oat_seq"]) >= h_roll
            and abs(oat_k - float(ctx["oat_k"])) < 1e-6
        ):
            oat_seq = ctx["oat_seq"][:h_roll]
            we_seq = ctx["we_seq"][:h_roll]
            wh_seq = ctx["wh_seq"][:h_roll]
        else:
            oat_seq = self._forecast_oat_seq(oat_k, h_roll, max_delta=4.0)
            we_seq, wh_seq = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], oat_seq)

        is_cold_all_day = bool(ctx.get("is_cold_all_day", True))
        oat_day_max = float(ctx.get("oat_day_max", oat_k + 6.0))
        off_regret_0 = float((ow * self._comfort_regret(ta_free, lo, hi)).sum())

        t_ret = float(np.clip(t_ret_init, float(ta.min()) - 0.5, float(ta.max()) + 0.5))
        t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_k

        need_cool = ta_free > t_hi
        need_heat = ta_free < t_lo
        any_cool = bool(np.any(need_cool))
        any_heat = bool(np.any(need_heat))
        pl_active = (
            bool(int(_TUNE["partload_duty"]))
            and ahu_mode == "COMFORT"
            and int(ctx["rem_occ_steps"]) >= 4
            and n_z > 0
            and float(np.mean(need_heat | need_cool)) <= 0.50
            and (any_heat ^ any_cool)
        )
        if pl_active:
            h_roll = max(h_roll, min(8, int(ctx["rem_occ_steps"]) - 1))
            if len(oat_seq) < h_roll:
                oat_seq = self._forecast_oat_seq(oat_k, h_roll, max_delta=4.0)
                we_seq, wh_seq = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], oat_seq)
            else:
                oat_seq = oat_seq[:h_roll]
                we_seq = we_seq[:h_roll]
                wh_seq = wh_seq[:h_roll]

        t_cands_list: list[tuple[float, float]] = []
        if not any_cool:
            t_no_chill = float(np.clip(max(self.sup_air_max, t_mix_cap + 0.5), self.sup_air_min, self.sup_air_max))
            t_cands_list.append((t_no_chill, MAX_RECIRCULATION))
            if self.sup_air_min + 0.5 < t_mix_cap < self.sup_air_max - 0.5:
                t_cands_list.append((t_mix_cap, MAX_RECIRCULATION))
        else:
            t_grid = list(self._t_cmd_base)
            if self.sup_air_min + 0.1 < t_mix_cap < self.sup_air_max - 0.1:
                t_grid.append(round(t_mix_cap, 2))
            if self.sup_air_min + 0.1 < oat_k < self.sup_air_max - 0.1 and t_ret > oat_k + 1.0:
                t_grid.append(round(oat_k, 2))
            if int(_TUNE["use_shoulder_opt"]) and any_heat:
                for tx in (t_ret, float(t_lo.mean()), float(t_hi.mean()), 0.5 * (float(t_lo.mean()) + float(t_hi.mean()))):
                    t_grid.append(float(np.clip(round(tx, 2), self.sup_air_min, self.sup_air_max)))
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

        pairs = np.asarray(t_cands_list, dtype=np.float64)
        n_tc = len(pairs)

        t_cmd_tc = pairs[:, 0:1]
        r_tc = pairs[:, 1:2]
        t_mix_tc = r_tc * t_ret + (1.0 - r_tc) * oat_k
        t_sup_tc = np.minimum(t_mix_tc, t_cmd_tc)

        t_w_avail = self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))
        q_hyd_cap_tc = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_tc)

        if int(_TUNE["tight_goal"]):
            goal_off = np.clip(0.35 * self.err_ema[z_idx], 0.01, 0.03)[None, :]
        else:
            goal_off = 0.03
        t_goal_cool = np.maximum(t_lo[None, :] + 0.04, t_hi[None, :] - goal_off)
        t_goal_heat = np.minimum(t_hi[None, :] - 0.04, t_lo[None, :] + goal_off)

        need_c_tc = need_cool[None, :]
        need_h_tc = need_heat[None, :]

        can_air_cool = t_sup_tc < (t_goal_cool - 0.12)
        g_cool_tc = np.where(
            need_c_tc & can_air_cool,
            k_base_z[None, :] * (ta_free[None, :] - t_goal_cool) / np.maximum(0.15, t_goal_cool - t_sup_tc),
            0.0,
        )

        free_air_heat_tc = need_h_tc & (t_sup_tc > t_goal_heat + 0.12)
        g_free_heat_tc = np.where(
            free_air_heat_tc,
            k_base_z[None, :] * (t_goal_heat - ta_free[None, :]) / np.maximum(0.15, t_sup_tc - t_goal_heat),
            0.0,
        )
        q_heat_deficit = np.maximum(0.0, k_base_z[None, :] * (t_goal_heat - ta_free[None, :]))
        g_heat_coil_raw = np.where(
            need_h_tc & (~free_air_heat_tc),
            q_heat_deficit / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_goal_heat),
            0.0,
        )
        g_coil_hyd_cap = np.maximum(60.0, q_hyd_cap_tc / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_tc))
        g_heat_coil_tc = np.minimum(g_heat_coil_raw, g_coil_hyd_cap)

        g_req_tc = np.where(need_c_tc, g_cool_tc, np.where(need_h_tc, np.maximum(g_free_heat_tc, g_heat_coil_tc), 0.0))
        f_req_tc = g_req_tc / AIR_RHO_CP

        # Analytical Critical-Zone Static Pressure Reset (top-1 & top-2 airflow demands)
        f_sorted = np.sort(f_req_tc, axis=1)
        f1 = f_sorted[:, -1]
        f2 = f_sorted[:, -2] if n_z >= 2 else f1
        vav_max_f = self._vav_max_flow
        p1 = np.clip(MAX_STATIC_PRESSURE_PA * (f1 / vav_max_f) ** 2, self._p_min_eff, self._p_max_eff)
        p2 = np.clip(MAX_STATIC_PRESSURE_PA * (f2 / vav_max_f) ** 2, self._p_min_eff, self._p_max_eff)
        p_mid = 0.5 * (self._p_min_eff + p1)

        if int(_TUNE["pgrid_v9"]):
            f3 = f_sorted[:, -3] if n_z >= 3 else f2
            p3 = np.clip(MAX_STATIC_PRESSURE_PA * (f3 / vav_max_f) ** 2, self._p_min_eff, self._p_max_eff)
            p_q25 = 0.75 * self._p_min_eff + 0.25 * p1
            anc_v9 = np.clip(
                np.array([200.0, 260.0, 330.0, 500.0, 900.0, 1500.0, 2000.0], dtype=np.float64),
                self._p_min_eff,
                self._p_max_eff,
            )
            anchors = np.broadcast_to(anc_v9[None, :], (n_tc, len(anc_v9)))
            p_mat = np.column_stack([p1, p2, p3, p_q25, p_mid, anchors])
        else:
            anchors = np.broadcast_to(self._p_anchors[None, :], (n_tc, len(self._p_anchors)))
            p_mat = np.column_stack([p1, p2, p_mid, anchors])
        n_p = p_mat.shape[1]

        p_g = p_mat.reshape(-1, 1)
        t_cmd_g = np.repeat(t_cmd_tc, n_p, axis=0)
        r_g = np.repeat(r_tc, n_p, axis=0)
        t_mix_g = np.repeat(t_mix_tc, n_p, axis=0)
        t_sup_g = np.repeat(t_sup_tc, n_p, axis=0)
        q_hyd_cap_g = np.repeat(q_hyd_cap_tc, n_p, axis=0)
        f_req_g = np.repeat(f_req_tc, n_p, axis=0)
        free_air_heat = np.repeat(free_air_heat_tc, n_p, axis=0)
        need_h_2d = np.broadcast_to(need_h_tc, (n_tc, n_z)).repeat(n_p, axis=0)

        fmax_g = vav_max_f * np.sqrt(p_g / MAX_STATIC_PRESSURE_PA)
        dampers = np.clip(f_req_g / np.maximum(fmax_g, 1e-4), VAV_MIN_DAMPER, 1.0)

        f_unres = dampers * fmax_g
        f_sum = np.sum(f_unres, axis=1, keepdims=True)
        flow_ratio = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
        f_act = f_unres * flow_ratio
        f_ahu = np.sum(f_act, axis=1)
        g_act = AIR_RHO_CP * f_act
        if int(_TUNE["exact_tret"]):
            t_ret_g = (f_act @ ta)[:, None] / np.maximum(f_ahu[:, None], 1e-6)
            t_mix_g = r_g * t_ret_g + (1.0 - r_g) * oat_k
            t_sup_g = np.minimum(t_mix_g, t_cmd_g)
            q_hyd_cap_g = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_g)

        q_rh_for_heat = np.where(
            need_h_2d & (~free_air_heat),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_goal_heat - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        t_next_no_rh = (n_z_vec[None, :] + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        if int(_TUNE["tight_temper"]) or int(_TUNE["staggered_preheat"]):
            t_temper_lim = (
                (lo[None, :] + 0.015)
                if comfort_end
                else np.where(need_h_2d, lo[None, :] + 0.015, float(self.eco_window[0]) + 0.02)
            )
        elif int(_TUNE["temper_v9"]):
            temper_buf = np.clip(0.015 + 0.30 * self._err_neg_ema[z_idx], 0.02, 0.08)
            t_temper_lim = (
                (lo[None, :] + temper_buf[None, :])
                if comfort_end
                else np.where(need_h_2d, lo[None, :] + temper_buf[None, :], float(self.eco_window[0]) + 0.02)
            )
        else:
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

        dev0 = np.maximum(0.0, np.maximum(lo[None, :] - ta_next, ta_next - hi[None, :]))
        reg0_mat = dev0 * 0.2 if dev0.max() <= 5.0 else np.where(dev0 <= 5.0, dev0 * 0.2, 1.0 + ((dev0 - 5.0) * 0.2) ** 2)
        regret_0 = (ow[None, :] * reg0_mat).sum(1)

        p_fan_w = f_ahu * p_g[:, 0] * (2.0 - r_g[:, 0]) / FAN_EFFICIENCY
        q_cool_w = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_g[:, 0] - t_sup_g[:, 0])
        p_chiller_w = q_cool_w / COOLING_COP
        q_gas_w = q_rh.sum(1)
        dt_c0 = np.maximum(2.0, t_w_avail - t_sup_g)
        fw0 = q_rh / (WATER_RHO_CP * dt_c0)
        dp0 = np.where(q_gas_w > 20.0, ((fw0.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(0.005, self.dp_max), 0.0)
        p_pump_w = fw0.sum(1) * dp0 * PASCALS_PER_BAR / PUMP_EFFICIENCY
        storage_credit_w = 0.0
        if int(_TUNE["storage_aware_gas"]) and not self.is_ashp and ahu_mode == "COMFORT":
            storage_credit_w = self._boiler_storage_credit_w(
                z_idx, water_temp_now, oat_k, int(ctx["rem_day_heat_steps"])
            )
        heat_cost_w = np.maximum(0.0, q_gas_w - storage_credit_w)
        energy_0 = w_elec * (p_fan_w + p_chiller_w + p_pump_w) + w_heat * heat_cost_w

        imm_cost = regret_0 + energy_0
        m_all = ta_next.shape[0]
        n_main_pl = m_all
        if pl_active:
            if any_heat:
                pl_pairs = np.array(t_cands_list[:1], dtype=np.float64)
            else:
                ts_vals = [min(p[1] * t_ret + (1.0 - p[1]) * oat_k, p[0]) for p in t_cands_list]
                idx_cool_b = int(np.argmin(ts_vals))
                sel_b = [t_cands_list[idx_cool_b]]
                econ_idx = [i_p for i_p, p in enumerate(t_cands_list) if p[1] < MAX_RECIRCULATION - 0.05]
                if econ_idx:
                    idx_ec_b = min(econ_idx, key=lambda i_p: ts_vals[i_p])
                    if idx_ec_b != idx_cool_b:
                        sel_b.append(t_cands_list[idx_ec_b])
                pl_pairs = np.asarray(sel_b, dtype=np.float64)
            n_ptc = len(pl_pairs)
            tcmd_ptc = pl_pairs[:, 0:1]
            r_ptc = pl_pairs[:, 1:2]
            tmix_ptc = r_ptc * t_ret + (1.0 - r_ptc) * oat_k
            tsup_ptc = np.minimum(tmix_ptc, tcmd_ptc)
            qhyd_ptc = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - tsup_ptc)
            b_blocks = []
            for b_k in (0.35, 0.70):
                if any_heat:
                    tgb = np.minimum(t_hi[None, :] - 0.10, t_lo[None, :] + b_k)
                    free_hb = need_heat[None, :] & (tsup_ptc > tgb + 0.12)
                    g_fhb = np.where(free_hb, k_base_z[None, :] * (tgb - ta_free[None, :]) / np.maximum(0.15, tsup_ptc - tgb), 0.0)
                    q_dhb = np.maximum(0.0, k_base_z[None, :] * (tgb - ta_free[None, :]))
                    g_chb = np.where(need_heat[None, :] & (~free_hb), q_dhb / np.maximum(0.5, VAV_MAX_DISCHARGE_K - tgb), 0.0)
                    g_cap_b = np.maximum(60.0, qhyd_ptc / np.maximum(1.5, VAV_MAX_DISCHARGE_K - tsup_ptc))
                    freq_b = np.where(need_heat[None, :], np.maximum(g_fhb, np.minimum(g_chb, g_cap_b)), 0.0) / AIR_RHO_CP
                else:
                    tgb = np.maximum(t_lo[None, :] + 0.10, t_hi[None, :] - b_k)
                    can_cb = tsup_ptc < (tgb - 0.12)
                    freq_b = np.where(need_cool[None, :] & can_cb, k_base_z[None, :] * (ta_free[None, :] - tgb) / np.maximum(0.15, tgb - tsup_ptc), 0.0) / AIR_RHO_CP
                f1_b = np.sort(freq_b, axis=1)[:, -1]
                p1_b = np.clip(MAX_STATIC_PRESSURE_PA * (f1_b / VAV_MAX_FLOW) ** 2, self._p_min_eff, self._p_max_eff)
                p_mb = np.column_stack([np.full(n_ptc, self._p_min_eff, dtype=np.float64), p1_b])
                pg_b = p_mb.reshape(-1, 1)
                tcmd_gb = np.repeat(tcmd_ptc, 2, axis=0)
                r_gb = np.repeat(r_ptc, 2, axis=0)
                tsup_gb = np.repeat(tsup_ptc, 2, axis=0)
                tmix_gb = np.repeat(tmix_ptc, 2, axis=0)
                qhyd_gb = np.repeat(qhyd_ptc, 2, axis=0)
                freq_gb = np.repeat(freq_b, 2, axis=0)
                fmax_gb = VAV_MAX_FLOW * np.sqrt(pg_b / MAX_STATIC_PRESSURE_PA)
                damp_gb = np.clip(freq_gb / np.maximum(fmax_gb, 1e-4), VAV_MIN_DAMPER, 1.0)
                funr_gb = damp_gb * fmax_gb
                fact_gb = funr_gb * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(np.sum(funr_gb, axis=1, keepdims=True), 1e-6))
                fahu_gb = np.sum(fact_gb, axis=1)
                gact_gb = AIR_RHO_CP * fact_gb
                if int(_TUNE["exact_tret"]):
                    tret_gb = (fact_gb @ ta)[:, None] / np.maximum(fahu_gb[:, None], 1e-6)
                    tmix_gb = r_gb * tret_gb + (1.0 - r_gb) * oat_k
                    tsup_gb = np.minimum(tmix_gb, tcmd_gb)
                    qhyd_gb = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - tsup_gb)
                if any_heat:
                    nh_gb = np.broadcast_to(need_heat[None, :], (n_ptc, n_z)).repeat(2, axis=0)
                    fh_gb = np.repeat(free_hb, 2, axis=0)
                    qrh_h_gb = np.where(nh_gb & (~fh_gb), np.maximum(0.0, (k_base_z[None, :] + gact_gb) * tgb - n_z_vec[None, :] - gact_gb * tsup_gb), 0.0)
                else:
                    nh_gb = np.zeros((2 * n_ptc, n_z), dtype=bool)
                    qrh_h_gb = np.zeros((2 * n_ptc, n_z), dtype=np.float64)
                tnrh_gb = (n_z_vec[None, :] + gact_gb * tsup_gb) / (k_base_z[None, :] + gact_gb)
                qrh_t_gb = np.where((~nh_gb) & (tnrh_gb < t_temper_lim), np.maximum(0.0, (k_base_z[None, :] + gact_gb) * t_temper_lim - n_z_vec[None, :] - gact_gb * tsup_gb), 0.0)
                qrh_gb = np.clip(qrh_h_gb + qrh_t_gb, 0.0, np.minimum(gact_gb * np.maximum(0.0, VAV_MAX_DISCHARGE_K - tsup_gb), qhyd_gb))
                ta_nb = (n_z_vec[None, :] + qrh_gb + gact_gb * tsup_gb) / (k_base_z[None, :] + gact_gb)
                tm_nb = (1.0 - gamma_m_z[None, :]) * tm[None, :] + gamma_m_z[None, :] * ta_nb
                dev_b = np.maximum(0.0, np.maximum(lo[None, :] - ta_nb, ta_nb - hi[None, :]))
                reg_b_m = dev_b * 0.2 if dev_b.max() <= 5.0 else np.where(dev_b <= 5.0, dev_b * 0.2, 1.0 + ((dev_b - 5.0) * 0.2) ** 2)
                reg0_b = (ow[None, :] * reg_b_m).sum(1)
                pfan_b = fahu_gb * pg_b[:, 0] * (2.0 - r_gb[:, 0]) / FAN_EFFICIENCY
                pchill_b = fahu_gb * AIR_RHO_CP * np.maximum(0.0, tmix_gb[:, 0] - tsup_gb[:, 0]) / COOLING_COP
                qgas_b = qrh_gb.sum(1)
                fw_b = qrh_gb / (WATER_RHO_CP * np.maximum(2.0, t_w_avail - tsup_gb))
                dp_b = np.where(qgas_b > 20.0, ((fw_b.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(0.005, self.dp_max), 0.0)
                ppump_b = fw_b.sum(1) * dp_b * PASCALS_PER_BAR / PUMP_EFFICIENCY
                heat_cost_b = np.maximum(0.0, qgas_b - storage_credit_w)
                imm_b = reg0_b + w_elec * (pfan_b + pchill_b + ppump_b) + w_heat * heat_cost_b
                b_blocks.append((pg_b, tcmd_gb, r_gb, tsup_gb, damp_gb, gact_gb, fact_gb, qrh_gb, ta_nb, tm_nb, reg0_b, imm_b))
            if b_blocks:
                p_g = np.vstack([p_g] + [x[0] for x in b_blocks])
                t_cmd_g = np.vstack([t_cmd_g] + [x[1] for x in b_blocks])
                r_g = np.vstack([r_g] + [x[2] for x in b_blocks])
                t_sup_g = np.vstack([t_sup_g] + [x[3] for x in b_blocks])
                dampers = np.vstack([dampers] + [x[4] for x in b_blocks])
                g_act = np.vstack([g_act] + [x[5] for x in b_blocks])
                f_act = np.vstack([f_act] + [x[6] for x in b_blocks])
                q_rh = np.vstack([q_rh] + [x[7] for x in b_blocks])
                ta_next = np.vstack([ta_next] + [x[8] for x in b_blocks])
                tm_next = np.vstack([tm_next] + [x[9] for x in b_blocks])
                regret_0 = np.concatenate([regret_0] + [x[10] for x in b_blocks])
                imm_cost = np.concatenate([imm_cost] + [x[11] for x in b_blocks])
                m_all = ta_next.shape[0]
        if h_roll > 0 and m_all > 1:
            # 1) Lossless quantized state deduplication keeping lowest immediate-cost row per (ta_next, tm_next)
            order = np.argsort(imm_cost, kind="mergesort")
            ta_q = np.rint(ta_next * 1500.0).astype(np.int32)
            tm_q = np.rint(tm_next * 1500.0).astype(np.int32)
            seen: set[tuple[bytes, bytes]] = set()
            uniq_idx_list: list[int] = []
            for idx in order:
                key = (ta_q[idx].tobytes(), tm_q[idx].tobytes())
                if key not in seen:
                    seen.add(key)
                    uniq_idx_list.append(int(idx))

            if len(uniq_idx_list) > 16:
                # 2) Safe Pareto + linearized thermal-bank funnel down to <=16 unique states
                u_arr = np.asarray(uniq_idx_list, dtype=np.intp)
                ta_u = ta_next[u_arr]
                tm_u = tm_next[u_arr]
                eta_air_u = (ca_dt / k_base_z)[None, :]
                proxy_h = w_heat * (eta_air_u * ca_dt[None, :] * np.maximum(0.0, ta_u - t_lo[None, :]).clip(0.0, 2.0)).sum(1)
                c_cool_p = (w_elec / COOLING_COP) * (0.25 if oat_k < float(hi.mean()) else 0.85)
                proxy_c = c_cool_p * (eta_air_u * ca_dt[None, :] * np.maximum(0.0, t_hi[None, :] - ta_u).clip(0.0, 2.0)).sum(1)
                rank_score = imm_cost[u_arr] - proxy_h - proxy_c
                keep_set = {int(u_arr[0]), int(u_arr[int(np.argmin(regret_0[u_arr]))])}
                if pl_active:
                    burst_u = [k for k, iv in enumerate(u_arr) if int(iv) >= n_main_pl]
                    if burst_u:
                        for kb in sorted(burst_u, key=lambda k: float(rank_score[k]))[:2]:
                            keep_set.add(int(u_arr[kb]))
                for kl in np.argsort(rank_score, kind="mergesort"):
                    if len(keep_set) >= 16:
                        break
                    keep_set.add(int(u_arr[int(kl)]))
                cand_idx = np.asarray(sorted(keep_set), dtype=np.intp)
            else:
                cand_idx = np.asarray(uniq_idx_list, dtype=np.intp)
        else:
            cand_idx = np.arange(m_all, dtype=np.intp)

        ta_roll = np.vstack([ta_free[None, :], ta_next[cand_idx]])
        tm_roll = np.vstack([tm_free[None, :], tm_next[cand_idx]])
        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_roll_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
            te_z=(te_free if use_3r_opt else self.te_est[z_idx]),
            ext_area_z=(self.zone_ext_area[z_idx] if use_3r_opt else None),
        )
        cost_off = off_regret_0 + float(roll_fut[0])
        off_tw_fut = roll_tw[:1]

        total_cost_cand = imm_cost[cand_idx] + roll_fut[1:]
        best_pos = int(np.argmin(total_cost_cand))
        best_m = int(cand_idx[best_pos])
        cost_on = float(total_cost_cand[best_pos])
        best_tw_fut = float(roll_tw[1 + best_pos])

        switch_pen = 5e-5
        if int(_TUNE["thaw_v9"]) and ahu_mode == "PRE_ACTIVE" and self.prev_ahu_on[a_idx] == 1 and np.any(ta < t_lo - 0.5):
            switch_pen = 5e-4
        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_pen
        else:
            choose_on = cost_on + switch_pen < cost_off

        if getattr(self, "v29_economic_switching", False) and ahu_mode == "COMFORT":
            choose_on = self._v29_choose_ahu(choose_on, cost_on, cost_off)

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
            "tw_future_need": best_tw_fut,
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
        oat_k = float(ctx["oat_k"])
        w_elec = float(ctx["w_elec"]) * self._k_ahus
        w_heat = float(ctx["w_heat"]) * self._k_ahus

        if ctx["mode"] == "COMFORT":
            self.reheat_avg_w = 0.90 * self.reheat_avg_w + 0.10 * total_reheat if self.reheat_avg_w > 0.0 else total_reheat
        elif ctx["mode"] == "IDLE":
            self.reheat_avg_w = 0.0

        rem_steps = max(0, int(ctx["rem_day_heat_steps"]))
        avg_load_w = (0.50 * self.reheat_avg_w) if ctx["mode"] == "COMFORT" else max(total_reheat, self.reheat_avg_w)
        e_rem_j = avg_load_w * DT_SEC * max(0, rem_steps - 1)

        oat_day_max = float(ctx.get("oat_day_max", oat_k + 6.0))
        is_cold_all_day = bool(ctx.get("is_cold_all_day", oat_day_max < (self.comfort_window[0] - 4.0)))

        if total_reheat <= 20.0:
            if ctx["need_boiler_prewarm"]:
                sp = ctx["prewarm_water_sp"]
            elif ctx["mode"] == "COMFORT" and (not self.is_ashp) and tw_future_need > self.water_min + 1.0 and rem_steps > 2:
                if (not is_cold_all_day) and (ctx["rem_occ_steps"] <= 8 or oat_k > self.comfort_window[0] - 8.0):
                    sp = self.water_min
                else:
                    stored_j = max(0.0, water_temp_now - self.water_min) * BOILER_TANK_CAP_J_PER_K
                    sp = min(self.water_max, max(self.water_min, tw_future_need)) if stored_j < e_rem_j else self.water_min
            else:
                sp = self.water_min
            return 0, float(np.clip(sp, self.water_min, self.water_max)), 0.0, valves, np.zeros(self.num_zones)

        t_w_need_zones = zone_t_sup + zone_reheat_w / np.maximum(HYDRAULIC_CAP_COEFF * 0.94, 1.0)
        t_w_need = float(np.clip(float(t_w_need_zones.max()), self.water_min, self.water_max))

        if self.is_ashp:
            cands = np.unique(
                np.clip(
                    np.concatenate(
                        [
                            np.linspace(t_w_need + 0.3, self.water_max, 7),
                            [t_w_need + 0.4, self.water_max],
                        ]
                    ),
                    max(self.water_min, t_w_need + 0.2),
                    self.water_max,
                )
            )
            dt_c = np.maximum(2.0, cands[:, None] - zone_t_sup[None, :])
            fw_c = zone_reheat_w[None, :] / (WATER_RHO_CP * dt_c)
            dp_c = ((fw_c.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(max(0.005, self.dp_min), self.dp_max)
            p_pump_c = fw_c.sum(1) * dp_c * PASCALS_PER_BAR / PUMP_EFFICIENCY
            best_sp = float(cands[int(np.argmin(w_elec * p_pump_c))])
            t_w_eff = best_sp
            water_sp = best_sp
        else:
            t_w_eff = float(np.clip(water_temp_now, self.water_min, self.water_max))

            tw_req_next = max(t_w_need + 0.4, tw_future_need + 0.4)
            cands = np.unique(
                np.clip(
                    np.array(
                        [
                            self.water_min,
                            t_w_need + 0.4,
                            tw_future_need + 0.4,
                            water_temp_now - 2.0,
                            water_temp_now,
                            min(self.water_max, water_temp_now + BOILER_HEAT_RATE_K_PER_STEP),
                            0.5 * (t_w_need + self.water_max),
                            self.water_max - 4.0,
                            self.water_max,
                        ],
                        dtype=np.float64,
                    ),
                    self.water_min,
                    self.water_max,
                )
            )

            q_loss_now = BOILER_TANK_UA_W_PER_K * max(0.0, water_temp_now - oat_k)
            max_burn_rate = total_reheat + q_loss_now + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
            oat_next = float(self._forecast_oat_seq(oat_k, 1, max_delta=2.0)[0])
            we_next, wh_next = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], np.array([oat_next]))
            we_n = float(we_next[0]) * self._k_ahus
            wh_n = float(wh_next[0]) * self._k_ahus

            f_duty = float(np.clip(self.reheat_avg_w / max(total_reheat, 1.0), 0.15, 1.0)) if ctx["mode"] == "COMFORT" else 1.0
            needed_rate = BOILER_TANK_CAP_J_PER_K * (cands - water_temp_now) / DT_SEC + total_reheat + q_loss_now
            burn_rate = needed_rate.clip(0.0, max_burn_rate)
            tw_next = (water_temp_now + (burn_rate - total_reheat - q_loss_now) * DT_SEC / BOILER_TANK_CAP_J_PER_K).clip(
                self.water_min, self.water_max
            )

            dt_c = np.maximum(2.0, tw_next[:, None] - zone_t_sup[None, :])
            fw_c = zone_reheat_w[None, :] / (WATER_RHO_CP * dt_c)
            dp_c = ((fw_c.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(max(0.005, self.dp_min), self.dp_max)
            p_pump_next = fw_c.sum(1) * dp_c * PASCALS_PER_BAR / PUMP_EFFICIENCY

            loss_next = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, tw_next - oat_next)
            stored_useful_j = np.maximum(0.0, tw_next - self.water_min) * BOILER_TANK_CAP_J_PER_K
            charge_j = np.maximum(0.0, tw_next - max(water_temp_now, tw_req_next)) * BOILER_TANK_CAP_J_PER_K
            if int(_TUNE["plant_coopt"]) and is_cold_all_day and ctx["mode"] == "COMFORT" and int(ctx["rem_occ_steps"]) > 4:
                n_pump_eff = float(min(int(ctx["rem_occ_steps"]), 8))
                unabsorbable_j = np.maximum(0.0, stored_useful_j - e_rem_j) + np.where(
                    stored_useful_j > 0.70 * e_rem_j, charge_j, 0.0
                )
            else:
                n_pump_eff = 1.0
                if is_cold_all_day:
                    unabsorbable_j = np.maximum(0.0, stored_useful_j - e_rem_j) + (
                        np.where(stored_useful_j > 0.35 * e_rem_j, charge_j, 0.0) if ctx["mode"] == "COMFORT" else 0.0
                    )
                else:
                    unabsorbable_j = np.maximum(0.0, stored_useful_j - e_rem_j) + (
                        charge_j if ctx["mode"] == "COMFORT" else 0.0
                    )
            starve_k = np.maximum(0.0, tw_req_next - tw_next)

            costs = (
                we_n * f_duty * n_pump_eff * p_pump_next
                + wh_n * n_pump_eff * loss_next
                + wh_n * (unabsorbable_j / DT_SEC)
                + wh_n * 12.0 * HYDRAULIC_CAP_COEFF * starve_k
            )
            water_sp = float(cands[int(np.argmin(costs))])

            if ctx["mode"] == "COMFORT":
                if not is_cold_all_day:
                    jit_sp = float(
                        np.clip(
                            max(t_w_need, tw_future_need if ctx["rem_occ_steps"] > 6 else self.water_min) + 0.4,
                            self.water_min,
                            self.water_max,
                        )
                    )
                    if oat_k > (self.comfort_window[0] - 9.0) or ctx["hour_f"] >= 10.0 or ctx["rem_occ_steps"] <= 8:
                        water_sp = min(water_sp, jit_sp)
                    if ctx["rem_occ_steps"] <= 4:
                        water_sp = float(self.water_min)
                elif int(_TUNE["use_tank_drain"]):
                    rem_occ_s = int(ctx["rem_occ_steps"])
                    if rem_occ_s <= 14:
                        e_rem_step_w = 0.80 * total_reheat + 0.20 * self.reheat_avg_w
                        e_rem_needed = e_rem_step_w * DT_SEC * max(0, rem_occ_s - 1)
                        t_floor_d = max(self.water_min, t_w_need + 0.5)
                        usable_j = max(0.0, water_temp_now - t_floor_d) * BOILER_TANK_CAP_J_PER_K
                        if usable_j >= 1.05 * e_rem_needed:
                            water_sp = min(water_sp, t_floor_d)
                        if rem_occ_s <= 3 and water_temp_now >= t_w_need + 1.5:
                            water_sp = float(self.water_min)

        dt_coil = np.maximum(2.0, t_w_eff - zone_t_sup)
        fw_req = zone_reheat_w / (WATER_RHO_CP * dt_coil)
        max_fw = float(np.max(fw_req))
        dp_needed = (max_fw * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2
        dp_min_eff = max(0.005, self.dp_min)
        dp_bar = float(np.clip(dp_needed, dp_min_eff, self.dp_max))
        if int(_TUNE["plant_coopt"]) and len(fw_req) >= 2 and ctx["mode"] == "COMFORT" and dp_bar > 0.5:
            idx_max_fw = int(np.argmax(fw_req))
            sec_fw = float(np.partition(fw_req, -2)[-2])
            if max_fw > 1.5 * max(sec_fw, 1e-9):
                _, _, k_b_all = self._implicit_coeffs()
                dp_sec = (sec_fw * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2
                dp_cands = [
                    dp_bar,
                    float(np.clip(0.75 * dp_bar, dp_min_eff, self.dp_max)),
                    float(np.clip(max(0.05, dp_sec), dp_min_eff, self.dp_max)),
                ]
                best_dp = dp_bar
                best_obj = float("inf")
                for dp_c in dp_cands:
                    den_c = VAV_REHEAT_KV * math.sqrt(dp_c) / 3600.0
                    fw_c = np.clip(fw_req / max(den_c, 1e-9), 0.0, 1.0) * den_c
                    p_pump_c = float(np.sum(fw_c)) * dp_c * PASCALS_PER_BAR / PUMP_EFFICIENCY
                    rh_c_out = min(
                        float(zone_reheat_w[idx_max_fw]),
                        float(WATER_RHO_CP * fw_c[idx_max_fw] * dt_coil[idx_max_fw]),
                    )
                    q_loss_out = max(0.0, float(zone_reheat_w[idx_max_fw]) - rh_c_out)
                    dT_loss = q_loss_out / max(float(k_b_all[idx_max_fw]), 1.0)
                    t_full_out = float(ctx["target_lo"][idx_max_fw])
                    reg_out = float(ctx["occ_weight"][idx_max_fw]) * 0.2 * max(
                        0.0, float(ctx["band_lo"][idx_max_fw]) - (t_full_out - dT_loss)
                    )
                    obj_c = w_elec * p_pump_c + 2.0 * reg_out
                    if obj_c < best_obj:
                        best_obj = obj_c
                        best_dp = dp_c
                dp_bar = best_dp

        denom_v = VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
        valves = np.clip(fw_req / max(denom_v, 1e-9), 0.0, 1.0)

        fw_actual = valves * denom_v
        actual_reheat = np.minimum(
            zone_reheat_w,
            WATER_RHO_CP * fw_actual * np.maximum(0.0, t_w_eff - zone_t_sup),
        )

        return 1, water_sp, dp_bar, valves, actual_reheat

    @staticmethod
    def _norm(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return -1.0
        v = 2.0 * (val - lo) / (hi - lo) - 1.0
        return -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        if self.num_zones == 0 or self.num_ahus == 0:
            return {"continuous_action": continuous, "discrete_action": discrete}

        try:
            obs_arr = np.asarray(obs, dtype=np.float64)
            bad_obs = not np.all(np.isfinite(obs_arr))
            if bad_obs:
                missing_occupancy = (
                    int(_TUNE["causal_internal_gains"])
                    and self.num_occ_idx is not None
                    and not np.isfinite(obs_arr[self.num_occ_idx])
                )
                obs_arr = np.nan_to_num(obs_arr, nan=0.0, posinf=1.0, neginf=-1.0)
                if missing_occupancy:
                    obs_arr[self.num_occ_idx] = np.nan
            return self._get_action_core(obs_arr, continuous, discrete)
        except Exception:
            self.action_fallbacks += 1
            continuous = np.nan_to_num(continuous, nan=-1.0, posinf=1.0, neginf=-1.0)
            return {
                "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
                "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
            }

    def _get_action_core(
        self,
        obs_arr: np.ndarray,
        continuous: np.ndarray,
        discrete: np.ndarray,
    ) -> dict[str, np.ndarray]:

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
        use_causal_internal_gains = bool(int(_TUNE["causal_internal_gains"]))
        observed_occupants = None
        if use_causal_internal_gains:
            observed_occupants = self._decode_observed_occupants(obs_arr)
            self._sync_previous_internal_gain(observed_occupants)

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
        if self.step_count > 0:
            self.d_oat_ema = 0.85 * self.d_oat_ema + 0.15 * float(np.clip(oat_k - self.prev_oat, -3.0, 3.0))
        self.oat_hist_24h.append(oat_k)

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

        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown
        if int(_TUNE["ood_v9"]):
            prev_qr = float(np.sum(self.hist_km1["q_rh"])) if self.hist_km1 is not None else 0.0
            if (
                not self.is_ashp
                and self.step_count >= 1
                and self.last_water_sp_cmd is not None
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.25
                and (
                    (water_temp_now - self.prev_water_temp) > 2.7
                    or ((self.prev_water_temp - water_temp_now) > 0.8 and prev_qr < 5000.0)
                )
            ):
                self.is_ashp = True
        elif int(_TUNE["exact_tret"]):
            if (
                not self.is_ashp
                and self.step_count >= 2
                and self.last_water_sp_cmd is not None
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.25
                and (
                    (water_temp_now - self.prev_water_temp) > 3.5
                    or (
                        (self.prev_water_temp - water_temp_now) > 4.0
                        and (float(np.sum(self.hist_km1["q_rh"])) < 15000.0 if self.hist_km1 is not None else False)
                    )
                )
            ):
                self.is_ashp = True
        else:
            if (
                not self.is_ashp
                and self.step_count >= 2
                and self.last_water_sp_cmd is not None
                and (water_temp_now - self.prev_water_temp) > 5.0
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.5
            ):
                self.is_ashp = True

        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):
            hvac_ran = bool(np.any(self.prev_ahu_on > 0)) or (
                self.hist_km1 is not None and float(np.sum(self.hist_km1["q_rh"])) > 20.0
            )
            if hvac_ran:
                if len(self._fd_ta) >= 6:
                    self._run_uext_free_drift_id()
                else:
                    self._fd_aborted = True
                self._fd_done = True
            else:
                self._fd_ta.append(t_meas.copy())
                self._fd_oat.append(float(oat_k))
                if len(self._fd_ta) >= 13:
                    self._run_uext_free_drift_id()
                    self._fd_done = True

        self._observer_step(t_meas, oat_k)

        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)
        ctx = self._compute_step_context(
            obs=obs_arr,
            oat_k=oat_k,
            water_temp_now=water_temp_now,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
            w_elec=w_elec,
            w_heat=w_heat,
        )
        if use_causal_internal_gains:
            ctx["internal_gain_now"] = self._internal_gain(comfort_now, observed_occupants)
            ctx["internal_gain_rollout"] = self._rollout_internal_gain(
                hour_f, comfort_now, comfort_soon, observed_occupants,
            )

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
                w_heat=w_heat,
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
        self.last_water_sp_cmd = water_sp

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

        gain_w_m2 = 10.0 if comfort_now else 2.0
        occ_gain = 100.0 if (comfort_now and has_people) else 0.0
        q_int_cur = self.zone_area * gain_w_m2 + occ_gain
        if use_causal_internal_gains:
            q_int_cur = ctx["internal_gain_now"]

        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
        }
        if use_causal_internal_gains:
            self.hist_km1["comfort_now"] = comfort_now

        if not int(_TUNE["obs_3r3c"]):
            if self.step_count == 0:
                self.te_est = t_meas.copy()
            else:
                c_ext = np.maximum(1.0, self.zone_ext_area * 1.65e5)
                ce_dt = c_ext / DT_SEC
                g_ae = self.u_ext * 2.2
                g_eo = self.u_ext * (2.2 / 1.2)
                self.te_est = np.where(
                    self.zone_ext_area > 0.1,
                    (ce_dt * self.te_est + g_ae * t_meas + g_eo * oat_k) / np.maximum(ce_dt + g_ae + g_eo, 1e-6),
                    t_meas,
                )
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


def c_mass_z_sec(cm_dt_z: np.ndarray, g_am_z: np.ndarray) -> np.ndarray:
    """Slab thermal time constant tau_m = C_mass / G_am (seconds)."""
    return (cm_dt_z * DT_SEC) / np.maximum(g_am_z, 1.0)


def _v23_min_pressure(pressure, positions, floor, header=0.0):
    """Solve for the lowest pressure with identical flow and admissible openings."""
    limit = float(positions.max(initial=0.0))
    if pressure <= 0.0 or limit <= 0.0 or limit >= 1.0 or not np.isfinite(header):
        return pressure, positions
    lower = max(floor, pressure * (limit * limit + header) / (1.0 + header))
    if pressure - lower <= max(1e-8, pressure * 1e-7):
        return pressure, positions
    available = lower * (1.0 + header) - pressure * header
    if available <= 0.0:
        return pressure, positions
    return lower, np.minimum(1.0, positions * math.sqrt(pressure / available))


def _v23_comfort_gain(wait, start, target_margin, occupants, zones):
    """Expected early comfort gain, decayed as normal control recovers."""
    steps = np.arange(12, dtype=float)[:, None]
    # Uniform expected occupancy shares, with zero regret while nobody has arrived.
    attendance = 1.0 - (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** ((steps + 1.0) * max(1, occupants))
    recovery = 1.0 - steps / 12.0
    wait_error = np.maximum(0.0, wait - target_margin)[None, :] * recovery
    start_error = np.maximum(0.0, start - target_margin)[None, :] * recovery
    wait_loss = np.where(wait_error <= 5.0, 0.2 * wait_error, 1.0 + (0.2 * (wait_error - 5.0))**2)
    start_loss = np.where(start_error <= 5.0, 0.2 * start_error, 1.0 + (0.2 * (start_error - 5.0))**2)
    return float((0.6 / max(1, zones)) * np.sum(attendance * (wait_loss - start_loss)))


_V13Policy = TransferPolicy


class TransferPolicy(_V13Policy):
    """V13 with equal-flow pressure minimization and an economic preheat gate."""

    name = "v_23"

    def __init__(self, building_meta_data, action_spec, *, pressure=True, preheat=False):
        super().__init__(building_meta_data, action_spec)
        self.v23_pressure = pressure
        self.v23_preheat = preheat
        # The public generator uses the stock zero-resistance header unless specified.
        header = building_meta_data.get("header_resistance", 0.0)
        self.v23_header = float(header) if isinstance(header, (float, int)) and header >= 0.0 else float("nan")
        self.v23_air_trims = 0
        self.v23_water_trims = 0
        self.h2_pre_active_steps = 0
        self.h2_pre_wait_steps = 0
        self.h2_infeasible_start_steps = 0
        self.v23_energy_rejections = 0

    def _optimize_ahu(self, ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat):
        sol = super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)
        if (
            not self.v23_pressure or not sol["run"] or ctrl["pressure_act_idx"] is None
            or any(self._z_damper_act[i] is None for i in ctrl["zone_indices"])
            or ctx.get("_p_cap_applied", False) or ctx.get("_shoulder_done", False)
        ):
            return sol
        pressure, dampers = _v23_min_pressure(sol["p_static"], sol["dampers"], self._p_min_eff)
        if pressure < sol["p_static"]:
            self.v23_air_trims += 1
            return dict(sol, p_static=pressure, dampers=dampers)
        return sol

    def _solve_hot_water_system(self, zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx):
        original = super()._solve_hot_water_system(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx)
        run, temp, dp, valves, delivered = original
        if not self.v23_pressure or not run or self.water_dp_idx is None:
            return original
        if any(i is None for i in self._z_reheat_act):
            return original
        header = self.v23_header * (VAV_REHEAT_KV * float(valves.sum())) ** 2
        lower, expanded = _v23_min_pressure(dp, valves, self.dp_min, header)
        if lower < dp:
            self.v23_water_trims += 1
            return run, temp, lower, expanded, delivered
        return original


    def _compute_mins_to_next_comfort_start(
        self,
        hour_f: float,
        day_i: int,
        comfort_end: bool,
        comfort_soon: bool,
        empty_holiday: bool,
        early_departed: bool,
    ) -> float | None:
        """General pre-comfort countdown (minutes) handling weekday, Sunday evening, midnight wrap & holidays."""
        if comfort_end or empty_holiday or early_departed:
            return None

        m_start = float(self.morning_start_hour)
        is_weekday_now = day_i < 5
        next_day_weekday = ((day_i + 1) % 7) < 5

        mins: float | None = None
        if is_weekday_now and hour_f < m_start:
            mins = (m_start - hour_f) * 60.0
        elif next_day_weekday:
            # Wrap across midnight (e.g., Sunday evening or weekday late night before next morning_start_hour)
            wrap_mins = (24.0 - hour_f + m_start) * 60.0
            if 0.0 < wrap_mins <= 360.0:
                mins = wrap_mins

        if mins is None or mins <= 0.0 or mins > 360.0:
            return None

        # Respect comfort_mode_soon within 60 min of morning_start (holiday / custom schedule guard)
        if self.comfort_soon_idx is not None and mins <= 60.0 and not comfort_soon:
            return None
        return mins

    def _rollout_building_free_drift(self, n_steps: int, oat_seq: np.ndarray) -> np.ndarray:
        """Full-building free-drift background trajectory (eco internal gains, zero HVAC)."""
        ta = self.t_air_est.copy()
        tm = self.t_mass_est.copy()
        te = self.te_est.copy()
        traj = np.empty((n_steps + 1, self.num_zones), dtype=np.float64)
        traj[0] = ta
        q_int_eco = self.zone_area * 2.0
        zeros = np.zeros(self.num_zones, dtype=np.float64)
        for s in range(n_steps):
            oat_s = float(oat_seq[min(s, len(oat_seq) - 1)])
            ta, tm, te = self._step_3state_implicit(ta, tm, te, oat_s, q_int_eco, zeros, ta, zeros)
            traj[s + 1] = ta
        return traj

    def _h2_rollout_ahu_batch_to_deadline(
        self,
        ctrl: dict[str, Any],
        n_rem: int,
        specs: list[tuple[int, float, bool]],
        ta_bg_traj: np.ndarray,
        oat_seq: np.ndarray,
        goal_lo_all: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rollout of B=(wait_steps, tw_init, prewarm_during_wait) specs ALL the way to deadline.

        - NO early break: runs every step s = 0..n_rem-1 to exact comfort start.
        - Uses START-OF-STEP Tw(s) for hydraulic coil capacity.
        - Includes tempering protection for non-cold zones whenever AHU is ON (matching real VAV physics).
        - Updates Tw(s+1) via exact boiler.py:165-179 tank balance.
        """
        zi = ctrl["zone_indices"]
        n_z = len(zi)
        b_cnt = len(specs)
        ta = np.repeat(self.t_air_est[zi][None, :], b_cnt, axis=0)
        tm = np.repeat(self.t_mass_est[zi][None, :], b_cnt, axis=0)
        te = np.repeat(self.te_est[zi][None, :], b_cnt, axis=0)
        wait_arr = np.asarray([s[0] for s in specs], dtype=np.int32)
        tw = np.asarray([float(np.clip(s[1], self.water_min, self.water_max)) for s in specs], dtype=np.float64)
        pre_arr = np.asarray([bool(s[2]) for s in specs], dtype=bool)

        g_m_eff_all, gamma_m_all, k_base_all = self._implicit_coeffs()
        _, c_e_te_all, c_e_oat_all, alpha_e_all, beta_e_all, gamma_eo_all, has_ext_all = self._ext_coeffs()
        ca_dt = (self.c_air[zi] / DT_SEC)[None, :]
        g_m_z = g_m_eff_all[zi][None, :]
        gamma_z = gamma_m_all[zi][None, :]
        one_m_g = 1.0 - gamma_z
        k_base_z = k_base_all[zi][None, :]
        inv_kb = 1.0 / k_base_z
        c_e_te_z = c_e_te_all[zi][None, :]
        c_e_oat_z = c_e_oat_all[zi][None, :]
        alpha_z = alpha_e_all[zi][None, :]
        beta_z = beta_e_all[zi][None, :]
        gamma_eo_z = gamma_eo_all[zi][None, :]
        has_ext_z = has_ext_all[zi][None, :]
        adj_sub_t = ctrl["adj_sub"].T
        cross_mask = np.ones(self.num_zones, dtype=bool)
        cross_mask[zi] = False
        has_cross = bool(cross_mask.any())
        adj_cross = self.adj_g[zi][:, cross_mask] if has_cross else None
        q_int_eco = (self.zone_area[zi] * 2.0 + self.q_bias[zi])[None, :]
        goal_z = goal_lo_all[zi][None, :]
        inv_nz = 1.0 / max(1, n_z)
        inv_vav = 1.0 / VAV_MAX_FLOW
        p_cap_sprint = min(self._p_max_eff, 1200.0)
        min_wait = int(wait_arr.min())
        running_cost = np.zeros(b_cnt)

        for s in range(n_rem):
            oat_s = float(oat_seq[min(s, len(oat_seq) - 1)])
            q_cross = (adj_cross @ ta_bg_traj[s][cross_mask])[None, :] if has_cross else 0.0
            n_vec = ca_dt * ta + g_m_z * tm + c_e_te_z * te + c_e_oat_z * oat_s + (ta @ adj_sub_t) + q_cross + q_int_eco
            ta_free = n_vec * inv_kb

            tw_eff_s = np.full(b_cnt, self.water_max, dtype=np.float64) if self.is_ashp else tw
            q_draw_s = np.zeros(b_cnt, dtype=np.float64)

            if s < min_wait:
                ta_next = ta_free
            else:
                cold_mask = ta_free < goal_z
                run_row = (s >= wait_arr) & cold_mask.any(axis=1)
                if not bool(run_row.any()):
                    ta_next = ta_free
                else:
                    t_ret_0 = ta.sum(axis=1) * inv_nz
                    t_mix_0 = MAX_RECIRCULATION * t_ret_0 + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_0 = np.minimum(t_mix_0, self.sup_air_max)[:, None]
                    q_hyd_0 = 0.90 * HYDRAULIC_CAP_COEFF * np.maximum(0.0, tw_eff_s[:, None] - t_sup_0)
                    q_def = np.where(cold_mask, np.maximum(0.0, k_base_z * (goal_z - ta_free)), 0.0)
                    g_need = q_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - goal_z)
                    g_hyd_lim = np.maximum(60.0, q_hyd_0 / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_0))
                    f_req = np.where(cold_mask, np.minimum(g_need, g_hyd_lim) * (1.0 / AIR_RHO_CP), 0.0)
                    f_peak = f_req.max(axis=1)
                    p_st = np.clip(MAX_STATIC_PRESSURE_PA * (f_peak * inv_vav) ** 2, self._p_min_eff, p_cap_sprint)[:, None]
                    f_max_p = VAV_MAX_FLOW * np.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
                    dampers = np.clip(f_req / np.maximum(f_max_p, 1e-4), VAV_MIN_DAMPER, 1.0)
                    f_unr = dampers * f_max_p
                    f_act = f_unr * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_unr.sum(axis=1, keepdims=True), 1e-6))
                    f_sum = f_act.sum(axis=1)
                    g_air = AIR_RHO_CP * f_act
                    t_ret_f = np.where(f_sum > 1e-6, (f_act * ta).sum(axis=1) / np.maximum(f_sum, 1e-6), t_ret_0)
                    t_mix_f = MAX_RECIRCULATION * t_ret_f + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_f = np.minimum(t_mix_f, self.sup_air_max)[:, None]
                    q_hyd_f = 0.90 * HYDRAULIC_CAP_COEFF * np.maximum(0.0, tw_eff_s[:, None] - t_sup_f)
                    q_air_cap = g_air * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_f)
                    # Heat cold zones AND temper non-cold zones that would dip below goal_z under d_min!
                    q_rh_need = np.maximum(0.0, (k_base_z + g_air) * goal_z - n_vec - g_air * t_sup_f)
                    q_rh = np.clip(q_rh_need, 0.0, np.minimum(q_air_cap, q_hyd_f))
                    ta_act = (n_vec + q_rh + g_air * t_sup_f) / (k_base_z + g_air)
                    ta_next = np.where(run_row[:, None], ta_act, ta_free)
                    q_draw_s = np.where(run_row, q_rh.sum(axis=1), 0.0)
                    fan_w = f_sum * p_st[:, 0] * (2.0 - MAX_RECIRCULATION) / FAN_EFFICIENCY
                    chill_w = f_sum * AIR_RHO_CP * np.maximum(0.0, t_mix_f - t_sup_f[:, 0]) / COOLING_COP
                    water_flow = q_rh / (WATER_RHO_CP * np.maximum(2.0, tw_eff_s[:, None] - t_sup_f))
                    dp = np.minimum(self.dp_max, (water_flow.max(axis=1) * 3600.0 / VAV_REHEAT_KV)**2)
                    pump_w = water_flow.sum(axis=1) * dp * PASCALS_PER_BAR / PUMP_EFFICIENCY
                    running_cost += we_seq[s] * np.where(run_row, fan_w + chill_w + pump_w, 0.0)

            tm = one_m_g * tm + gamma_z * ta_next
            te = np.where(has_ext_z, alpha_z * ta_next + beta_z * te + gamma_eo_z * oat_s, ta_next)
            ta = ta_next

            # Exact boiler.py:165-179 tank energy balance AFTER step s!
            if self.is_ashp:
                tw[:] = self.water_max
                running_cost += wh_seq[s] * q_draw_s
            else:
                fire = (s >= wait_arr) | pre_arr
                tw_sp_s = np.where(fire, self.water_max, self.water_min)
                loss = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, tw - oat_s)
                needed = BOILER_TANK_CAP_J_PER_K * (tw_sp_s - tw) / DT_SEC + q_draw_s + loss
                max_rate = np.maximum(q_draw_s, 0.0) + loss + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
                burn = np.minimum(np.maximum(needed, 0.0), max_rate)
                running_cost += wh_seq[s] * burn
                tw = np.clip(tw + (burn - q_draw_s - loss) * DT_SEC / BOILER_TANK_CAP_J_PER_K, self.water_min, self.water_max)

        deficit = np.maximum(0.0, goal_z - ta)
        ok_all = np.all(deficit <= 1e-3, axis=1)
        return ta, deficit, ok_all, running_cost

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
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        base_ctx = super()._compute_step_context(
            obs=obs,
            oat_k=oat_k,
            water_temp_now=water_temp_now,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
            w_elec=w_elec,
            w_heat=w_heat,
        )
        if not self.v23_preheat:
            return base_ctx

        comfort_end = bool(base_ctx.get("comfort_end", False))
        is_weekday_now = day_i < 5
        in_work_now = is_weekday_now and (self.morning_start_hour <= hour_f < self.evening_start_hour)
        empty_holiday = bool((base_ctx["mode"] == "IDLE") and in_work_now and (not has_people))
        early_departed = bool(in_work_now and self.workday_seen_occ and (not has_people) and (hour_f >= 13.0))

        mins_to_start = self._compute_mins_to_next_comfort_start(
            hour_f=hour_f,
            day_i=day_i,
            comfort_end=comfort_end,
            comfort_soon=comfort_soon,
            empty_holiday=empty_holiday,
            early_departed=early_departed,
        )
        if mins_to_start is None:
            return base_ctx

        c_lo_def, c_hi_def = self.comfort_window
        c_lo_arr, c_hi_arr = self._read_custom_zone_bands(obs, c_lo_def, c_hi_def, True)
        # Check capacity reachability against true comfort floor c_lo (+ tiny 0.08 K guard)
        reach_target = c_lo_arr + np.clip(self.err_ema, 0.05, 0.15)
        n_rem = max(1, int(math.ceil(mins_to_start / 5.0)))

        # Fast physical lower bound: if no zone is > 3 K below c_lo and > 60 min remain,
        # capacity saturation cannot bind yet -> delegate directly to V13 in 0.05 ms!
        max_cold_now = float(np.max(np.maximum(0.0, c_lo_arr - self.t_air_est)))
        if max_cold_now < 2.0 or (n_rem > 12 and max_cold_now < 5.0):
            return base_ctx

        oat_seq = self._forecast_oat_seq(oat_k, n_rem + 24, max_delta=8.0)
        we_all, wh_all = self._future_tariff_seq(hour_f, day_i, oat_seq[:n_rem])
        ta_bg_traj = self._rollout_building_free_drift(n_rem, oat_seq)
        heat_need_at_deadline = ta_bg_traj[n_rem] < reach_target
        if not bool(heat_need_at_deadline.any()):
            return base_ctx

        # Evaluate ONLY AHUs with substantial heating deficit via 1 vectorized batch rollout (3 specs):
        #   spec 0: wait=1, tw=water_temp_now, prewarm=False (can we wait WITHOUT even prewarming boiler?)
        #   spec 1: wait=1, tw=water_temp_now, prewarm=True  (can we wait if boiler prewarms?)
        #   spec 2: wait=0, tw=water_temp_now, prewarm=True  (what if we start sprint NOW?)
        #   spec 3 (boiler JIT lookahead): wait=max(1, n_blr+1), tw=water_temp_now, prewarm=False
        #          -> if waiting (n_blr+1) steps without boiler prewarm fails, boiler must start prewarming NOW!
        ahu_modes = list(base_ctx.get("ahu_modes", ["PRE_WAIT"] * self.num_ahus))
        eco_lo = float(self.eco_window[0])
        pre_t_lo = np.asarray(base_ctx["target_lo"], dtype=np.float64).copy()
        pre_band_lo = np.asarray(base_ctx["band_lo"], dtype=np.float64).copy()
        pre_t_hi = np.asarray(base_ctx["target_hi"], dtype=np.float64).copy()
        pre_band_hi = np.asarray(base_ctx["band_hi"], dtype=np.float64).copy()
        occ_w_pre = np.asarray(base_ctx["occ_weight"], dtype=np.float64).copy()
        ow_base = 0.6 / max(1, self.num_zones)
        n_blr = 0 if self.is_ashp else int(math.ceil(max(0.0, self.water_max - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP))
        need_blr_h2 = False
        any_h2_override = False

        for ctrl in self.ahu_controllers:
            ai = ctrl["ahu_idx"]
            zi = ctrl["zone_indices"]
            if len(zi) == 0 or not bool(heat_need_at_deadline[zi].any()):
                continue
            # Skip AHUs with mild deficit (< 3 K) when plenty of time (> 45 min) remains
            if n_rem > 9 and float(np.max(np.maximum(0.0, c_lo_arr[zi] - self.t_air_est[zi]))) < 3.0:
                continue

            w_blr_check = min(n_rem, max(1, n_blr + 1))
            specs = [
                (1, water_temp_now, False),
                (1, water_temp_now, True),
                (0, water_temp_now, True),
                (w_blr_check, water_temp_now, False),
            ]
            _, defs, oks, cost = self._h2_rollout_ahu_batch_to_deadline(
                ctrl, n_rem, specs, ta_bg_traj, oat_seq, reach_target, we_all, wh_all
            )
            ok_wait_no_pre = bool(oks[0])
            ok_wait_pre = bool(oks[1])
            ok_now = bool(oks[2])
            ok_blr_delay = bool(oks[3])
            def_wait = defs[1]
            def_now = defs[2]

            margin = reach_target[zi] - c_lo_arr[zi]
            previous_count = getattr(self, 'est_total_occ', 1)
            wait_idx = 1 if base_ctx.get('need_boiler_prewarm', False) else 0
            comfort_gain = _v23_comfort_gain(defs[wait_idx], def_now, margin, previous_count, self.num_zones)
            energy_increase = max(0.0, float(cost[2] - cost[wait_idx]))
            # Discount the predicted comfort gain to allow for causal forecast error.
            economic = comfort_gain > 1.25 * energy_increase + 1e-7
            if economic and not ok_blr_delay and not self.is_ashp:
                need_blr_h2 = True

            # Capacity-constrained override: ONLY override V13 to full-capacity PRE_SPRINT when
            # waiting 1 step genuinely leaves a material deficit (> 0.15 K below reach_target at 06:00)
            # AND starting now actually improves reachability!
            if economic and (not ok_wait_pre) and float(np.max(def_wait)) > 0.15 and (ok_now or float(np.sum(def_now)) < float(np.sum(def_wait)) - 1e-4):
                ahu_modes[ai] = "PRE_ACTIVE"
                any_h2_override = True
                self.h2_pre_active_steps += 1
                if not ok_now:
                    self.h2_infeasible_start_steps += 1
                b_mask = def_wait > 0.05
                pre_t_lo[zi] = np.where(b_mask, reach_target[zi], eco_lo)
                pre_band_lo[zi] = np.where(b_mask, c_lo_arr[zi], eco_lo)
                pre_t_hi[zi] = c_hi_arr[zi]
                pre_band_hi[zi] = c_hi_arr[zi]
                occ_w_pre[zi] = np.where(b_mask, ow_base * 6.0, 0.0)
            else:
                # Unconstrained morning: keep V13's own economic preheat decision untouched!
                self.h2_pre_wait_steps += 1
                if not economic and not ok_wait_pre:
                    self.v23_energy_rejections += 1

        if not any_h2_override:
            if need_blr_h2 and not bool(base_ctx.get("need_boiler_prewarm", False)):
                updated = dict(base_ctx)
                updated["need_boiler_prewarm"] = True
                updated["prewarm_water_sp"] = self.water_max
                return updated
            return base_ctx

        we_pre, wh_pre = self._future_tariff_seq(hour_f, day_i, oat_seq[:2])
        day_occ_steps = max(1, int(round((self.evening_start_hour - self.morning_start_hour) * 12.0)))
        need_blr_final = bool(base_ctx.get("need_boiler_prewarm", False)) or need_blr_h2
        return {
            "mode": "PRE_ACTIVE",
            "ahu_modes": ahu_modes,
            "comfort_end": False,
            "band_lo": pre_band_lo,
            "band_hi": pre_band_hi,
            "occ_weight": occ_w_pre,
            "target_lo": pre_t_lo,
            "target_hi": pre_t_hi,
            "need_boiler_prewarm": need_blr_final,
            "prewarm_water_sp": self.water_max if need_blr_final else self.water_min,
            "rem_occ_steps": n_rem,
            "rem_day_heat_steps": n_rem + day_occ_steps,
            "horizon_steps": 2,
            "oat_k": oat_k,
            "hour_f": hour_f,
            "day_i": day_i,
            "w_elec": w_elec,
            "w_heat": w_heat,
            "oat_day_max": float(base_ctx.get("oat_day_max", oat_k + 6.0)),
            "is_cold_all_day": bool(base_ctx.get("is_cold_all_day", True)),
            "oat_seq": oat_seq[:2],
            "we_seq": we_pre,
            "wh_seq": wh_pre,
            "low_p_cap": None,
        }

def _v24_airside_power(recirc, ret, oat, sat, pressure):
    """Electric watts per cubic metre per second, at fixed airflow and SAT."""
    mixed = oat + recirc * (ret - oat)
    return pressure * (2.0 - recirc) / FAN_EFFICIENCY + (
        AIR_RHO_CP / COOLING_COP * max(0.0, mixed - sat)
    )


def _v24_worst_power_delta(old, new, ret_bounds, oat_bounds, sat, pressure):
    """Maximize candidate minus baseline power over bounded weather and return air."""
    points = [(ret, oat) for ret in ret_bounds for oat in oat_bounds]
    if ret_bounds[0] <= sat <= ret_bounds[1] and oat_bounds[0] <= sat <= oat_bounds[1]:
        points.append((sat, sat))
    # The difference is affine between the two coil hinges, so the only
    # additional extrema are where a hinge crosses a boundary of the box.
    for recirc in (old, new):
        if recirc > 0.0:
            for oat in oat_bounds:
                ret = (sat - (1.0 - recirc) * oat) / recirc
                if ret_bounds[0] <= ret <= ret_bounds[1]:
                    points.append((ret, oat))
        if recirc < 1.0:
            for ret in ret_bounds:
                oat = (sat - recirc * ret) / (1.0 - recirc)
                if oat_bounds[0] <= oat <= oat_bounds[1]:
                    points.append((ret, oat))
    return max(
        _v24_airside_power(new, ret, oat, sat, pressure)
        - _v24_airside_power(old, ret, oat, sat, pressure)
        for ret, oat in points
    )


def _v24_economizer(old, sat, pressure, ret_now_low, oat_now_low, ret_end, oat_end, ret_error, oat_error):
    """Return a new recirculation fraction and a lower bound on the power saved."""
    lo, hi = 0.0, MAX_RECIRCULATION
    slope = ret_now_low - oat_now_low
    required = sat + 0.0001 - oat_now_low
    if slope > 0.0:
        lo = max(lo, required / slope)
    elif slope < 0.0:
        hi = min(hi, required / slope)
    elif required > 0.0:
        return old, 0.0
    if hi < lo:
        return old, 0.0

    ret_bounds = (ret_end - ret_error, ret_end + ret_error)
    oat_bounds = (oat_end - oat_error, oat_end + oat_error)
    proposals = {lo, hi}
    for ret in (*ret_bounds, ret_end):
        for oat in (*oat_bounds, oat_end):
            if abs(ret - oat) > 1e-9:
                proposals.add(min(hi, max(lo, (sat - oat) / (ret - oat))))
    best, best_delta = old, 0.0
    for candidate in sorted(proposals):
        if abs(candidate - old) < 1e-4:
            continue
        delta = _v24_worst_power_delta(old, candidate, ret_bounds, oat_bounds, sat, pressure)
        if delta < best_delta:
            best, best_delta = candidate, delta
    return best, -best_delta


_V23Policy = TransferPolicy


class TransferPolicy(_V23Policy):
    """V23 plus a bounded economizer adjustment after action selection."""

    name = "v_24"

    def __init__(self, building_meta_data, action_spec, *, economizer=True):
        super().__init__(building_meta_data, action_spec)
        self.v24_economizer = economizer
        self.v24_adjustments = 0
        self.v24_estimated_savings_kwh = 0.0

    def _get_action_core(self, obs_arr, continuous, discrete):
        action = super()._get_action_core(obs_arr, continuous, discrete)
        ledger = self.hist_km1
        if not self.v24_economizer or not ledger.get("comfort_now", False):
            return action
        commands, run = action["continuous_action"], action["discrete_action"]
        eligible = []
        for ctrl in self.ahu_controllers:
            index = ctrl["recirc_act_idx"]
            pressure_idx = ctrl["pressure_act_idx"]
            if index is None or pressure_idx is None or not run[ctrl["run_discrete_idx"]]:
                continue
            zones = ctrl["zone_indices"]
            load = ledger["g_air"][zones]
            flow = float(load.sum()) / AIR_RHO_CP
            if flow <= 1e-6 or np.any(ledger["q_rh"][zones] > 1e-3):
                continue
            sat = self.sup_air_min + 0.5 * (float(commands[ctrl["temp_act_idx"]]) + 1.0) * (
                self.sup_air_max - self.sup_air_min
            )
            if np.max(np.abs(ledger["t_sup"][zones] - sat)) > 1e-4:
                continue
            eligible.append((ctrl, zones, load, flow, sat))
        if not eligible:
            return action

        oat_global = float(ledger["oat"])
        oat_shift = float(self._forecast_oat_seq(oat_global, 1)[0]) - oat_global
        oat_error = 0.08 + 0.5 * abs(oat_shift)
        ta_end, _, _ = self._step_3state_implicit(
            self.t_air_est, self.t_mass_est, self.te_est, oat_global, ledger["q_int"],
            ledger["g_air"], ledger["t_sup"], ledger["q_rh"],
        )
        if not np.all(np.isfinite(ta_end)):
            return action
        for ctrl, zones, load, flow, sat in eligible:
            weights = load / float(load.sum())
            ret_now = float(weights @ self.t_air_est[zones])
            ret_end = float(weights @ ta_end[zones])
            error = max(0.08, float(weights @ self.err_ema[zones]))
            oat_idx = ctrl["oat_obs_idx"]
            oat = oat_global if oat_idx is None else self._to_kelvin(
                float(obs_arr[oat_idx]), self.oat_mean, self.oat_std
            )
            pressure = max(
                self._p_min_eff,
                self.static_p_min + 0.5 * (float(commands[ctrl["pressure_act_idx"]]) + 1.0)
                * (self.static_p_max - self.static_p_min),
            )
            index = ctrl["recirc_act_idx"]
            current = float(np.clip(0.5 * (float(commands[index]) + 1.0), 0.0, MAX_RECIRCULATION))
            revised, saving = _v24_economizer(
                current, sat, pressure, ret_now - error, oat - 0.04,
                ret_end, oat + oat_shift, error, oat_error,
            )
            if flow * saving > 0.25:
                commands[index] = self._norm(revised, 0.0, 1.0)
                self.v24_adjustments += 1
                self.v24_estimated_savings_kwh += flow * saving * DT_SEC / 3.6e6
        return action


_V24Policy = TransferPolicy


class TransferPolicy(_V24Policy):
    """V24 with a short economic AHU on/off schedule search."""

    name = "v_25"

    def __init__(self, building_meta_data, action_spec, *, switch_search=True):
        super().__init__(building_meta_data, action_spec)
        self.v25_switch_search = switch_search
        self.v25_searches = 0
        self.v25_lower_rollouts = 0
        self.v25_selected_off_steps = 0

    def _rollout_future_closed_loop(self, *args, **kwargs):
        # Preserve V24 when the input represents an unoccupied or very short horizon.
        horizon = args[2]
        if not self.v25_switch_search or not args[26] or horizon < 2:
            return super()._rollout_future_closed_loop(*args, **kwargs)

        # Leave the final step under the original recovery controller. Lane zero
        # reproduces the original trajectory, including the legacy terminal price.
        branches = min(3, horizon - 1)
        schedules = np.arange(1 << branches, dtype=np.intp)
        lanes = len(schedules)
        n_candidates = len(args[0])
        lane_mask = np.tile(schedules, n_candidates)
        expanded = tuple(np.repeat(state, lanes, axis=0) for state in args[:2])
        costs, water = self._v25_rollout_schedules(
            *expanded, *args[2:], **kwargs, lane_mask=lane_mask, lanes=lanes,
        )
        costs = costs.reshape(n_candidates, lanes)
        water = water.reshape(n_candidates, lanes)
        choices = np.argmin(costs, axis=1)
        best = costs[np.arange(n_candidates), choices]
        # Roundoff at the boundary must not change the nominal plan.
        changed = best < costs[:, 0] - 1e-10
        choices = np.where(changed, choices, 0)
        self.v25_searches += 1
        self.v25_lower_rollouts += int(changed.sum())
        self.v25_selected_off_steps += sum(int(choice).bit_count() for choice in choices)
        rows = np.arange(n_candidates)
        return costs[rows, choices], water[rows, choices]

    def _v25_rollout_schedules(
        self,
        ta_start: np.ndarray,
        tm_start: np.ndarray,
        n_roll: int,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        water_temp_now: float,
        t_ret_est: float,
        ca_dt: np.ndarray,
        cm_dt_z: np.ndarray,
        tm_ref_z: np.ndarray,
        g_am_z: np.ndarray,
        g_m_eff_z: np.ndarray,
        gamma_m_z: np.ndarray,
        k_base_z: np.ndarray,
        u_ext_z: np.ndarray,
        adj_sub: np.ndarray,
        q_inter_ext_z: np.ndarray,
        q_int_z: np.ndarray,
        q_bias_z: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
        ow: np.ndarray,
        rem_occ_steps: int,
        is_comfort: bool,
        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
        *,
        lane_mask: np.ndarray,
        lanes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized time-varying H-step closed-loop rollout over M candidates (shape (M, Z))."""
        m_cnt = ta_start.shape[0]
        if n_roll <= 0:
            return np.zeros(m_cnt, dtype=np.float64), np.full(m_cnt, self.water_min, dtype=np.float64)

        use_3r = bool(int(_TUNE["obs_3r3c"])) and (te_z is not None) and (ext_area_z is not None)
        ta = ta_start.copy()
        tm = tm_start.copy()
        total_fut = np.zeros(m_cnt, dtype=np.float64)
        tw_peak = np.full(m_cnt, self.water_min, dtype=np.float64)

        t_w_f = np.full(
            m_cnt,
            self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )

        n_z = max(1, ta.shape[1])
        inv_nz = 1.0 / n_z
        f_zone_cap = min(VAV_MAX_FLOW, AHU_MAX_FLOW / max(1.0, 0.45 * n_z))
        g_zone_cap = AIR_RHO_CP * f_zone_cap
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)

        ca_dt_2d = ca_dt[None, :]
        g_m_2d = g_m_eff_z[None, :]
        gamma_2d = gamma_m_z[None, :]
        one_minus_gamma_2d = 1.0 - gamma_2d
        k_base_2d = k_base_z[None, :]
        inv_k_base_2d = 1.0 / k_base_2d
        u_ext_2d = u_ext_z[None, :]
        q_fix_2d = (q_inter_ext_z + q_int_z + q_bias_z)[None, :]
        lo_2d = lo[None, :]
        hi_2d = hi[None, :]
        t_lo_2d = t_lo[None, :]
        t_hi_2d = t_hi[None, :]
        ow_2d = ow[None, :]
        adj_sub_t = adj_sub.T
        inv_pump_den = 3600.0 / (0.99 * VAV_REHEAT_KV)
        pump_coeff = PASCALS_PER_BAR / PUMP_EFFICIENCY
        inv_f_vav = 1.0 / VAV_MAX_FLOW
        tw_cap_div = 1.0 / max(HYDRAULIC_CAP_COEFF * 0.90, 1.0)

        for _step in range(n_roll):
            oat_s = float(oat_seq[_step])
            we_s = float(we_seq[_step])
            wh_s = float(wh_seq[_step])

            t_ret_row = (ta.sum(1) * inv_nz).clip(float(ta.min()) - 0.5, float(ta.max()) + 0.5)
            t_mix_cap_f = MAX_RECIRCULATION * t_ret_row + (1.0 - MAX_RECIRCULATION) * oat_s
            can_econ_f = (t_ret_row - oat_s) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            t_sup_cool_f = np.maximum(self.sup_air_min, np.minimum(t_mix_cap_f, 286.0))
            if getattr(self, "v26_hot_alignment", False):
                mechanical = (oat_s >= t_ret_row) & (t_mix_cap_f >= 286.0)
                self.v26_hot_rows += int(mechanical.sum())
                t_sup_cool_f = np.where(mechanical, self.sup_air_min, t_sup_cool_f)
            r_cool_f = np.where(
                can_econ_f & (t_sup_cool_f < t_mix_cap_f),
                ((t_sup_cool_f - oat_s) / np.maximum(t_ret_row - oat_s, 1e-6)).clip(0.0, MAX_RECIRCULATION),
                MAX_RECIRCULATION,
            )
            t_mix_cool_f = r_cool_f * t_ret_row + (1.0 - r_cool_f) * oat_s
            t_sup_heat_f = np.minimum(self.sup_air_max, t_mix_cap_f)
            if use_3r:
                if _step == 0:
                    c_ext_f = np.maximum(1.0, ext_area_z * 1.65e5)
                    ce_dt_f = c_ext_f / DT_SEC
                    g_ae_f = 2.0 * u_ext_z
                    g_eo_f = 2.0 * u_ext_z
                    den_ef = np.maximum(ce_dt_f + g_ae_f + g_eo_f, 1e-9)
                    has_ext_f = (ext_area_z > 0.1)[None, :]
                    alpha_ef = np.where(has_ext_f, (g_ae_f / den_ef)[None, :], 0.0)
                    beta_ef = np.where(has_ext_f, (ce_dt_f / den_ef)[None, :], 0.0)
                    gamma_eof = np.where(has_ext_f, (g_eo_f / den_ef)[None, :], 0.0)
                    c_ete_f = np.where(has_ext_f, (g_ae_f * ce_dt_f / den_ef)[None, :], 0.0)
                    c_eoat_f = np.where(has_ext_f, (g_ae_f * g_eo_f / den_ef)[None, :], u_ext_2d)
                    te_roll = np.broadcast_to(te_z[None, :], (m_cnt, n_z)).copy()
                env_const = c_ete_f * te_roll + c_eoat_f * oat_s + (ta @ adj_sub_t) + q_fix_2d
            else:
                env_const = u_ext_2d * oat_s + (ta @ adj_sub_t) + q_fix_2d

            q_hyd_f = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f - t_sup_heat_f)[:, None]
            ta_f = (ca_dt_2d * ta + g_m_2d * tm + env_const) * inv_k_base_2d
            need_h = ta_f < t_lo_2d
            need_c = ta_f > t_hi_2d
            forced_off = (lane_mask & (1 << _step)) != 0
            any_act = (need_h | need_c).any(1, keepdims=True) & ~forced_off[:, None]

            g_c = np.where(
                need_c & (t_sup_cool_f[:, None] < t_hi_2d - 0.1),
                k_base_2d * (ta_f - t_hi_2d) / np.maximum(0.15, t_hi_2d - t_sup_cool_f[:, None]),
                0.0,
            )
            q_h_def = np.maximum(0.0, k_base_2d * (t_lo_2d - ta_f))
            free_h = need_h & (t_sup_heat_f[:, None] > t_lo_2d + 0.15)
            g_h_free = np.where(free_h, q_h_def / np.maximum(0.15, t_sup_heat_f[:, None] - t_lo_2d), 0.0)
            g_h_coil = np.where(need_h & (~free_h), q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo_2d), 0.0)
            g_h_cap = np.maximum(60.0, q_hyd_f / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_heat_f[:, None]))
            g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

            g_act_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
            f_act_raw = g_act_raw * (1.0 / AIR_RHO_CP)
            f_max_active = f_act_raw.max(1, keepdims=True)
            f_min_step = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_active))
            f_req = np.where(any_act, np.maximum(f_min_step, f_act_raw), 0.0)
            f_sum = f_req.sum(1, keepdims=True)
            f_act = f_req * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
            g_act = AIR_RHO_CP * f_act
            f_ahu = f_act.sum(1)

            dom_cool = need_c.sum(1) > need_h.sum(1)
            t_sup_row = np.where(dom_cool, t_sup_cool_f, t_sup_heat_f)[:, None]
            r_row = np.where(dom_cool, r_cool_f, MAX_RECIRCULATION)
            t_mix_row = np.where(dom_cool, t_mix_cool_f, t_mix_cap_f)

            n_cur = ca_dt_2d * ta + g_m_2d * tm + env_const
            q_rh_need = np.where(
                any_act & (g_act * t_sup_row + n_cur < (k_base_2d + g_act) * t_lo_2d),
                np.maximum(0.0, (k_base_2d + g_act) * t_lo_2d - n_cur - g_act * t_sup_row),
                0.0,
            )
            q_hyd_row = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f[:, None] - t_sup_row)
            q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_row), q_hyd_row)
            q_rh = q_rh_need.clip(0.0, q_rh_cap)

            ta_next = (n_cur + q_rh + g_act * t_sup_row) / (k_base_2d + g_act)
            tm_next = one_minus_gamma_2d * tm + gamma_2d * ta_next

            if is_comfort and int(_TUNE["economic_off_rollout"]):
                # A full AHU's minimum airflow is avoidable when free drift
                # stays inside the scored band through both relevant steps.
                coast = any_act[:, 0] & ((ta_f >= lo_2d) & (ta_f <= hi_2d)).all(1)
                if coast.any():
                    tm_off = one_minus_gamma_2d * tm + gamma_2d * ta_f
                    if rem_occ_steps > _step + 2:
                        oat_next = float(oat_seq[min(_step + 1, n_roll - 1)])
                        env_off_next = (ta_f @ adj_sub_t) + q_fix_2d
                        if use_3r:
                            te_off = np.where(
                                has_ext_f,
                                alpha_ef * ta_f + beta_ef * te_roll + gamma_eof * oat_s,
                                ta_f,
                            )
                            env_off_next += c_ete_f * te_off + c_eoat_f * oat_next
                        else:
                            env_off_next += u_ext_2d * oat_next
                        ta_off_next = (ca_dt_2d * ta_f + g_m_2d * tm_off + env_off_next) * inv_k_base_2d
                        coast &= ((ta_off_next >= lo_2d) & (ta_off_next <= hi_2d)).all(1)

                    ta_next[coast] = ta_f[coast]
                    tm_next[coast] = tm_off[coast]
                    q_rh[coast] = 0.0
                    f_ahu[coast] = 0.0

            max_z_f = f_act.max(1)
            p_f = (MAX_STATIC_PRESSURE_PA * (max_z_f * inv_f_vav) ** 2).clip(MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
            p_fan = f_ahu * p_f * (2.0 - r_row) / FAN_EFFICIENCY
            p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_row - t_sup_row[:, 0]) / COOLING_COP
            q_gas = q_rh.sum(1)
            dt_coil = np.maximum(2.0, t_w_f[:, None] - t_sup_row)
            fw = q_rh / (WATER_RHO_CP * dt_coil)
            dp_bar = np.where(q_gas > 20.0, ((fw.max(1) * inv_pump_den) ** 2).clip(0.005, self.dp_max), 0.0)
            p_pump = fw.sum(1) * dp_bar * pump_coeff

            dev = np.maximum(0.0, np.maximum(lo_2d - ta_next, ta_next - hi_2d))
            reg_mat = dev * 0.2 if dev.max() <= 5.0 else np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
            reg_k = (ow_2d * reg_mat).sum(1)
            eng_k = we_s * (p_fan + p_chill + p_pump) + wh_s * q_gas
            total_fut += reg_k + eng_k

            if _step < 2:
                tw_k = (t_sup_row + q_rh * tw_cap_div).max(1)
                tw_peak = np.maximum(tw_peak, np.where(q_gas > 20.0, tw_k, self.water_min))

            if use_3r:
                te_roll = np.where(has_ext_f, alpha_ef * ta_next + beta_ef * te_roll + gamma_eof * oat_s, ta_next)
            ta = ta_next
            tm = tm_next
            if not self.is_ashp:
                q_loss_s = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, t_w_f - oat_s)
                tw_heat = np.minimum(self.water_max, t_w_f + BOILER_HEAT_RATE_K_PER_STEP)
                tw_idle = np.maximum(self.water_min, t_w_f - q_loss_s * DT_SEC / BOILER_TANK_CAP_J_PER_K)
                t_w_f = np.where(q_gas > 20.0, tw_heat, tw_idle)

        if is_comfort and rem_occ_steps > n_roll + 2:
            oat_end = float(oat_seq[-1])
            we_end = float(we_seq[-1])
            wh_end = float(wh_seq[-1])
            if use_3r:
                env_end = c_ete_f * te_roll + c_eoat_f * oat_end + (ta @ adj_sub_t) + q_fix_2d
            else:
                env_end = u_ext_2d * oat_end + (ta @ adj_sub_t) + q_fix_2d
            ta_drift_end = (ca_dt_2d * ta + g_m_2d * tm + env_end) * inv_k_base_2d - ta

            band_span = np.maximum(0.0, t_hi_2d - t_lo_2d)
            bank_h = np.where(ta_drift_end < -0.005, np.minimum(np.maximum(ta - t_lo_2d, 0.0), band_span), 0.0)
            bank_c = np.where(ta_drift_end > 0.005, np.minimum(np.maximum(t_hi_2d - ta, 0.0), band_span), 0.0)
            tm_ref_2d = tm_ref_z[None, :]
            bank_tm_h = np.where(ta_drift_end < -0.005, (tm - tm_ref_2d).clip(0.0, 2.5), 0.0)
            bank_tm_c = np.where(ta_drift_end > 0.005, (tm_ref_2d - tm).clip(0.0, 2.5), 0.0)

            eta_air = ca_dt * (1.0 / k_base_z)
            t_rem_sec = float(rem_occ_steps - n_roll) * DT_SEC
            tau_m = c_mass_z_sec(cm_dt_z, g_am_z)
            frac_keep = g_am_z / np.maximum(g_am_z + u_ext_z, 1.0)
            u_rem = 1.0 - np.exp(-t_rem_sec / np.maximum(tau_m, DT_SEC))

            nominal_air = ta.reshape(-1, lanes, n_z)[:, 0, :]
            t_ret_end = float(nominal_air.sum() / nominal_air.size)
            t_mix_end = MAX_RECIRCULATION * t_ret_end + (1.0 - MAX_RECIRCULATION) * oat_end
            cool_free = (t_ret_end - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA) and (t_mix_end <= 286.15)

            if int(_TUNE["sym_bank_v9"]):
                cold_str = float(np.clip((float(np.mean(lo)) - oat_day_max) / 8.0, 0.0, 1.0))
                d_tm_h = np.where(
                    ta_drift_end < -0.005,
                    np.where(tm >= tm_ref_2d, tm - tm_ref_2d, 0.45 * (tm - tm_ref_2d)).clip(-0.8, 2.5),
                    0.0,
                )
                d_tm_c = np.where(
                    ta_drift_end > 0.005,
                    np.where(tm_ref_2d >= tm, tm_ref_2d - tm, 0.45 * (tm_ref_2d - tm)).clip(-0.6, 2.5),
                    0.0,
                )
                eta_air_h = (0.85 + 0.15 * cold_str) * eta_air
                eta_mass_h = eta_air_h * frac_keep * (0.65 + 0.35 * cold_str) * u_rem
                wh_bank = (0.85 + 0.15 * cold_str) * wh_end
                eta_air_c = eta_air_h
                eta_mass_c = eta_mass_h
                if is_cold_all_day:
                    c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)
                else:
                    c_cool_fut = (
                        ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))
                        if cool_free
                        else 0.85 * (we_end / COOLING_COP)
                    )
                val_bank = (
                    wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * d_tm_h).sum(1)
                    + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * d_tm_c).sum(1)
                )
            else:
                if is_cold_all_day:
                    eta_air_h = eta_air
                    eta_mass_h = eta_air * frac_keep * u_rem
                    wh_bank = wh_end
                    eta_air_c = eta_air
                    eta_mass_c = eta_mass_h
                    c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)
                else:
                    eta_air_h = 0.85 * eta_air
                    eta_mass_h = eta_air_h * frac_keep * (0.65 * u_rem)
                    wh_bank = 0.85 * wh_end
                    eta_air_c = eta_air_h
                    eta_mass_c = eta_mass_h
                    c_cool_fut = (
                        ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))
                        if cool_free
                        else 0.85 * (we_end / COOLING_COP)
                    )

                val_bank = (
                    wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                    + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
                )
            total_fut -= val_bank

        tail_min_rem = (n_roll + 1) if int(_TUNE["ctrl_v9"]) else n_roll
        if is_comfort and rem_occ_steps > tail_min_rem:
            dev_end = np.maximum(0.0, np.maximum(lo_2d - ta, ta - hi_2d))
            tail_steps = np.minimum(float(rem_occ_steps - n_roll), 2.5 + dev_end / 0.3)
            reg_e = dev_end * 0.2 if dev_end.max() <= 5.0 else np.where(dev_end <= 5.0, dev_end * 0.2, 1.0 + ((dev_end - 5.0) * 0.2) ** 2)
            total_fut += (tail_steps * ow_2d * reg_e).sum(1)

        return total_fut, tw_peak

def _v26_transfer_heat(heat, lower, upper, deadline, sensitivity, goal, recipients):
    """Move heat from secure zones to zones with deadline shortfalls."""
    excess = np.maximum(0.0, deadline - goal) / sensitivity
    shortfall = np.maximum(0.0, goal - deadline) / sensitivity
    give = np.minimum(np.maximum(0.0, heat - lower), excess)
    take = np.where(recipients, np.minimum(np.maximum(0.0, upper - heat), shortfall), 0.0)
    budget = min(float(give.sum()), float(take.sum()))
    if budget <= 1e-4:
        return heat
    revised = heat - give * (budget / give.sum())
    order = np.argsort(-sensitivity, kind="stable")
    available = np.maximum(0.0, budget - np.r_[0.0, np.cumsum(take[order][:-1])])
    revised[order] += np.minimum(take[order], available)
    return revised


_V25Policy = TransferPolicy


class TransferPolicy(_V25Policy):
    """V25 with deadline-aware reheat allocation and hot rollout alignment."""

    name = "v_26"

    def __init__(self, building_meta_data, action_spec, *, reheat_allocation=True, hot_alignment=True):
        super().__init__(building_meta_data, action_spec)
        self.v26_reheat_allocation = reheat_allocation
        self.v26_hot_alignment = hot_alignment
        self.v26_preheat_searches = 0
        self.v26_heat_transfers = 0
        self.v26_transferred_kwh = 0.0
        self.v26_hot_rows = 0

    def _optimize_ahu(self, ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat):
        sol = super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)
        if (
            not self.v26_reheat_allocation or not sol["run"] or ctx["comfort_end"]
            or self.is_ashp or not int(_TUNE["obs_3r3c"]) or not ctx.get("is_cold_all_day", False)
            or ctx.get("_p_cap_applied", False) or ctx.get("_shoulder_done", False)
            or ctx.get("low_p_cap") is not None
            or ctx["ahu_modes"][ctrl["ahu_idx"]] != "PRE_ACTIVE"
        ):
            return sol
        zones = ctrl["zone_indices"]
        horizon = int(ctx["rem_occ_steps"])
        heat = sol["reheat_w"]
        if len(zones) < 2 or horizon < 2 or float(heat.sum()) <= 20.0:
            return sol
        if any(self._z_reheat_act[z] is None for z in zones):
            return sol
        air = self.t_air_est[zones]
        mass = self.t_mass_est[zones]
        exterior = self.te_est[zones]
        active = ctx["occ_weight"][zones] > 0.0
        lo = self.comfort_window[0] + np.clip(self._err_neg_ema[zones], 0.02, 0.20)
        flow = sol["g_air"]
        supply = sol["t_sup_actual"]
        gm, gamma, base = (coefficient[zones] for coefficient in self._implicit_coeffs())
        ext = self._ext_coeffs()
        ce, co, alpha, beta, gamma_o, has_ext = (coefficient[zones] for coefficient in ext[1:])
        ca = self.c_air[zones] / DT_SEC
        denominator = base + flow
        internal = ctx.get("internal_gain_now", self.zone_area * 2.0)[zones]
        fixed = (self.adj_g[zones] @ self.t_air_est) + internal + self.q_bias[zones] + flow * supply
        initial_air = air
        reference = ca * air + gm * mass + ce * exterior + co * oat_k + fixed
        next_air = (reference + heat) / denominator
        hold_floor = np.minimum(next_air, np.maximum(initial_air, self.eco_window[0]))
        heat_floor = np.maximum(0.0, denominator * hold_floor - reference)
        forecast = self._forecast_oat_seq(oat_k, horizon - 1)
        temperatures = np.r_[oat_k, forecast]

        # Local air, slab and exterior wall response with the chosen airflow.
        # Neighbor temperatures and heat delivery are held at their current estimate.
        da = np.zeros(len(zones))
        dm = da.copy()
        de = da.copy()
        for step, outside in enumerate(temperatures):
            air = (ca * air + gm * mass + ce * exterior + co * outside + fixed + heat) / denominator
            mass = (1.0 - gamma) * mass + gamma * air
            exterior = np.where(has_ext, alpha * air + beta * exterior + gamma_o * outside, air)
            da = (ca * da + gm * dm + ce * de + float(step == 0)) / denominator
            dm = (1.0 - gamma) * dm + gamma * da
            de = np.where(has_ext, alpha * da + beta * de, da)

        water_delta = max(0.0, water_temp_now - supply)
        hydraulic = WATER_RHO_CP * VAV_REHEAT_KV * math.sqrt(self.dp_max) * water_delta / 3600.0
        maximum = np.minimum(flow * max(0.0, VAV_MAX_DISCHARGE_K - supply), hydraulic)
        self.v26_preheat_searches += 1
        revised = _v26_transfer_heat(heat, heat_floor, maximum, air, np.maximum(da, 1e-10), lo, active)
        moved = float(np.maximum(0.0, revised - heat).sum())
        if moved <= 1e-4:
            return sol
        self.v26_heat_transfers += 1
        self.v26_transferred_kwh += moved * DT_SEC / 3.6e6
        return dict(sol, reheat_w=revised)


def _v27_flow_for_temperature(balance, free, target, supply, vav_cap, p_min, p_max):
    """Lowest pressure and flow for the requested zone temperatures at a fixed SAT."""
    cooling = np.maximum(0.0, free - target)
    heating = np.maximum(0.0, target - free)
    if np.any((cooling > 1e-7) & (target - supply < 0.10)):
        return None
    if np.any((heating > 1e-7) & (VAV_MAX_DISCHARGE_K - target < 0.10)):
        return None
    need = balance * (
        cooling / np.maximum(0.10, target - supply)
        + heating / np.maximum(0.10, VAV_MAX_DISCHARGE_K - target)
    ) / AIR_RHO_CP
    pressure = max(p_min, MAX_STATIC_PRESSURE_PA * (float(need.max()) / vav_cap) ** 2)
    if pressure > p_max + 1e-6:
        return None
    full = vav_cap * math.sqrt(pressure / MAX_STATIC_PRESSURE_PA)
    flow = np.maximum(need, VAV_MIN_DAMPER * full)
    if float(flow.sum()) > AHU_MAX_FLOW + 1e-7:
        return None
    return pressure, flow, np.clip(flow / full, VAV_MIN_DAMPER, 1.0)


_V26Policy = TransferPolicy


class TransferPolicy(_V26Policy):
    """Recompute a feasible lower-cost air distribution around V26's comfort temperatures."""

    name = "v_27"

    def __init__(self, building_meta_data, action_spec, *, flow_projection=True):
        super().__init__(building_meta_data, action_spec)
        self.v27_flow_projection = flow_projection
        self.v27_heating_proposals = 0
        self.v27_cooling_proposals = 0
        self.v27_heating_adjustments = 0
        self.v27_cooling_adjustments = 0
        self.v27_projected_gas_kwh = 0.0
        self.v27_projected_electric_kwh = 0.0

    def _optimize_ahu(self, ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat):
        old = super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)
        if (
            not self.v27_flow_projection or not old["run"] or not ctx["comfort_end"]
            or self.is_ashp or not int(_TUNE["obs_3r3c"]) or ctrl["pressure_act_idx"] is None
            or ctx.get("_p_cap_applied", False) or ctx.get("_shoulder_done", False)
            or ctx.get("low_p_cap") is not None
        ):
            return old
        zones = ctrl["zone_indices"]
        if len(zones) == 0 or any(self._z_damper_act[z] is None or self._z_reheat_act[z] is None for z in zones):
            return old
        ta = self.t_air_est[zones]
        old_flow = old["f_act"]
        old_heat = old["reheat_w"]
        if float(old_flow.sum()) < 1e-6 or float(old_flow.sum()) >= AHU_MAX_FLOW - 1e-5:
            return old
        recirc = old["recirc"]
        old_sat = old["t_sup_actual"]
        old_command = old["t_sup_cmd"]
        return_now = self._v27_return(old_flow, ta)
        mix_now = recirc * return_now + (1.0 - recirc) * oat_k
        heating = float(old_heat.sum()) > 20.0 and old_sat <= ta.min() and abs(mix_now - old_sat) < 1e-4
        cooling = float(old_heat.max()) <= 1e-3 and mix_now > old_sat + 0.15 and abs(old_command - old_sat) < 1e-4
        if not (heating or cooling):
            return old
        if heating:
            self.v27_heating_proposals += 1
        else:
            self.v27_cooling_proposals += 1

        gm, gamma, balance = (value[zones] for value in self._implicit_coeffs())
        _, ce, co, alpha, _, _, _ = (value[zones] for value in self._ext_coeffs())
        ca = self.c_air[zones] / DT_SEC
        q_int = ctx.get("internal_gain_now", self.zone_area * 10.0)[zones]
        numerator = ca * ta + gm * self.t_mass_est[zones] + ce * self.te_est[zones] + co * oat_k
        numerator += self.adj_g[zones] @ self.t_air_est + q_int + self.q_bias[zones]
        free = numerator / balance
        old_g = old_flow * AIR_RHO_CP
        old_next = (numerator + old_g * old_sat + old_heat) / (balance + old_g)
        oat_end = float(self._forecast_oat_seq(oat_k, 1)[0])
        base_elec, base_water = self._v27_device_power(
            old_flow, old_next, old_heat, old_sat, old_command, old["p_static"], recirc, oat_end, water_temp_now,
        )
        target = old_next.copy()
        if cooling:
            old_floor = VAV_MIN_DAMPER * self._vav_max_flow * math.sqrt(old["p_static"] / MAX_STATIC_PRESSURE_PA)
            floor_z = old_flow <= old_floor + 1e-5
            offset = np.clip(0.35 * self.err_ema[zones], 0.01, 0.03)
            target = np.where(floor_z, np.maximum(old_next, ctx["target_hi"][zones] - offset), old_next)
        proposals = (old_sat,) if heating else np.unique(np.minimum(self.sup_air_max, old_sat + np.array([0.0, 0.3, 0.8, 1.5, 2.5])))
        best = old
        best_score = 0.0
        best_elec = base_elec
        for sat_seed in proposals:
            supply = float(sat_seed)
            command = old_command if heating else supply
            pressure_cap = old["p_static"]
            converged = not heating
            for _ in range(8 if heating else 1):
                physical = _v27_flow_for_temperature(balance, free, target, supply,
                                                     self._vav_max_flow, self._p_min_eff, pressure_cap)
                if physical is None:
                    break
                pressure, flow, dampers = physical
                mix = recirc * self._v27_return(flow, ta) + (1.0 - recirc) * oat_k
                supply_real = min(mix, command)
                if not heating or abs(supply - supply_real) <= 1e-5:
                    converged = True
                    break
                supply = supply_real
            if physical is None or not converged:
                continue
            if cooling and (mix < command + max(0.12, float(flow @ self.err_ema[zones] / flow.sum()))):
                continue
            g = AIR_RHO_CP * flow
            heat = (balance + g) * target - numerator - g * supply if heating else np.zeros_like(old_heat)
            if heating:
                hydraulic = (0.99 * WATER_RHO_CP * VAV_REHEAT_KV * math.sqrt(self.dp_max)
                             * max(0.0, water_temp_now - supply) / 3600.0)
                ceiling = np.minimum(g * max(0.0, VAV_MAX_DISCHARGE_K - supply), hydraulic)
                if np.any(heat < -1e-3) or np.any(heat > ceiling + 1e-3):
                    continue
                heat = np.maximum(0.0, heat)
            ta_end = (numerator + g * supply + heat) / (balance + g)
            if np.any(ta_end > target + 1e-4) or np.any(ta_end < old_next - 0.10):
                continue
            electric, water = self._v27_device_power(
                flow, ta_end, heat, supply, command, pressure, recirc, oat_end, water_temp_now,
            )
            if heating and (water.max() > base_water.max() + 1e-9 or water.sum() > base_water.sum() + 1e-9):
                continue
            debt = 0.0
            if cooling and ctx["rem_occ_steps"] > 1:
                debt = float((np.maximum(0.0, ta_end - old_next) * (ca + gm * gamma + ce * alpha)).sum())
            score = w_elec * (electric - base_elec + debt / COOLING_COP) + w_heat * float(heat.sum() - old_heat.sum())
            if score < best_score - w_elec * 0.25:
                best_score = score
                best_elec = electric
                best = dict(old, p_static=pressure, dampers=dampers, f_act=flow, g_air=g,
                            t_sup_actual=supply, t_sup_cmd=command, reheat_w=heat,
                            t_ret=self._v27_return(flow, ta))
        if best is not old:
            if heating:
                self.v27_heating_adjustments += 1
            else:
                self.v27_cooling_adjustments += 1
            self.v27_projected_electric_kwh += (base_elec - best_elec) * DT_SEC / 3.6e6
            self.v27_projected_gas_kwh += float(old_heat.sum() - best["reheat_w"].sum()) * DT_SEC / 3.6e6
        return best

    @staticmethod
    def _v27_return(flow, temperatures):
        return float(flow @ temperatures) / max(1e-8, float(flow.sum()))

    def _v27_device_power(self, flow, endpoint, heat, sat, command, pressure, recirc, oat_end, water_temperature):
        total = float(flow.sum())
        fan = total * pressure * (2.0 - recirc) / FAN_EFFICIENCY
        mixed = recirc * self._v27_return(flow, endpoint) + (1.0 - recirc) * oat_end
        chiller = total * AIR_RHO_CP * max(0.0, mixed - command) / COOLING_COP
        water = heat / (WATER_RHO_CP * max(2.0, water_temperature - sat))
        pump = 0.0
        if float(heat.sum()) > 20.0:
            dp = np.clip((float(water.max()) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2,
                         max(0.005, self.dp_min), self.dp_max)
            pump = float(water.sum()) * dp * PASCALS_PER_BAR / PUMP_EFFICIENCY
        return fan + chiller + pump, water


_V27SwitchBaseline = TransferPolicy


class TransferPolicy(_V27SwitchBaseline):
    """Price occupied AHU transitions by predicted comfort and metered loads."""

    name = "v_29"

    def __init__(self, building_meta_data, action_spec, *, economic_switching=True):
        super().__init__(building_meta_data, action_spec)
        self.v29_economic_switching = economic_switching
        self.v29_switch_comparisons = 0
        self.v29_earlier_stops = 0
        self.v29_earlier_starts = 0

    def _v29_choose_ahu(self, inherited, on_cost, off_cost):
        self.v29_switch_comparisons += 1
        difference = on_cost - off_cost
        if not math.isfinite(difference) or abs(difference) <= 1e-12:
            return inherited
        selected = difference < 0.0
        if selected != inherited:
            if selected:
                self.v29_earlier_starts += 1
            else:
                self.v29_earlier_stops += 1
        return selected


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
