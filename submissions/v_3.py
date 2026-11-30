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
VAV_REHEAT_KV = 0.108  # m^3 / (giờ * sqrt(bar))

MIN_STATIC_PRESSURE_PA = 200.0
MAX_STATIC_PRESSURE_PA = 2000.0
MAX_RECIRCULATION = 0.70
COOLING_COP = 3.5
FAN_EFFICIENCY = 0.90
ECON_K_PER_PA = COOLING_COP / (FAN_EFFICIENCY * AIR_RHO_CP)  # ~0.0032215 K/Pa

# Bơm nước nóng (pump.py): P_pump = F_w * rho_w * g * head / eta
# Khi dP (bar) -> head = dP * 1e5 / (rho_w * g), nên P_pump ≈ F_w * dP * 1e5 / 0.98
PUMP_EFFICIENCY = 0.98
PASCALS_PER_BAR = 100000.0

# Tham số mặc định khi metadata thiếu
DEF_SUP_AIR_MIN_K = 285.0
DEF_SUP_AIR_MAX_K = 305.0
DEF_WATER_MIN_K = 310.0
DEF_WATER_MAX_K = 350.0
DEF_DP_MIN_BAR = 0.0
DEF_DP_MAX_BAR = 20.0

# Tham số biểu giá điện TOU (cents/kWh), phát thải carbon (kg/MWh) & mẫu số chuẩn hóa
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
C_ELEC_PER_AHU = 80000.0
C_GAS_PER_AHU = 205000.0

# Hằng số tốc độ tăng nhiệt tối đa bình boiler (~0.5 K/phút = 2.5 K/bước) & công suất thủy lực tối đa
BOILER_HEAT_RATE_K_PER_STEP = 2.5
HYDRAULIC_CAP_COEFF = WATER_RHO_CP * (VAV_REHEAT_KV * math.sqrt(DEF_DP_MAX_BAR) / 3600.0)  # 560.8 W/K


# Tham số tinh chỉnh (có thể ghi đè bằng biến môi trường V3_TUNE='{"k": v}' khi thử nghiệm cục bộ)
_TUNE_DEFAULTS = {
    "water_hold": 1,      # 1: giữ nhiệt độ bình nước thay vì xả về water_min khi đang sưởi
    "w_extra": 1.0,       # K cộng thêm vào nhiệt độ nước tối thiểu cần thiết khi sưởi
    "night_hold": -1.0,   # >=0: giữ zone cao hơn biên eco dưới m (K) ngoài giờ; <0: tắt
    "night_w": 1.0,       # hệ số trọng số phạt cho chế độ giữ ban đêm
    "pre_win": 150.0,     # phút tối đa của cửa sổ tiền điều hòa buổi sáng
    "pre_fac": 1.65,      # hệ số nhân thời gian cần để tiền điều hòa
}
try:
    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V3_TUNE", "{}"))}
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


class TransferPolicy:
    """Bộ điều khiển Vật lý Tàng ẩn (Implicit 2R2C Kalman + Multi-Step Economic MPC) v3."""

    name = "v_3"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        # Kích thước không gian hành động & bảng chỉ số (không hardcode vị trí)
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        # Lịch trình nhiệt độ của tòa nhà
        self.comfort_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        # Hằng số chuẩn hóa quan sát
        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        self.zone_temp_std = float(zt_norm.get("sample_std", 5.0))

        oat_norm = obs_norm.get("outside_air_temperature_sensor", {})
        self.oat_mean = float(oat_norm.get("sample_mean", 295.0))
        self.oat_std = float(oat_norm.get("sample_std", 10.0))

        pct_norm = obs_norm.get("supply_air_damper_percentage_command", {})
        self.pct_mean = float(pct_norm.get("sample_mean", 0.5))
        self.pct_std = float(pct_norm.get("sample_std", 0.5))

        # Giới hạn hành động liên tục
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

        # Bảng tra cứu chỉ số O(1)
        self._build_index_tables()

        # Mô hình nhiệt 2 trạng thái ẩn + Kalman + nhận dạng trực tuyến (C_a, U_ext, Q_bias)
        self._init_thermal_model_and_observer()

        # Lưới (P_static, T_sup_cmd) tinh gọn cho tối ưu AHU
        self._build_ahu_search_grids()

        # Trạng thái theo dõi quá trình mô phỏng
        self.step_count = 0
        self.prev_oat = 293.0
        self.oat_ema_slow = 293.0
        self.prev_water_temp = 340.0
        self.prev_comfort_now = False

        # Theo dõi occupancy bất biến với hằng số chuẩn hóa
        self.min_occ_obs = float("inf")
        self.max_occ_obs = float("-inf")
        self.workday_zero_occ_steps = 0
        self.workday_seen_occ = False
        self.last_day_idx = -1

        # Lưu trạng thái chấp hành bước trước để tái tạo chính xác (G_air_prev, Q_rh_prev)
        self.prev_ahu_on = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_sup_temp = np.full(self.num_ahus, 293.0, dtype=np.float64)
        self.prev_ahu_pressure = np.full(self.num_ahus, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        self.prev_ahu_t_ret = np.full(self.num_ahus, 294.0, dtype=np.float64)
        self.prev_zone_g_air = np.zeros(self.num_zones, dtype=np.float64)
        self.prev_zone_t_sup = np.full(self.num_zones, 293.0, dtype=np.float64)
        self.prev_zone_q_rh = np.zeros(self.num_zones, dtype=np.float64)

    # Khởi tạo & Ánh xạ chỉ số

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
                        "damper_obs_idx": self._find_obs(
                            f"{vav_id}_supply_air_damper_percentage_command"
                        ),
                        "reheat_obs_idx": self._find_obs(
                            f"{vav_id}_reheat_valve_percentage_command"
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
        """Trích xuất diện tích sàn (m^2) và diện tích tường ngoài (m^2) từng zone từ zone_map."""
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

            # Ô biên tiếp giáp tường ngoài (tường ngoài mở rộng 2-3 ô lưới)
            ext_dilated = _scipy_ndimage.binary_dilation(exterior, iterations=3)
            cv_area_m2 = 0.2 * 0.2
            wall_height_m = 3.0

            comp_sizes = np.bincount(labeled.ravel())
            comp_ext = np.bincount(labeled[ext_dilated & interior].ravel(), minlength=n_comp + 1)

            for i, z in enumerate(self.zones):
                rnum = z["room_num"]
                if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                    areas[i] = max(18.0, float(comp_sizes[rnum]) * cv_area_m2)
                    ext_len_m = float(comp_ext[rnum]) * 0.2 * 0.42
                    ext_wall_areas[i] = max(0.0, ext_len_m * wall_height_m)
        except Exception:
            pass

        return areas, ext_wall_areas

    def _init_thermal_model_and_observer(self) -> None:
        """Khởi tạo tham số vật lý 2R2C thực tế (khớp với solver backward-Euler)."""
        self.zone_area, self.zone_ext_area = self._extract_geometry_priors()

        # Nút nhanh: không khí (~3618 J/m^2K) + lớp bề mặt tường mỏng (~5000 J/m^2K)
        self.c_air = np.clip(self.zone_area * 8.5e3, 1.5e5, 3.0e6)
        self.c_air_min = np.clip(self.zone_area * 3.6e3, 6.0e4, 1.5e6)
        self.c_air_max = np.clip(self.zone_area * 2.8e4, 4.0e5, 8.0e6)

        # Nút chậm: sàn bê tông & nội thất (~69 kJ/(m^2 K) trong config.gin)
        self.c_mass = np.clip(self.zone_area * 6.9e4, 1.0e6, 2.0e7)
        # Độ dẫn ghép sàn - không khí: k/z = 15/3 = 5.0 W/(m^2 K)
        self.g_am = np.clip(self.zone_area * 5.0, 80.0, 2500.0)
        # Độ dẫn mặt dựng U_ext: khởi tạo ~1.35 W/(m^2 K) cho tường ngoài (0.5 W/K tối thiểu)
        self.u_ext = np.clip(self.zone_ext_area * 1.35, 0.5, 600.0)
        self.u_ext_min = np.maximum(0.2, self.zone_ext_area * 0.25)
        self.u_ext_max = np.maximum(40.0, self.zone_ext_area * 12.0 + 30.0)

        # Nhiễu tải nhiệt liên phòng (giới hạn chặt theo diện tích ±25 W/m^2 để không bao giờ ảo giác)
        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 25.0, 400.0, 4000.0)

        # Trạng thái bộ quan sát 2 nút [T_air, T_mass]
        self.t_air_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_mass_est = np.full(self.num_zones, 294.0, dtype=np.float64)

        self.kalman_P = np.zeros((self.num_zones, 2, 2), dtype=np.float64)
        self.kalman_P[:, 0, 0] = 0.25
        self.kalman_P[:, 1, 1] = 1.5

        self.kf_q_air = 0.03
        self.kf_q_mass = 0.006
        # Cảm biến nhiệt độ vùng trong simulator không có nhiễu đo -> tin gần như tuyệt đối phép đo T_air
        self.kf_r_meas = 1e-4

        # Sai số dự báo nhân quả trượt theo từng zone (mặc định 0.15 K)
        self.err_ema = np.full(self.num_zones, 0.15, dtype=np.float64)

        # Chi phí gas cố định theo tháng trung bình (xấp xỉ ~8.0 USD/kft3)
        self._k_ahus = max(1, self.num_ahus)
        self.w_gas_per_w = self._compute_w_gas_per_w()

    def _compute_w_gas_per_w(self) -> float:
        # 1 W gas: chi phí + carbon chuẩn hóa theo max_natural_gas_rate = 205,000 * K
        # Trong reward: 0.2 * cost_norm + 0.2 * carbon_norm. Vì gas là nguồn duy nhất cho gas_cost,
        # tỷ lệ (actual_gas_cost / max_gas_cost) + ... xấp xỉ:
        # Tuy nhiên mẫu số là (max_elec_cost + max_gas_cost)! Dùng trực tiếp thang chuẩn hóa từ v_1 & simulator:
        return 1.07e-6 / self._k_ahus

    def _w_elec_per_w(self, hour_f: float, is_weekday: bool) -> float:
        """Tính trọng số phạt cho 1 Watt điện tại đúng giờ (TOU 16/18/20 c/kWh + carbon)."""
        h_idx = int(hour_f) % 24
        price_c = WEEKDAY_ELEC_CENTS[h_idx] if is_weekday else WEEKEND_ELEC_CENTS[h_idx]
        # Giá tham chiếu chuẩn trong hệ đơn vị (base ~18 c/kWh, carbon ~95 kg/MWh -> 2.26e-6 / K)
        carb = ELEC_CARBON_KG_MWH[h_idx]
        scale = 0.5 * (price_c / 18.0) + 0.5 * (carb / 95.0)
        return (2.26e-6 / self._k_ahus) * scale

    def _build_ahu_search_grids(self) -> None:
        """Tạo lưới (P_static, T_sup_cmd) tinh để đánh giá vector hóa với M = 72 tổ hợp."""
        self._p_vals = np.array(
            [MIN_STATIC_PRESSURE_PA, 300.0, 450.0, 650.0, 900.0, 1250.0, 1650.0, MAX_STATIC_PRESSURE_PA],
            dtype=np.float64,
        )
        self._t_cmd_base = np.array(
            [self.sup_air_min, 286.5, 288.0, 290.0, 292.0, 294.0, 296.5, 300.0, self.sup_air_max],
            dtype=np.float64,
        )
        self._p_vals = np.clip(self._p_vals, max(MIN_STATIC_PRESSURE_PA, self.static_p_min), self.static_p_max)
        self._t_cmd_base = np.clip(self._t_cmd_base, self.sup_air_min, self.sup_air_max)

    # Giải mã quan sát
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
            # Dùng round để tránh lỗi làm tròn float32 ở 2*pi bị lùi sang Chủ Nhật (6)
            day_i = int(round(7.0 * ang / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _read_custom_zone_bands(
        self, obs: np.ndarray, default_lo: float, default_hi: float, comfort_end: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trả về dải nhiệt độ mục tiêu tại thời điểm t+dt (tránh trễ 1 bước của cảm biến lúc 06:00/19:00)."""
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
                    # Chỉ dùng cảm biến riêng nếu khác CẢ comfort_window lẫn eco_window (schedule tùy biến)
                    is_std_comfort = abs(lv - self.comfort_window[0]) < 1e-3 and abs(hv - self.comfort_window[1]) < 1e-3
                    is_std_eco = abs(lv - self.eco_window[0]) < 1e-3 and abs(hv - self.eco_window[1]) < 1e-3
                    if (not is_std_comfort) and (not is_std_eco):
                        lo[i] = lv
                        hi[i] = hv
        return lo, hi

    def _update_occupancy_state(
        self, obs: np.ndarray, day_i: int, comfort_now: bool
    ) -> bool:
        """Theo dõi occupancy bất biến với hằng số chuẩn hóa."""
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

        if self.max_occ_obs > self.min_occ_obs + 1e-4:
            has_people = occ_raw > (self.min_occ_obs + 1e-3)
        else:
            has_people = comfort_now

        if comfort_now:
            if has_people:
                self.workday_seen_occ = True
                self.workday_zero_occ_steps = 0
            else:
                self.workday_zero_occ_steps += 1
        return has_people

    # Mô hình Nhiệt 2 Trạng thái Ẩn (Implicit Backward-Euler) & Kalman
    def _implicit_coeffs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả về (g_m_eff, gamma_m, k_base) theo đúng công thức backward-Euler."""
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
        """Bước chuyển trạng thái 2R2C ẩn (ổn định vô điều kiện với mọi G_air)."""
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

    def _observer_step(
        self,
        t_meas: np.ndarray,
        oat_k: float,
        has_people: bool,
    ) -> None:
        """Dự đoán ẩn + cập nhật Kalman (T_air, T_mass) + nhận dạng trực tuyến (Q_bias, U_ext, C_a)."""
        if self.step_count == 0:
            self.t_air_est = t_meas.copy()
            self.t_mass_est = t_meas.copy()
            return

        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        k_tot = k_base + self.prev_zone_g_air

        gain_w_m2 = 10.0 if self.prev_comfort_now else 2.0
        occ_gain = 100.0 if (self.prev_comfort_now and has_people) else 0.0
        q_int_prev = self.zone_area * gain_w_m2 + occ_gain

        t_air_prev = self.t_air_est.copy()
        t_air_pred, t_mass_pred = self._step_2state_implicit(
            ta=t_air_prev,
            tm=self.t_mass_est,
            oat=self.prev_oat,
            q_int=q_int_prev,
            g_air=self.prev_zone_g_air,
            t_sup=self.prev_zone_t_sup,
            q_rh=self.prev_zone_q_rh,
        )

        # Sai số dự báo nhân quả TRƯỚC khi cập nhật Kalman
        innov = np.clip(t_meas - t_air_pred, -6.0, 6.0)
        self.err_ema = 0.90 * self.err_ema + 0.10 * np.abs(innov)

        # Ma trận Jacobi chuyển tiếp cho hiệp phương sai Kalman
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

        self.t_air_est = t_air_pred + k0 * innov
        self.t_mass_est = t_mass_pred + k1 * innov

        self.kalman_P[:, 0, 0] = np.maximum(1e-5, (1.0 - k0) * pp00)
        self.kalman_P[:, 0, 1] = (1.0 - k0) * pp01
        self.kalman_P[:, 1, 0] = self.kalman_P[:, 0, 1]
        self.kalman_P[:, 1, 1] = np.maximum(1e-4, pp11 - k1 * pp01)

        # Nhận dạng trực tuyến có kỷ luật:
        # 1) Cập nhật Q_bias chậm & bị chặn chặt trong ±25 W/m^2 (không hấp thụ xung HVAC nhất thời)
        in_steady_innov = np.abs(innov) < 2.5
        dq_bias = np.where(in_steady_innov, 0.05 * k_tot * innov, 0.0)
        self.q_bias = np.clip(self.q_bias * 0.985 + dq_bias, -self.q_bias_limit, self.q_bias_limit)

        # 2) Cập nhật C_a khi có bước biến thiên nhiệt mạnh từ HVAC (|dT| > 0.4 K)
        dt_step = t_meas - t_air_prev
        mask_c = (np.abs(dt_step) > 0.4) & (
            (self.prev_zone_g_air > 50.0) | (np.abs(self.prev_zone_q_rh) > 800.0)
        )
        if np.any(mask_c):
            # d(T_pred)/d(C_a) = (T_prev - T_pred) / (k_tot * DT_SEC)
            grad_c = (t_air_prev[mask_c] - t_air_pred[mask_c]) / (k_tot[mask_c] * DT_SEC)
            # Chuẩn hóa theo quy mô C_a
            scale_c = self.c_air[mask_c]
            g_norm = grad_c * scale_c
            step_rel = 0.04 * innov[mask_c] * g_norm / (g_norm * g_norm + 0.02)
            step_rel = np.clip(step_rel, -0.05, 0.05)
            self.c_air[mask_c] = np.clip(
                self.c_air[mask_c] * (1.0 + step_rel),
                self.c_air_min[mask_c],
                self.c_air_max[mask_c],
            )

        # 3) Cập nhật U_ext khi chênh lệch trong - ngoài đủ lớn (|T_oat - T_air| > 3 K)
        dt_ext = self.prev_oat - t_air_pred
        mask_u = np.abs(dt_ext) > 3.0
        if np.any(mask_u):
            grad_u = dt_ext[mask_u] / k_tot[mask_u]
            step_u = 0.03 * innov[mask_u] * grad_u / (grad_u * grad_u + 1e-4)
            step_u = np.clip(step_u, -0.15 * self.u_ext[mask_u], 0.15 * self.u_ext[mask_u])
            self.u_ext[mask_u] = np.clip(
                self.u_ext[mask_u] + step_u,
                self.u_ext_min[mask_u],
                self.u_ext_max[mask_u],
            )

    # Lịch trình mục tiêu, Pre-conditioning & Early-Departure Shutdown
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
        """Xác định chế độ làm việc tại t+dt, độ dài tiền điều hòa & mục tiêu từng zone."""
        dt_h = DT_SEC / 3600.0
        step_tol = dt_h + 1e-4

        # Xác định ngày/giờ tại cuối bước t+dt (đây là thời điểm reward_info chấm điểm!)
        h_end = (hour_f + dt_h) % 24.0
        d_end = (day_i + (1 if hour_f + dt_h >= 24.0 else 0)) % 7
        is_weekday_now = day_i < 5
        is_weekday_end = d_end < 5

        # comfort_end = True nếu bước t+dt nằm trong khung giờ comfort (lưu ý t=05:55 -> t+dt=06:00!)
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

        # Kiểm tra ngày lễ / ngày không có người (sau 60 phút không thấy ai -> tắt hẳn)
        empty_holiday = (
            comfort_now
            and (not self.workday_seen_occ)
            and (self.workday_zero_occ_steps >= 12)
            and (hour_f >= self.morning_start_hour + 0.95)
        )
        # Sau 13:00 (latest_expected_arrival_hour=12), nếu mọi người đã về hết -> comfort_regret = 0 tuyệt đối!
        seen_occ_ever = self.max_occ_obs > (self.min_occ_obs + 1e-4)
        early_departed = (
            comfort_now
            and seen_occ_ever
            and self.workday_seen_occ
            and (not has_people)
            and (hour_f >= 13.0)
        )

        # Cửa sổ trước giờ mở cửa buổi sáng (tối đa 2.5 giờ = 30 bước trước 06:00)
        mins_to_morning = (self.morning_start_hour - hour_f) * 60.0
        if mins_to_morning < 0.0 and mins_to_morning > -60.0:
            mins_to_morning = 0.0
        in_pre_morning_window = (
            (not comfort_end)
            and is_weekday_now
            and (0.0 < mins_to_morning <= _TUNE["pre_win"])
            and ((self.comfort_soon_idx is None) or (mins_to_morning > 60.0) or comfort_soon)
        )

        # Đọc dải comfort tại t+dt
        def_lo, def_hi = self.comfort_window if comfort_end else self.eco_window
        band_lo, band_hi = self._read_custom_zone_bands(obs, def_lo, def_hi, comfort_end)

        # Nếu đã xác nhận trống người hoàn toàn -> nghỉ hoàn toàn
        if (not comfort_end and not in_pre_morning_window) or empty_holiday or early_departed:
            nh = _TUNE["night_hold"]
            if nh >= 0.0:
                hold_lo = band_lo + nh
                low_z = self.t_air_est < hold_lo
                if np.any(low_z):
                    w_n = _TUNE["night_w"] * 0.6 / max(1, self.num_zones)
                    return {
                        "mode": "NIGHT_HOLD",
                        "comfort_end": False,
                        "band_lo": hold_lo,
                        "band_hi": band_hi,
                        "occ_weight": np.where(low_z, w_n, 0.0),
                        "target_lo": hold_lo + 0.1,
                        "target_hi": band_hi - 0.1,
                        "need_boiler_prewarm": False,
                        "prewarm_water_sp": self.water_min,
                        "rem_occ_steps": 0,
                    }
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
            }

        # Nếu đang trong cửa sổ tiền điều hòa buổi sáng: mô phỏng thả trôi tới 06:00 để quyết định đúng thời điểm bật!
        if in_pre_morning_window:
            steps_to_6am = max(1, int(math.ceil(mins_to_morning / 5.0)))
            ta = self.t_air_est.copy()
            tm = self.t_mass_est.copy()
            q_int_off = self.zone_area * 2.0
            zero_g = np.zeros(self.num_zones, dtype=np.float64)
            zero_q = np.zeros(self.num_zones, dtype=np.float64)
            for _ in range(steps_to_6am):
                ta, tm = self._step_2state_implicit(ta, tm, oat_k, q_int_off, zero_g, ta, zero_q)

            c_lo, c_hi = self.comfort_window
            margin = np.clip(0.18 + 0.65 * self.err_ema, 0.18, 0.60)
            heat_def = np.maximum(0.0, (c_lo + margin) - ta)
            cool_def = np.maximum(0.0, ta - (c_hi - margin))

            # Ước lượng tốc độ ấm/lạnh khả dụng (K/bước) ở ~80% công suất thực của VAV
            _, _, k_base = self._implicit_coeffs()
            # Max reheat thực tế (~12-16 kW/zone tùy T_w) và max cooling (~6-10 kW/zone)
            max_heat_w = np.minimum(18000.0, AIR_RHO_CP * 1.4 * np.maximum(4.0, VAV_MAX_DISCHARGE_K - ta))
            max_cool_w = AIR_RHO_CP * 1.4 * np.maximum(2.0, ta - self.sup_air_min)
            dt_heat_per_step = max_heat_w / np.maximum(k_base, 1.0)
            dt_cool_per_step = max_cool_w / np.maximum(k_base, 1.0)

            # Nhân hệ số 1.65 để tính cả việc làm ấm/mát phần khối nhiệt sàn T_mass đi kèm
            n_req_heat = np.where(heat_def > 0.05, _TUNE["pre_fac"] * heat_def / np.maximum(dt_heat_per_step, 0.15), 0.0)
            n_req_cool = np.where(cool_def > 0.05, _TUNE["pre_fac"] * cool_def / np.maximum(dt_cool_per_step, 0.15), 0.0)
            n_req = float(np.max(np.maximum(n_req_heat, n_req_cool)))

            # Chỉ tiền làm ấm bình boiler nếu cần sưởi và sắp tới lúc cần nước nóng
            max_h_def = float(np.max(heat_def))
            need_heat = max_h_def > 0.05
            target_tw_6am = float(np.clip(320.0 + 4.0 * max_h_def, self.water_min, self.water_max))
            steps_boiler_warm = max(0.0, (target_tw_6am - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP)
            need_boiler_prewarm = need_heat and (steps_to_6am <= int(math.ceil(steps_boiler_warm)) + 2)

            if steps_to_6am > int(math.ceil(n_req)) + 1:
                return {
                    "mode": "PRE_WAIT",
                    "comfort_end": False,
                    "band_lo": band_lo,
                    "band_hi": band_hi,
                    "occ_weight": np.zeros(self.num_zones, dtype=np.float64),
                    "target_lo": band_lo,
                    "target_hi": band_hi,
                    "need_boiler_prewarm": need_boiler_prewarm,
                    "prewarm_water_sp": target_tw_6am if need_boiler_prewarm else self.water_min,
                    "rem_occ_steps": 0,
                }

            # Đã tới thời điểm kích hoạt tiền điều hòa!
            # Kéo biên mục tiêu từ từ hướng về dải comfort tại 06:00
            alpha = min(1.0, 1.25 / max(1, steps_to_6am))
            t_lo = self.t_air_est + alpha * np.maximum(0.0, (c_lo + margin) - ta)
            t_hi = self.t_air_est - alpha * np.maximum(0.0, ta - (c_hi - margin))
            t_lo = np.minimum(t_lo, c_lo + margin)
            t_hi = np.maximum(t_hi, c_hi - margin)
            # Trọng số tăng dần khi càng sát 06:00
            w_pre = (0.55 / max(1, self.num_zones)) * min(1.0, 2.0 / max(1, steps_to_6am))
            return {
                "mode": "PRE_ACTIVE",
                "comfort_end": False,
                "band_lo": np.where(heat_def > 0.05, c_lo, band_lo),
                "band_hi": np.where(cool_def > 0.05, c_hi, band_hi),
                "occ_weight": np.full(self.num_zones, w_pre, dtype=np.float64),
                "target_lo": t_lo,
                "target_hi": t_hi,
                "need_boiler_prewarm": need_boiler_prewarm,
                "prewarm_water_sp": target_tw_6am if need_boiler_prewarm else self.water_min,
                "rem_occ_steps": 0,
            }

        # Giờ làm việc đang có người (comfort_end = True)
        mins_to_evening = max(0.0, (self.evening_start_hour - (hour_f + dt_h)) * 60.0)
        rem_occ_steps = max(1, int(math.floor(mins_to_evening / 5.0)) + 1)

        margin = np.clip(0.18 + 0.60 * self.err_ema, 0.18, 0.55)
        # Cuối ngày (còn <= 2 bước = 10 phút), nới nhẹ biên để tận dụng quán tính thả trôi về 19:00
        if rem_occ_steps <= 2:
            margin = np.minimum(margin, 0.10)

        target_lo = band_lo + margin
        target_hi = band_hi - margin

        # Pre-cooling theo biểu giá TOU: lúc 10:00–11:55 (trước cao điểm 20c/kWh lúc 12:00–19:00)
        # nếu trời nóng (oat > 300 K), hạ nhẹ trần làm mát xuống thêm ~0.5 K để tích lạnh vào sàn T_mass
        if is_weekday_end and (10.0 <= h_end < 12.0) and (oat_k > 300.0):
            target_hi = np.maximum(band_lo + 0.8, target_hi - 0.5)

        # Trọng số chuẩn của cuộc thi: 0.6 / V (tăng nhẹ bảo vệ khi gần ngưỡng hoặc ít người lúc sáng)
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
        }

    @staticmethod
    def _comfort_regret(temp: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Đường cong phạt thoải mái đúng của simulator."""
        dev = np.maximum(0.0, np.maximum(lo - temp, temp - hi))
        lin = dev / 5.0
        quad = 1.0 + ((dev - 5.0) / 5.0) ** 2
        return np.where(dev <= 5.0, lin, quad)

    # Tối ưu Điểm làm việc AHU–VAV theo Phép tính Ẩn & Lookahead Đa bước

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_now: float,
        ctx: dict[str, Any],
        w_elec: float,
    ) -> dict[str, Any]:
        z_idx = ctrl["zone_indices"]
        a_idx = ctrl["ahu_idx"]
        n_z = len(z_idx)
        t_ret_init = float(np.mean(self.t_air_est[z_idx])) if n_z > 0 else 294.0

        if n_z == 0 or ctx["mode"] in ("IDLE", "PRE_WAIT"):
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
            }

        ta = self.t_air_est[z_idx]
        tm = self.t_mass_est[z_idx]
        lo = ctx["band_lo"][z_idx]
        hi = ctx["band_hi"][z_idx]
        t_lo = ctx["target_lo"][z_idx]
        t_hi = ctx["target_hi"][z_idx]
        ow = ctx["occ_weight"][z_idx]
        comfort_end = ctx["comfort_end"]

        ca_dt = self.c_air[z_idx] / DT_SEC
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_eff_z = g_m_eff[z_idx]
        gamma_m_z = gamma_m[z_idx]
        k_base_z = k_base[z_idx]
        u_ext_z = self.u_ext[z_idx]
        q_bias_z = self.q_bias[z_idx]

        gain_w_m2 = 10.0 if comfort_end else 2.0
        q_int_z = self.zone_area[z_idx] * gain_w_m2 + (100.0 if comfort_end else 0.0)

        # N_z = (Ca/dt)*Ta + Gm_eff*Tm + Uext*Toat + Qint + Qbias
        n_z_vec = ca_dt * ta + g_m_eff_z * tm + u_ext_z * oat_k + q_int_z + q_bias_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free

        # Đánh giá thả trôi 2 bước (OFF ở bước 0 và OFF ở bước 1) để quyết định duty-cycling!
        h_look = 2 if (not comfort_end or ctx["rem_occ_steps"] >= 2) else 1
        off_regret_0 = float(np.sum(ow * self._comfort_regret(ta_free, lo, hi)))
        off_cost = off_regret_0
        if h_look >= 2:
            n_z_1 = ca_dt * ta_free + g_m_eff_z * tm_free + u_ext_z * oat_k + q_int_z + q_bias_z
            ta_free_1 = n_z_1 / k_base_z
            # Phạt mềm khi trôi gần sát/vượt ngưỡng có người ở bước kế tiếp (tránh để tụt sâu rồi mới cứu)
            off_regret_1 = float(np.sum(ow * self._comfort_regret(ta_free_1, t_lo - 0.05, t_hi + 0.05)))
            off_cost += 0.65 * off_regret_1

        if ctx["mode"] == "PRE_ACTIVE":
            # Ở pha tiền điều hòa, dùng trực tiếp sai lệch so với target_lo/hi
            off_cost = float(np.sum(ow * (np.maximum(0.0, t_lo - ta_free) + np.maximum(0.0, ta_free - t_hi)) / 5.0))

        # Cắt nhanh nếu không zone nào cần sưởi/mát cả ở bước 0 lẫn bước 1
        if np.all((ta_free >= t_lo) & (ta_free <= t_hi)) and off_cost < 1e-4:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
            }

        # --- Đánh giá phương án BẬT (ON) trên lưới (P, T_sup_cmd) ---
        t_ret = float(self.prev_ahu_t_ret[a_idx]) if self.prev_ahu_on[a_idx] == 1 else t_ret_init
        # Ràng buộc T_ret thực tế quanh dải nhiệt độ các zone hiện có
        t_ret = float(np.clip(t_ret, float(np.min(ta)) - 0.5, float(np.max(ta)) + 0.5))

        t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_k
        # Thêm đúng điểm không cần máy lạnh T_mix(0.70) vào lưới T_cmd nếu nằm trong dải
        if self.sup_air_min + 0.1 < t_mix_cap < self.sup_air_max - 0.1:
            t_cmds = np.unique(np.append(self._t_cmd_base, round(t_mix_cap, 2)))
        else:
            t_cmds = self._t_cmd_base

        pp, tt = np.meshgrid(self._p_vals, t_cmds, indexing="ij")
        p_g = pp.ravel()[:, None]           # (M, 1)
        t_cmd_g = tt.ravel()[:, None]       # (M, 1)
        fmax_g = VAV_MAX_FLOW * np.sqrt(p_g / MAX_STATIC_PRESSURE_PA)  # (M, 1)

        # Economizer giải tích chính xác r*(P, T_cmd, T_ret, T_oat)
        econ_adv = t_ret - oat_k
        breakeven = p_g * ECON_K_PER_PA
        can_econ = (econ_adv > breakeven) & (t_cmd_g < t_ret) & (t_cmd_g < t_mix_cap)
        r_ideal = np.clip((t_cmd_g - oat_k) / max(econ_adv, 1e-6), 0.0, MAX_RECIRCULATION)
        r_g = np.where(can_econ, r_ideal, MAX_RECIRCULATION)  # (M, 1)

        t_mix_g = r_g * t_ret + (1.0 - r_g) * oat_k
        t_sup_g = np.minimum(t_mix_g, t_cmd_g)  # AHU chỉ làm lạnh (M, 1)

        # Nhiệt độ nước tối đa khả dụng cho bước này (tính cả khả năng gia nhiệt 2.5 K/bước của boiler)
        t_w_avail = min(self.water_max, max(water_temp_now + BOILER_HEAT_RATE_K_PER_STEP, 330.0))
        q_hyd_cap_g = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_g)  # (M, 1)

        # Mục tiêu từng zone khi AHU đang bật:
        #   Nếu cần làm mát -> đẩy nhẹ sâu hơn t_hi (~0.25 K) để có thể tắt AHU ở bước sau (duty-cycle!)
        #   Nếu cần sưởi   -> đẩy nhẹ lên trên t_lo (~0.25 K) nếu còn đủ bước làm việc
        burst_c = 0.22 if (comfort_end and ctx["rem_occ_steps"] >= 3) else 0.0
        burst_h = 0.20 if (comfort_end and ctx["rem_occ_steps"] >= 3) else 0.0
        t_goal_cool = np.maximum(t_lo + 0.1, t_hi - burst_c)[None, :]  # (1, Z)
        t_goal_heat = np.minimum(t_hi - 0.1, t_lo + burst_h)[None, :]  # (1, Z)

        need_cool = (ta_free[None, :] > t_hi[None, :])
        need_heat = (ta_free[None, :] < t_lo[None, :])

        # Giải tích lưu lượng khí G_air_req (W/K) từ phương trình ẩn backward-Euler:
        # 1) Nhánh làm mát (Q_rh = 0): G_air = K_base * (T_free - T_goal) / (T_goal - T_sup)
        can_air_cool = t_sup_g < (t_goal_cool - 0.15)
        g_cool = np.where(
            need_cool & can_air_cool,
            k_base_z[None, :] * (ta_free[None, :] - t_goal_cool) / np.maximum(0.15, t_goal_cool - t_sup_g),
            0.0,
        )

        # 2) Nhánh sưởi:
        #    Nếu T_sup > T_goal (khí trộn ấm hơn phòng, VD trời ôn hòa): sưởi miễn phí bằng gió!
        free_air_heat = need_heat & (t_sup_g > t_goal_heat + 0.15)
        g_free_heat = np.where(
            free_air_heat,
            k_base_z[None, :] * (t_goal_heat - ta_free[None, :]) / np.maximum(0.15, t_sup_g - t_goal_heat),
            0.0,
        )
        #    Nếu cần cuộn reheat: G_air >= K_base * (T_goal - T_free) / (308.15 - T_goal)
        #    Đồng thời tránh thổi quá nhiều gió lạnh làm vượt trần thủy lực 560.8*(T_w - T_sup)
        q_heat_deficit = np.maximum(0.0, k_base_z[None, :] * (t_goal_heat - ta_free[None, :]))
        g_heat_coil = np.where(
            need_heat & (~free_air_heat),
            q_heat_deficit / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_goal_heat),
            0.0,
        )

        g_req = np.where(need_cool, g_cool, np.where(need_heat, np.maximum(g_free_heat, g_heat_coil), 0.0))
        f_req = g_req / AIR_RHO_CP
        dampers = np.clip(f_req / np.maximum(fmax_g, 1e-4), VAV_MIN_DAMPER, 1.0)  # (M, Z)

        # Áp trần tổng lưu lượng AHU = 20 m^3/s
        f_unres = dampers * fmax_g
        f_sum = np.sum(f_unres, axis=1, keepdims=True)
        flow_ratio = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
        f_act = f_unres * flow_ratio       # (M, Z)
        f_ahu = np.sum(f_act, axis=1)      # (M,)
        g_act = AIR_RHO_CP * f_act         # (M, Z)

        # Kiểm tra độ nhiệt cần cho cuộn reheat ở từng (m, z) theo phương trình ẩn:
        # Để T_next >= T_goal_heat: Q_rh = (K_base + G_act) * T_goal_heat - N_z - G_act * T_sup
        q_rh_for_heat = np.where(
            need_heat & (~free_air_heat),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_goal_heat - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        # Chống quá lạnh do sàn damper 10% thổi khí lạnh vào các zone đã ấm/đang làm mát
        t_next_no_rh = (n_z_vec[None, :] + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        q_rh_temper = np.where(
            (~need_heat) & (t_next_no_rh < t_lo[None, :]),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_lo[None, :] - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        q_rh_need = q_rh_for_heat + q_rh_temper

        # Giới hạn vật lý kép của cuộn reheat: (1) Trần khí xả 308.15 K, (2) Trần lưu lượng nước
        q_dis_cap = g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_g)
        q_rh_cap = np.minimum(q_dis_cap, q_hyd_cap_g)
        q_rh = np.clip(q_rh_need, 0.0, q_rh_cap)  # (M, Z)

        # Nhiệt độ không khí & khối nhiệt thực tế sau bước 0 (phương trình ẩn chính xác)
        ta_next = (n_z_vec[None, :] + q_rh + g_act * t_sup_g) / (k_base_z[None, :] + g_act)  # (M, Z)
        tm_next = (1.0 - gamma_m_z[None, :]) * tm[None, :] + gamma_m_z[None, :] * ta_next   # (M, Z)

        # Chi phí tức thời bước 0:
        if ctx["mode"] == "PRE_ACTIVE":
            regret_0 = np.sum(
                ow[None, :] * (np.maximum(0.0, t_lo[None, :] - ta_next) + np.maximum(0.0, ta_next - t_hi[None, :])) / 5.0,
                axis=1,
            )
        else:
            regret_0 = np.sum(ow[None, :] * self._comfort_regret(ta_next, lo[None, :], hi[None, :]), axis=1)

        # Giá trị tiếp diễn ở bước 1 nếu sau đó thả trôi (khuyến khích nạp sâu một chút rồi tắt AHU)
        regret_1 = np.zeros_like(regret_0)
        if h_look >= 2 and ctx["mode"] == "COMFORT":
            ta_next_1 = (
                ca_dt[None, :] * ta_next
                + g_m_eff_z[None, :] * tm_next
                + (u_ext_z * oat_k + q_int_z + q_bias_z)[None, :]
            ) / k_base_z[None, :]
            regret_1 = 0.65 * np.sum(ow[None, :] * self._comfort_regret(ta_next_1, t_lo[None, :] - 0.05, t_hi[None, :] + 0.05), axis=1)

        # Điện quạt (cấp + thải) & điện máy lạnh
        p_fan_w = f_ahu * p_g[:, 0] * (2.0 - r_g[:, 0]) / FAN_EFFICIENCY
        q_cool_w = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_g[:, 0] - t_sup_g[:, 0])
        p_chiller_w = q_cool_w / COOLING_COP

        # Khí đốt reheat
        q_gas_w = np.sum(q_rh, axis=1)

        energy_cost_m = w_elec * (p_fan_w + p_chiller_w) + self.w_gas_per_w * q_gas_w
        total_cost_m = regret_0 + regret_1 + energy_cost_m

        best_m = int(np.argmin(total_cost_m))
        cost_on = float(total_cost_m[best_m])

        # Ngưỡng trễ nhẹ chống đóng/ngắt vô ích khi chênh lệch < 0.0001
        switch_pen = 0.00012
        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= off_cost + switch_pen
        else:
            choose_on = cost_on + switch_pen < off_cost

        if not choose_on:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
            }

        # Tính lại nhiệt độ khí hồi lưu có trọng số lưu lượng gió (khớp simulator_flexible_floor_plan.py)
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
            "reheat_w": q_rh[best_m].copy(),
            "t_ret": t_ret_weighted,
        }

    # Nghịch đảo Hệ thống Nước nóng Áp suất Tối thiểu & Tận dụng Nhiệt Bình
    def _solve_hot_water_system(
        self,
        zone_reheat_w: np.ndarray,
        zone_t_sup: np.ndarray,
        water_temp_now: float,
        ctx: dict[str, Any],
    ) -> tuple[int, float, float, np.ndarray, np.ndarray]:
        """Trả về (hws_run, water_sp_k, dp_bar, zone_valves, actual_reheat_w)."""
        valves = np.zeros(self.num_zones, dtype=np.float64)
        total_reheat = float(np.sum(zone_reheat_w))

        if total_reheat <= 20.0:
            # Không có nhu cầu reheat: tắt bơm hoàn toàn; đặt water_sp = water_min để KHÔNG đốt gas thừa!
            # Chỉ đốt làm ấm trước bình boiler đúng lúc nếu sắp vào buổi sáng mùa đông (PRE_WAIT / PRE_ACTIVE)
            sp = ctx["prewarm_water_sp"] if ctx["need_boiler_prewarm"] else self.water_min
            return 0, float(np.clip(sp, self.water_min, self.water_max)), 0.0, valves, np.zeros(self.num_zones)

        # Tính nhiệt độ nước thực tế của bước (nếu tank đang nóng hơn cần thiết, dùng luôn nhiệt tích trữ!)
        # Đầu tiên xác định nhiệt độ nước T_w tối thiểu để truyền được Q_reheat tại lưu lượng max
        t_w_need_zones = zone_t_sup + zone_reheat_w / np.maximum(HYDRAULIC_CAP_COEFF * 0.92, 1.0)
        t_w_need = float(np.clip(np.max(t_w_need_zones), self.water_min, self.water_max))

        # Nhiệt độ nước hiệu dụng thực tế trong bước này (boiler có giới hạn tăng 2.5 K/bước)
        t_w_eff = min(self.water_max, max(water_temp_now, min(t_w_need, water_temp_now + BOILER_HEAT_RATE_K_PER_STEP)))

        # Tính dP tối thiểu (bar) sao cho van mở tối đa ~97% (giảm tối đa điện bơm!)
        dt_coil = np.maximum(2.0, t_w_eff - zone_t_sup)
        fw_req = zone_reheat_w / (WATER_RHO_CP * dt_coil)
        max_fw = float(np.max(fw_req))
        dp_needed = (max_fw * 3600.0 / (0.97 * VAV_REHEAT_KV)) ** 2
        dp_bar = float(np.clip(dp_needed, max(0.01, self.dp_min), self.dp_max))

        denom_v = VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
        valves = np.clip(fw_req / max(denom_v, 1e-9), 0.0, 1.0)

        # Tính lại nhiệt lượng reheat thực sự cấp ra từ vị trí van và nhiệt độ nước
        fw_actual = valves * denom_v
        actual_reheat = np.minimum(
            zone_reheat_w,
            WATER_RHO_CP * fw_actual * np.maximum(0.0, t_w_eff - zone_t_sup),
        )

        # Điều khiển điểm đặt boiler thông minh:
        #   - Nếu tank ĐANG NÓNG HƠN mức cần thiết > 1.5 K (VD mới khởi động ở 340 K hoặc cuối ngày),
        #     hạ water_sp = water_min (310 K) để "xả dùng" miễn phí nhiệt tích trữ trong bình mà không đốt gas!
        #   - Ngược lại đặt water_sp đúng bằng t_w_need (+ chút dự phòng khi trời quá tải)
        # Bình nước chỉ ~1.5 m^3: khi đặt setpoint thấp hơn nhiệt độ bình, đầu đốt tắt và cuộn sưởi
        # rút nhiệt làm bình tụt tới ~20 K chỉ trong 1 bước, sau đó mất ~8 bước để nóng lại (zone bị lạnh).
        # Vì vậy khi đang sưởi: giữ setpoint ngay dưới nhiệt độ bình hiện tại (đầu đốt chỉ bù đúng phần cuộn lấy ra).
        if _TUNE["water_hold"]:
            water_sp = float(np.clip(
                max(t_w_need + _TUNE["w_extra"], water_temp_now - 1.0), self.water_min, self.water_max
            ))
            if ctx["mode"] == "COMFORT" and ctx["rem_occ_steps"] <= 4 and water_temp_now >= t_w_need - 1.0:
                water_sp = self.water_min
        elif water_temp_now > t_w_need + 1.5:
            water_sp = self.water_min
        elif ctx["mode"] == "COMFORT" and ctx["rem_occ_steps"] <= 4 and water_temp_now >= t_w_need - 1.0:
            water_sp = self.water_min
        else:
            water_sp = float(np.clip(t_w_need + 1.0, self.water_min, self.water_max))

        return 1, water_sp, dp_bar, valves, actual_reheat

    # Chuẩn hóa & Vòng lặp chính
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

        # 1) Giải mã thời gian, lịch trình, occupancy, thời tiết, bình nước nóng & cảm biến zone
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
        self.oat_ema_slow = oat_k if self.step_count == 0 else (0.995 * self.oat_ema_slow + 0.005 * oat_k)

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

        # Cập nhật bộ lọc Kalman 2 trạng thái ẩn & tham số nhiệt trực tuyến
        self._observer_step(t_meas, oat_k, has_people)

        # Ngữ cảnh bước hiện tại (lịch trình tại t+dt, pre-conditioning, early-departure)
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

        #Tối ưu điểm làm việc cho từng AHU & các hộp VAV trực thuộc
        w_elec = self._w_elec_per_w(hour_f, is_weekday)
        zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)
        zone_t_sup = np.full(self.num_zones, 293.0, dtype=np.float64)
        zone_g_air = np.zeros(self.num_zones, dtype=np.float64)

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

            self.prev_ahu_on[a_idx] = int(sol["run"])
            self.prev_ahu_sup_temp[a_idx] = float(sol["t_sup_actual"])
            self.prev_ahu_pressure[a_idx] = float(sol["p_static"])
            self.prev_ahu_t_ret[a_idx] = float(sol["t_ret"])

        # Nghịch đảo thủy lực vòng nước nóng & điều khiển bình boiler tiết kiệm
        hws_run, water_sp, dp_bar, zone_valves, actual_reheat = self._solve_hot_water_system(
            zone_reheat_w=zone_reheat_w,
            zone_t_sup=zone_t_sup,
            water_temp_now=water_temp_now,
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

        # Lưu trạng thái bước này cho bộ quan sát ở bước t+1
        self.prev_oat = oat_k
        self.prev_water_temp = water_temp_now
        self.prev_comfort_now = comfort_now
        self.prev_zone_g_air = zone_g_air
        self.prev_zone_t_sup = zone_t_sup
        self.prev_zone_q_rh = actual_reheat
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
            "Không tìm thấy dữ liệu cuộc thi. Hãy Add Input -> Competitions -> neurips-2026-smart-buildings."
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
