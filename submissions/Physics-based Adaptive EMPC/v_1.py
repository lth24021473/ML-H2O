from __future__ import annotations

import math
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

# Giới hạn vật lý mặc định
DEF_SUP_AIR_MIN_K = 285.0
DEF_SUP_AIR_MAX_K = 305.0
DEF_WATER_MIN_K = 310.0
DEF_WATER_MAX_K = 350.0
DEF_DP_MIN_BAR = 0.0
DEF_DP_MAX_BAR = 20.0


class TransferPolicy:
    """Bộ điều khiển kết hợp Bộ quan sát Kalman 2 trạng thái (T_air, T_mass) và MPC chân trời ngắn."""

    name = "v_1"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        """Set up whatever your policy needs, once per building.

        Args:
            building_meta_data: Action indices, observation field names,
                zone-to-AHU assignment, floor plan, comfort schedule and
                normalisation constants for this building. Build any index
                tables here, not in ``get_action`` -- this runs once, that runs
                8640 times.
            action_spec: The hybrid action spec for this building.
        """
        self.metadata = building_meta_data
        self.action_spec = action_spec

        # Kích thước không gian hành động và các bảng chỉ số (tuyệt đối không hardcode vị trí)
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        # Thông tin lịch trình nhiệt độ của tòa nhà
        self.comfort_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        # Hằng số chuẩn hóa của các cảm biến quan sát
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

        # Giới hạn chuẩn hóa của các hành động liên tục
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

        # Xây dựng bảng tra cứu chỉ số O(1) cho quan sát và thiết bị chấp hành
        self._build_index_tables()

        # Trích xuất thông số nhiệt ban đầu từ hình học mặt bằng (floor_plan / zone_map)
        self._init_thermal_model_and_observer()

        # Tạo trước lưới điểm làm việc ứng viên để tối ưu AHU theo kiểu vector hóa
        self._build_ahu_search_grids()

        # Biến trạng thái trong quá trình chạy mô phỏng
        self.step_count = 0
        self.prev_oat = 293.0
        self.oat_ema_slow = 293.0
        self.prev_water_temp = 335.0
        self.prev_comfort_now = False

        # Tự động phát hiện mức nền khi không có người (bất biến với hằng số chuẩn hóa C=0 hay C=125)
        self.min_occ_obs = float("inf")
        self.max_occ_obs = float("-inf")
        self.workday_zero_occ_steps = 0
        self.workday_seen_occ = False
        self.last_day_idx = -1

        # Lưu hành động bước trước để tính nhiệt đầu vào cho bộ quan sát 2 trạng thái
        self.prev_ahu_on = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_hold = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_sup_temp = np.full(self.num_ahus, 293.0, dtype=np.float64)
        self.prev_ahu_pressure = np.full(self.num_ahus, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        self.prev_zone_damper = np.full(self.num_zones, VAV_MIN_DAMPER, dtype=np.float64)
        self.prev_zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)
        self.prev_q_hvac = np.zeros(self.num_zones, dtype=np.float64)

    # ------------------------------------------------------------------
    # Khởi tạo & Ánh xạ chỉ số
    # ------------------------------------------------------------------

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
        # Number of air handlers. Counted from the index table rather than from
        # the action width, which also carries the water system and two entries
        # per VAV box.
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

        # Tìm cảm biến nhiệt độ ngoài trời dự phòng nếu AHU đầu tiên không có
        self.global_oat_idx = next(
            (c["oat_obs_idx"] for c in self.ahu_controllers if c["oat_obs_idx"] is not None),
            None,
        )
        if self.global_oat_idx is None:
            for i, name in enumerate(self.field_names):
                if "outside_air_temperature" in name:
                    self.global_oat_idx = i
                    break

        # Gom sẵn mảng chỉ số NumPy để đọc quan sát nhanh ở mỗi bước
        self._z_temp_obs = np.asarray([z["temp_obs_idx"] for z in self.zones], dtype=np.int32)
        self._z_ahu_idx = np.asarray([z["ahu_idx"] for z in self.zones], dtype=np.int32)
        self._z_damper_act = [z["damper_act_idx"] for z in self.zones]
        self._z_reheat_act = [z["reheat_act_idx"] for z in self.zones]
        self._z_heat_sp = [z["heat_sp_idx"] for z in self.zones]
        self._z_cool_sp = [z["cool_sp_idx"] for z in self.zones]

    def _extract_geometry_priors(self) -> tuple[np.ndarray, np.ndarray]:
        """Ước lượng diện tích sàn (m^2) và diện tích tường ngoài (m^2) cho từng zone.

        Đọc từ `zone_map` (hoặc `floor_plan`) với quy ước: 0 = không gian trong, 1 = tường, 2 = ngoài trời.
        Nếu không có bản vẽ sẽ dùng giá trị trung bình điển hình của văn phòng thương mại.
        """
        areas = np.full(self.num_zones, 65.0, dtype=np.float64)
        ext_wall_areas = np.full(self.num_zones, 25.0, dtype=np.float64)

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

            # Các ô bên trong giáp mặt dựng (cách không gian ngoài trời tối đa 2-3 ô lưới)
            ext_dilated = _scipy_ndimage.binary_dilation(exterior, iterations=3)
            cv_area_m2 = 0.2 * 0.2  # Mỗi ô điều khiển (CV) kích thước 20 cm x 20 cm
            wall_height_m = 3.0

            comp_sizes = np.bincount(labeled.ravel())
            comp_ext = np.bincount(labeled[ext_dilated & interior].ravel(), minlength=n_comp + 1)

            for i, z in enumerate(self.zones):
                rnum = z["room_num"]
                if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                    areas[i] = max(20.0, float(comp_sizes[rnum]) * cv_area_m2)
                    # Xấp xỉ chiều dài tường ngoài từ số ô chu vi tiếp giáp ngoài trời
                    ext_len_m = float(comp_ext[rnum]) * 0.2 * 0.45
                    ext_wall_areas[i] = max(0.0, ext_len_m * wall_height_m)
        except Exception:
            pass

        return areas, ext_wall_areas

    def _init_thermal_model_and_observer(self) -> None:
        """Khởi tạo mô hình RC 2 trạng thái (T_air, T_mass) và hiệp phương sai Kalman."""
        self.zone_area, self.zone_ext_area = self._extract_geometry_priors()

        # Tham số vật lý tiên nghiệm cho từng zone:
        #   Nút nhanh (không khí + vách ngăn + nửa tường ngoài): phản ứng nhanh trong bước 5 phút.
        #   Nút chậm (sàn bê tông & nội thất): giữ nhiệt lâu, độ ghép với không khí G_am ~ 5 W/(m^2 K).
        self.c_air = np.clip(self.zone_area * 2.4e4, 4.0e5, 6.0e6)       # J/K
        self.c_mass = np.clip(self.zone_area * 7.5e4, 1.5e6, 2.0e7)      # J/K
        self.g_am = np.clip(self.zone_area * 5.0, 100.0, 2500.0)         # W/K
        self.u_ext = np.clip(self.zone_ext_area * 1.4, 5.0, 600.0)       # W/K

        # Nhiễu tải nhiệt / truyền nhiệt liên phòng chưa mô hình hóa (W), cập nhật trực tuyến
        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)

        # Trạng thái lọc Kalman 2 chiều cho mỗi zone: [T_air, T_mass]
        self.t_air_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_mass_est = np.full(self.num_zones, 294.0, dtype=np.float64)

        # Ma trận hiệp phương sai trạng thái 2x2 cho từng zone
        self.kalman_P = np.zeros((self.num_zones, 2, 2), dtype=np.float64)
        self.kalman_P[:, 0, 0] = 0.5
        self.kalman_P[:, 1, 1] = 2.0

        # Nhiễu quá trình và nhiễu đo lường của bộ lọc Kalman
        self.kf_q_air = 0.04      # Phương sai nhiễu quá trình nút không khí (K^2/bước)
        self.kf_q_mass = 0.008    # Phương sai nhiễu quá trình nút khối nhiệt (K^2/bước)
        self.kf_r_meas = 0.02     # Phương sai nhiễu đo cảm biến (K^2)

        # Trung bình trượt sai số dự báo nhân quả (dùng đặt biên an toàn thích nghi)
        self.err_ema = np.full(self.num_zones, 0.15, dtype=np.float64)

        # Trọng số quy đổi 1 Watt Điện và 1 Watt Gas sang đúng thang phạt của hàm thưởng cuộc thi
        k_ahus = max(1, self.num_ahus)
        # Điện năng: tổng hợp phần phạt chi phí (0.2) và phạt carbon (0.2)
        self.w_elec_per_w = 2.26e-6 / k_ahus
        # Khí tự nhiên (nồi hơi): tổng hợp phần phạt chi phí (0.2) và phạt carbon (0.2)
        self.w_gas_per_w = 1.07e-6 / k_ahus

    def _build_ahu_search_grids(self) -> None:
        """Tạo lưới ứng viên điểm làm việc cho mỗi AHU (144 tổ hợp, tính vector hóa)."""
        recirc_vals = np.array([0.0, 0.25, 0.50, MAX_RECIRCULATION], dtype=np.float64)
        tsup_vals = np.array(
            [self.sup_air_min, 288.0, 291.0, 294.0, 298.0, self.sup_air_max],
            dtype=np.float64,
        )
        p_vals = np.array(
            [MIN_STATIC_PRESSURE_PA, 380.0, 650.0, 1050.0, 1500.0, MAX_STATIC_PRESSURE_PA],
            dtype=np.float64,
        )
        rr, tt, pp = np.meshgrid(recirc_vals, tsup_vals, p_vals, indexing="ij")
        self._grid_r = rr.ravel()            # (M,)
        self._grid_t_cmd = tt.ravel()        # (M,)
        self._grid_p = pp.ravel()            # (M,)
        self._grid_vav_fmax = VAV_MAX_FLOW * np.sqrt(
            self._grid_p / MAX_STATIC_PRESSURE_PA
        )                                    # (M,)

    # ------------------------------------------------------------------
    # Các hàm giải mã quan sát (Observation)
    # ------------------------------------------------------------------

    @staticmethod
    def _to_kelvin(val: float, mean: float, std: float) -> float:
        """Chuyển đổi nhiệt độ an toàn dù cảm biến trả về Kelvin thô (>150) hay đã chuẩn hóa."""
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
            hour_f = 24.0 * ang / (2.0 * math.pi)
        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            ang = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * math.pi
            day_i = int(math.floor(7.0 * ang / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _read_zone_bands(
        self, obs: np.ndarray, default_lo: float, default_hi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self.num_zones, default_lo, dtype=np.float64)
        hi = np.full(self.num_zones, default_hi, dtype=np.float64)
        for i in range(self.num_zones):
            l_idx = self._z_heat_sp[i]
            h_idx = self._z_cool_sp[i]
            if l_idx is not None and h_idx is not None:
                lv = float(obs[l_idx])
                hv = float(obs[h_idx])
                if math.isfinite(lv) and math.isfinite(hv) and 250.0 < lv < hv < 330.0:
                    lo[i] = lv
                    hi[i] = hv
        return lo, hi

    def _update_occupancy_state(
        self, obs: np.ndarray, day_i: int, hour_f: float, comfort_now: bool
    ) -> bool:
        """Phát hiện ngày vắng người / ngày lễ mà không phụ thuộc hằng số chuẩn hóa occupancy."""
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

        # Giá trị cao hơn hẳn mức sàn quan sát được nghĩa là tòa nhà đang có người
        if self.max_occ_obs > self.min_occ_obs + 1e-4:
            has_people = occ_raw > (self.min_occ_obs + 1e-3)
        else:
            # Khi chưa ghi nhận ngày đầu có người, mặc định coi giờ làm việc là có người
            has_people = comfort_now

        if comfort_now:
            if has_people:
                self.workday_seen_occ = True
                self.workday_zero_occ_steps = 0
            else:
                self.workday_zero_occ_steps += 1
        return has_people

    # ------------------------------------------------------------------
    # Động lực học Nhiệt 2 Trạng thái & Bộ quan sát Kalman
    # ------------------------------------------------------------------

    def _build_2state_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tạo các hệ số chuyển trạng thái rời rạc 2 nút (T_air, T_mass) ổn định vô điều kiện."""
        a_am = DT_SEC * self.g_am / self.c_air
        a_ext = DT_SEC * self.u_ext / self.c_air
        a_ma = DT_SEC * self.g_am / self.c_mass

        denom_a = 1.0 + a_am + a_ext
        denom_m = 1.0 + a_ma

        a11 = 1.0 / denom_a
        a12 = a_am / denom_a
        a21 = a_ma / denom_m
        a22 = 1.0 / denom_m
        b_q = (DT_SEC / self.c_air) / denom_a
        return a11, a12, a21, a22, b_q

    def _observer_step(
        self,
        t_meas: np.ndarray,
        oat_k: float,
        comfort_now: bool,
        has_people: bool,
    ) -> None:
        """Thực hiện bước dự đoán + cập nhật Kalman cho (T_air, T_mass) và thích nghi tham số."""
        if self.step_count == 0:
            self.t_air_est = t_meas.copy()
            self.t_mass_est = t_meas.copy()
            return

        a11, a12, a21, a22, b_q = self._build_2state_matrices()

        # Ước lượng nhiệt nội sinh (đèn, thiết bị, thân nhiệt người) ở bước trước
        gain_w_m2 = 10.0 if self.prev_comfort_now else 2.0
        occ_gain = 100.0 if (self.prev_comfort_now and has_people) else 0.0
        q_int_prev = self.zone_area * gain_w_m2 + occ_gain
        q_total_prev = self.prev_q_hvac + q_int_prev + self.q_bias

        # 1) Dự đoán trạng thái 2 nút (số hạng truyền nhiệt ra ngoài trời nằm trong a11 và b_oat)
        b_oat = (DT_SEC * self.u_ext / self.c_air) / (
            1.0 + DT_SEC * (self.g_am + self.u_ext) / self.c_air
        )
        t_air_pred = a11 * self.t_air_est + a12 * self.t_mass_est + b_oat * self.prev_oat + b_q * q_total_prev
        t_mass_pred = a21 * self.t_air_est + a22 * self.t_mass_est

        # 2) Tính sai số dự báo nhân quả TRƯỚC khi hiệu chỉnh Kalman
        innov = np.clip(t_meas - t_air_pred, -8.0, 8.0)
        self.err_ema = 0.92 * self.err_ema + 0.08 * np.abs(innov)

        # 3) Dự đoán ma trận hiệp phương sai: P_pred = A P A^T + Q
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

        # 4) Cập nhật Kalman với phép đo vô hướng (chỉ đo T_air, H = [1, 0])
        s_inv = 1.0 / (pp00 + self.kf_r_meas)
        k0 = pp00 * s_inv
        k1 = pp01 * s_inv

        self.t_air_est = t_air_pred + k0 * innov
        self.t_mass_est = t_mass_pred + k1 * innov

        self.kalman_P[:, 0, 0] = (1.0 - k0) * pp00
        self.kalman_P[:, 0, 1] = (1.0 - k0) * pp01
        self.kalman_P[:, 1, 0] = self.kalman_P[:, 0, 1]
        self.kalman_P[:, 1, 1] = np.maximum(1e-4, pp11 - k1 * pp01)

        # 5) Thích nghi trực tuyến có chặn cho độ dẫn vỏ U_ext và nhiễu tải Q_bias
        #    Tốc độ học chậm để không bám nhầm theo xung bật/tắt ngắn hạn của HVAC.
        dt_ext = self.prev_oat - self.t_air_est
        lr_bias = 0.08 / np.maximum(b_q, 1e-6)
        self.q_bias = np.clip(self.q_bias + 0.025 * innov / np.maximum(b_q, 1e-6), -3500.0, 3500.0)
        # Suy giảm nhẹ q_bias để sai lệch dài hạn được hấp thụ dần sang u_ext
        self.q_bias *= 0.995

        # Chỉ cập nhật u_ext khi chênh lệch nhiệt độ trong - ngoài đủ lớn (|dT| > 3 K)
        mask_u = np.abs(dt_ext) > 3.0
        if np.any(mask_u):
            # Độ nhạy d(T_air_pred)/d(u_ext) xấp xỉ b_q * (T_oat - T_air)
            grad_u = b_q[mask_u] * dt_ext[mask_u]
            step_u = 0.015 * innov[mask_u] * grad_u / (grad_u * grad_u + 1e-4)
            self.u_ext[mask_u] = np.clip(self.u_ext[mask_u] + step_u, 2.0, 900.0)
        _ = lr_bias  # giữ nguyên biến cục bộ cho đồng nhất cấu trúc

    # ------------------------------------------------------------------
    # Bộ điều khiển MPC đa bước chân trời ngắn (T_air, T_mass)
    # ------------------------------------------------------------------

    def _compute_mpc_targets(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        comfort_now: bool,
        comfort_soon: bool,
        has_people: bool,
        band_lo: np.ndarray,
        band_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Chạy mô phỏng thả trôi 2 trạng thái nhiều bước để tính công suất nhiệt mục tiêu Q*_hvac.

        Trả về:
            q_target: công suất nhiệt HVAC mục tiêu cho từng zone (W)
            eff_lo, eff_hi: dải nhiệt độ mục tiêu hiệu dụng cho bước hiện tại (K)
            occ_weight: trọng số phạt thoải mái cho từng zone tại bước t+1
        """
        a11, a12, a21, a22, b_q = self._build_2state_matrices()
        b_oat = (DT_SEC * self.u_ext / self.c_air) / (
            1.0 + DT_SEC * (self.g_am + self.u_ext) / self.c_air
        )

        # Độ dài chân trời MPC: mặc định H=6 bước (30 phút), tự động mở rộng tới 18 bước (90 phút)
        # trước giờ mở cửa buổi sáng để quá trình làm ấm/mát sớm tự nảy sinh từ vật lý.
        is_weekday = day_i < 5
        mins_to_morning = (self.morning_start_hour - hour_f) * 60.0
        is_pre_morning = (
            (not comfort_now)
            and (comfort_soon or (is_weekday and 0.0 < mins_to_morning <= 90.0))
        )
        horizon = 6
        if is_pre_morning:
            if mins_to_morning > 0.0:
                steps_until = int(math.ceil(mins_to_morning / 5.0))
                horizon = min(18, max(6, steps_until + 2))
            else:
                horizon = 12

        # Nhận diện ngày nghỉ lễ / ngày trống người (quá 30 phút trong giờ làm mà vẫn 0 người)
        empty_holiday = (
            comfort_now
            and (not self.workday_seen_occ)
            and (self.workday_zero_occ_steps >= 6)
            and (hour_f >= self.morning_start_hour + 0.5)
        )

        # Dựng chuỗi dải nhiệt độ mục tiêu tương lai [H, V] và cờ có người [H]
        lo_h = np.empty((horizon, self.num_zones), dtype=np.float64)
        hi_h = np.empty((horizon, self.num_zones), dtype=np.float64)
        active_h = np.zeros(horizon, dtype=np.float64)

        for k in range(horizon):
            h_fut = hour_f + (k + 1) * (DT_SEC / 3600.0)
            d_fut = (day_i + int(h_fut // 24.0)) % 7
            h_mod = h_fut % 24.0
            in_work_fut = (d_fut < 5) and (self.morning_start_hour <= h_mod < self.evening_start_hour)
            # Ưu tiên tin vào cờ comfort_mode_soon (nhìn trước 60 phút) từ bộ mô phỏng nếu có
            if k == 0 and comfort_now:
                in_work_fut = True
            elif (k + 1) == 12 and self.comfort_soon_idx is not None:
                in_work_fut = comfort_soon

            if in_work_fut and not empty_holiday:
                lo_h[k] = self.comfort_window[0]
                hi_h[k] = self.comfort_window[1]
                active_h[k] = 1.0
            else:
                lo_h[k] = self.eco_window[0]
                hi_h[k] = self.eco_window[1]
                active_h[k] = 0.0

        # Neo bước k=0 theo đúng cảm biến setpoint của từng zone trong giờ làm việc
        if comfort_now and not empty_holiday:
            lo_h[0] = band_lo
            hi_h[0] = band_hi

        # Biên an toàn nhân quả thích nghi (dày hơn cho zone ngoài biên dễ nhiễu, mỏng hơn cho zone lõi)
        margin = np.clip(0.12 + 0.55 * self.err_ema, 0.12, 0.55)

        # Mô phỏng quỹ đạo thả trôi 2 trạng thái (Q_hvac = 0) & đáp ứng bước tích lũy S(k)
        ta = self.t_air_est.copy()
        tm = self.t_mass_est.copy()
        # Đáp ứng của (T_air, T_mass) với công suất đơn vị 1 W duy trì liên tục từ bước 0..k
        sa = np.zeros(self.num_zones, dtype=np.float64)
        sm = np.zeros(self.num_zones, dtype=np.float64)

        q_heat_req = np.zeros(self.num_zones, dtype=np.float64)
        q_cool_req = np.zeros(self.num_zones, dtype=np.float64)

        for k in range(horizon):
            gain_k = 10.0 if active_h[k] > 0.5 else 2.0
            occ_k = 100.0 if active_h[k] > 0.5 else 0.0
            q_int_k = self.zone_area * gain_k + occ_k

            ta_next = a11 * ta + a12 * tm + b_oat * oat_k + b_q * (q_int_k + self.q_bias)
            tm_next = a21 * ta + a22 * tm
            ta, tm = ta_next, tm_next

            sa_next = a11 * sa + a12 * sm + b_q
            sm_next = a21 * sa + a22 * sm
            sa, sm = sa_next, sm_next

            # Ràng buộc chặt các bước có người (và giữ ngưỡng an toàn mềm ngoài giờ)
            if active_h[k] > 0.5:
                # Công suất không đổi cần thiết trên các bước 0..k để hạ cánh vào [lo + margin, hi - margin]
                m_k = margin if k == 0 else margin * 0.75
                shortfall = (lo_h[k] + m_k) - ta
                excess = ta - (hi_h[k] - m_k)

                # Kết hợp nhu cầu tức thời bước 0 và phân bổ đều làm ấm/mát sớm nhiều bước
                q_h_k = np.maximum(0.0, shortfall) / np.maximum(sa, 1e-6)
                q_c_k = np.maximum(0.0, excess) / np.maximum(sa, 1e-6)

                q_heat_req = np.maximum(q_heat_req, q_h_k)
                q_cool_req = np.maximum(q_cool_req, q_c_k)
            else:
                # Ngoài giờ làm việc, chỉ chặn nhẹ khi nhiệt độ trôi vượt quá dải eco
                if k == 0:
                    q_h_eco = np.maximum(0.0, (lo_h[0] - 0.5) - ta) / np.maximum(sa, 1e-6)
                    q_c_eco = np.maximum(0.0, ta - (hi_h[0] + 0.5)) / np.maximum(sa, 1e-6)
                    q_heat_req = np.maximum(q_heat_req, 0.35 * q_h_eco)
                    q_cool_req = np.maximum(q_cool_req, 0.35 * q_c_eco)

        # Tổng hợp công suất mục tiêu: dương là sưởi, âm là làm mát
        q_target = np.where(q_heat_req >= q_cool_req, q_heat_req, -q_cool_req)

        # Dải nhiệt độ hiệu dụng và trọng số phạt cho bộ tối ưu điểm làm việc AHU
        eff_lo = lo_h[0]
        eff_hi = hi_h[0]
        if comfort_now and not empty_holiday:
            # Trọng số phạt thoải mái đúng của cuộc thi: 0.6 / V
            w_occ_base = 0.6 / max(1, self.num_zones)
            # Tăng nhẹ trọng số khi đã xác nhận có người so với lúc đầu giờ sáng chưa đông
            occ_weight = np.full(
                self.num_zones, w_occ_base * (1.05 if has_people else 0.75), dtype=np.float64
            )
        elif is_pre_morning:
            # Giai đoạn tiền điều hòa buổi sáng: kéo dần biên về dải comfort để AHU khởi động đúng lúc
            eff_lo = np.minimum(eff_lo, self.comfort_window[0])
            eff_hi = np.maximum(eff_hi, self.comfort_window[1])
            eff_lo = np.where(q_target > 50.0, self.comfort_window[0], eff_lo)
            eff_hi = np.where(q_target < -50.0, self.comfort_window[1], eff_hi)
            occ_weight = np.full(
                self.num_zones, 0.45 / max(1, self.num_zones), dtype=np.float64
            )
        else:
            # Ban đêm / cuối tuần không có người: phạt thoải mái = 0 nên dùng trọng số rất nhỏ
            occ_weight = np.full(self.num_zones, 0.02 / max(1, self.num_zones), dtype=np.float64)

        return q_target, eff_lo, eff_hi, occ_weight

    @staticmethod
    def _comfort_regret(temp: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Đường cong phạt thoải mái đúng của simulator (tuyến tính <= 5K, bậc hai > 5K)."""
        dev = np.maximum(0.0, np.maximum(lo - temp, temp - hi))
        lin = dev / 5.0
        quad = 1.0 + ((dev - 5.0) / 5.0) ** 2
        return np.where(dev <= 5.0, lin, quad)

    # ------------------------------------------------------------------
    # Tối ưu Điểm làm việc AHU theo Vector hóa
    # ------------------------------------------------------------------

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_k: float,
        q_target: np.ndarray,
        eff_lo: np.ndarray,
        eff_hi: np.ndarray,
        occ_weight: np.ndarray,
        comfort_now: bool,
    ) -> dict[str, Any]:
        """Tối ưu đồng thời (run, recirc, T_sup_cmd, P_static, dampers, reheat_w) cho 1 AHU."""
        z_idx = ctrl["zone_indices"]
        a_idx = ctrl["ahu_idx"]
        n_z = len(z_idx)
        if n_z == 0:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": oat_k,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.empty(0, dtype=np.float64),
                "reheat_w": np.empty(0, dtype=np.float64),
                "q_deliv": np.empty(0, dtype=np.float64),
            }

        ta = self.t_air_est[z_idx]         # (Z,)
        tm = self.t_mass_est[z_idx]        # (Z,)
        qt = q_target[z_idx]               # (Z,)
        lo = eff_lo[z_idx]                 # (Z,)
        hi = eff_hi[z_idx]                 # (Z,)
        ow = occ_weight[z_idx]             # (Z,)

        a11, a12, _, _, b_q = self._build_2state_matrices()
        a11_z = a11[z_idx]
        a12_z = a12[z_idx]
        b_q_z = b_q[z_idx]
        b_oat_z = (DT_SEC * self.u_ext[z_idx] / self.c_air[z_idx]) / (
            1.0 + DT_SEC * (self.g_am[z_idx] + self.u_ext[z_idx]) / self.c_air[z_idx]
        )

        gain_w_m2 = 10.0 if comfort_now else 2.0
        q_int_z = self.zone_area[z_idx] * gain_w_m2 + (100.0 if comfort_now else 0.0)
        ta_free = a11_z * ta + a12_z * tm + b_oat_z * oat_k + b_q_z * (q_int_z + self.q_bias[z_idx])

        # --- Phương án 0: Tắt AHU (OFF) ---
        # Tính phạt thoải mái khi thả trôi và độ trễ mục tiêu nếu đang tiền điều hòa sáng sớm
        off_regret = float(np.sum(ow * self._comfort_regret(ta_free, lo, hi)))
        if not comfort_now and np.any(np.abs(qt) > 100.0):
            dt_miss = np.abs(qt) * b_q_z
            off_regret += float(np.sum(ow * (dt_miss / 5.0)))
        cost_off = off_regret

        # Rút gọn nhanh: nếu mọi zone đều không cần nhiệt/lạnh và không bị phạt thì giữ OFF
        if np.all(np.abs(qt) < 25.0) and off_regret < 1e-4:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": float(np.mean(ta)),
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "q_deliv": np.zeros(n_z, dtype=np.float64),
            }

        # --- Phương án 1: Bật AHU (ON - đánh giá vector hóa toàn bộ M=144 ứng viên) ---
        t_ret = float(np.mean(ta))
        r_g = self._grid_r[:, None]             # (M, 1)
        t_cmd_g = self._grid_t_cmd[:, None]     # (M, 1)
        p_g = self._grid_p[:, None]             # (M, 1)
        fmax_g = self._grid_vav_fmax[:, None]   # (M, 1)

        t_mix_g = r_g * t_ret + (1.0 - r_g) * oat_k
        t_sup_g = np.minimum(t_mix_g, t_cmd_g)  # AHU chỉ có thể làm mát (M, 1)

        ta_b = ta[None, :]                      # (1, Z)
        qt_b = qt[None, :]                      # (1, Z)
        t_max_coil = min(VAV_MAX_DISCHARGE_K, max(water_temp_k, 315.0))

        # Giải tích tìm độ mở damper và công suất reheat tối ưu cho từng cặp (ứng viên m, zone z)
        # 1) Các zone cần làm mát (qt < 0):
        cool_dt = np.maximum(0.25, ta_b - t_sup_g)
        f_cool = np.where(t_sup_g < ta_b - 0.1, (-qt_b) / (AIR_RHO_CP * cool_dt), 0.0)

        # 2) Các zone cần sưởi (qt > 0): đủ lưu lượng gió sao cho nhiệt độ khí xả <= t_max_coil
        heat_dt = np.maximum(0.5, t_max_coil - ta_b)
        f_heat = qt_b / (AIR_RHO_CP * heat_dt)

        f_req = np.where(qt_b < -20.0, f_cool, np.where(qt_b > 20.0, f_heat, 0.0))
        dampers = np.clip(f_req / np.maximum(fmax_g, 1e-4), VAV_MIN_DAMPER, 1.0)

        # Lưu lượng gió thực tế sau khi áp trần tổng lưu lượng AHU (20 m^3/s)
        f_unres = dampers * fmax_g                                      # (M, Z)
        f_sum = np.sum(f_unres, axis=1, keepdims=True)                  # (M, 1)
        flow_ratio = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
        f_act = f_unres * flow_ratio                                    # (M, Z)
        f_ahu = np.sum(f_act, axis=1)                                   # (M,)

        # Nhiệt hiện từ dòng khí cấp (W)
        q_air = AIR_RHO_CP * f_act * (t_sup_g - ta_b)                   # (M, Z)

        # Công suất cuộn reheat tối ưu (W): bù phần chênh (qt - q_air) trong giới hạn vật lý cuộn
        q_reheat_cap = AIR_RHO_CP * f_act * np.maximum(0.0, t_max_coil - t_sup_g)
        # Đồng thời ngăn khí thông gió tối thiểu (damper 10%) làm quá lạnh các zone đã đạt nhiệt độ
        q_min_temper = np.where(
            (qt_b >= -20.0) & (ta_free[None, :] + b_q_z[None, :] * q_air < lo[None, :]),
            np.maximum(0.0, (lo[None, :] - ta_free[None, :]) / np.maximum(b_q_z[None, :], 1e-6) - q_air),
            0.0,
        )
        q_reheat_need = np.where(qt_b > 20.0, np.maximum(0.0, qt_b - q_air), q_min_temper)
        q_reheat = np.clip(q_reheat_need, 0.0, q_reheat_cap)            # (M, Z)

        q_deliv = q_air + q_reheat                                      # (M, Z)
        ta_next = ta_free[None, :] + b_q_z[None, :] * q_deliv           # (M, Z)

        # Đánh giá tổng chi phí theo đúng hàm thưởng cuộc thi trên toàn bộ M ứng viên:
        #   1) Phạt thoải mái (đúng nhánh tuyến tính / bậc hai)
        regret_m = np.sum(ow[None, :] * self._comfort_regret(ta_next, lo[None, :], hi[None, :]), axis=1)
        #   Bổ sung phạt bám mục tiêu nhẹ trong giai đoạn tiền điều hòa nhiều bước
        if not comfort_now:
            track_err = np.maximum(0.0, np.abs(qt_b) - np.abs(q_deliv)) * b_q_z[None, :]
            regret_m += 0.65 * np.sum(ow[None, :] * (track_err / 5.0), axis=1)

        #   2) Điện năng quạt (quạt cấp + quạt thải)
        p_fan_w = f_ahu * self._grid_p * (2.0 - self._grid_r) / FAN_EFFICIENCY

        #   3) Điện năng máy lạnh (chỉ phát sinh khi T_mix > T_sup)
        q_cool_w = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_g[:, 0] - t_sup_g[:, 0])
        p_chiller_w = q_cool_w / COOLING_COP

        #   4) Khí đốt nồi hơi (tổng nhiệt các cuộn reheat)
        q_gas_w = np.sum(q_reheat, axis=1)

        energy_cost_m = (
            self.w_elec_per_w * (p_fan_w + p_chiller_w)
            + self.w_gas_per_w * q_gas_w
        )
        total_cost_m = regret_m + energy_cost_m

        best_m = int(np.argmin(total_cost_m))
        cost_on = float(total_cost_m[best_m])

        # Ngưỡng trễ chống đóng/ngắt liên tục (anti-cycling) mỗi 5 phút
        switch_penalty = 0.00015
        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_penalty
        else:
            choose_on = cost_on + switch_penalty < cost_off

        if not choose_on:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "q_deliv": np.zeros(n_z, dtype=np.float64),
            }

        return {
            "run": 1,
            "recirc": float(self._grid_r[best_m]),
            "t_sup_cmd": float(self._grid_t_cmd[best_m]),
            "t_sup_actual": float(t_sup_g[best_m, 0]),
            "p_static": float(self._grid_p[best_m]),
            "dampers": dampers[best_m].copy(),
            "reheat_w": q_reheat[best_m].copy(),
            "q_deliv": q_deliv[best_m].copy(),
        }

    # ------------------------------------------------------------------
    # Nghịch đảo Hệ thống Nước nóng Áp suất Tối thiểu
    # ------------------------------------------------------------------

    def _solve_hot_water_system(
        self,
        zone_reheat_w: np.ndarray,
        zone_t_sup: np.ndarray,
        water_temp_now: float,
        oat_k: float,
        comfort_soon: bool,
    ) -> tuple[int, float, float, np.ndarray]:
        """Nghịch đảo nhu cầu nhiệt cuộn reheat thành (hws_run, water_sp_k, dp_bar, zone_valves)."""
        valves = np.zeros(self.num_zones, dtype=np.float64)
        total_reheat = float(np.sum(zone_reheat_w))

        if total_reheat <= 50.0:
            # Không có nhu cầu sưởi: tắt bơm; chỉ nạp ấm nhẹ nồi hơi nếu sắp vào buổi sáng rét
            if comfort_soon and oat_k < 280.0:
                sp = float(np.clip(335.0 - 0.5 * (oat_k - 265.0), 322.0, 348.0))
            else:
                sp = self.water_min
            return 0, sp, 0.0, valves

        # Nhiệt độ nước hiệu dụng hiện có trong bình (bình có quán tính nhiệt)
        t_w_eff = max(water_temp_now, 315.0)
        dt_coil = np.maximum(2.0, t_w_eff - zone_t_sup)

        # Lưu lượng nước nóng cần cho mỗi zone (m^3/s): Q = c_w * rho_w * F_w * (T_w - T_sup)
        fw_req = zone_reheat_w / (WATER_RHO_CP * dt_coil)
        max_fw = float(np.max(fw_req))

        # Tính chênh áp bơm tối thiểu (bar) sao cho van tải lớn nhất mở quanh 92% (giảm điện bơm)
        # F_w = valve * Kv * sqrt(dP) / 3600  =>  dP = (F_w * 3600 / (0.92 * Kv))^2
        dp_needed = (max_fw * 3600.0 / (0.92 * VAV_REHEAT_KV)) ** 2
        dp_bar = float(np.clip(dp_needed, 0.25, self.dp_max))

        # Độ mở van reheat chính xác [0, 1] cho từng zone
        denom_v = VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
        valves = np.clip(fw_req / max(denom_v, 1e-9), 0.0, 1.0)

        # Điểm đặt nhiệt độ nước theo nhu cầu: tăng mượt theo mức bão hòa van và độ lạnh ngoài trời
        peak_valve = float(np.max(valves))
        cold_boost = max(0.0, (285.0 - oat_k) / 35.0) * 18.0
        load_boost = peak_valve * 24.0
        water_sp = float(np.clip(318.0 + load_boost + cold_boost, self.water_min, self.water_max))

        return 1, water_sp, dp_bar, valves

    # ------------------------------------------------------------------
    # Hàm chuẩn hóa hành động về [-1, 1]
    # ------------------------------------------------------------------

    @staticmethod
    def _norm(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return -1.0
        return float(np.clip(2.0 * (val - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    # ------------------------------------------------------------------
    # Vòng điều khiển chính mỗi bước 5 phút
    # ------------------------------------------------------------------

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Return one action for the current observation.

        Args:
            obs: Flat observation vector for this building.

        Returns:
            ``{"continuous_action": float32 (3K+2+2V,),
               "discrete_action": int32 (K+1,)}``
        """
        obs_arr = np.asarray(obs, dtype=np.float64)

        # Luôn khởi tạo hành động liên tục bằng -1.0 (đóng/tối thiểu), KHÔNG dùng 0.0 (mở 50%)
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        if self.num_zones == 0 or self.num_ahus == 0:
            return {"continuous_action": continuous, "discrete_action": discrete}

        # 1) Giải mã thời gian, cờ lịch trình, số người, thời tiết, nước nóng & nhiệt độ các zone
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
        has_people = self._update_occupancy_state(obs_arr, day_i, hour_f, comfort_now)

        # Nhiệt độ không khí các zone (đã giải chuẩn hóa về đơn vị Kelvin)
        t_meas = np.array(
            [
                self._to_kelvin(float(obs_arr[idx]), self.zone_temp_mean, self.zone_temp_std)
                for idx in self._z_temp_obs
            ],
            dtype=np.float64,
        )

        # Nhiệt độ khí ngoài trời (cảm biến AHU ở Kelvin thô, tự động xử lý cả 2 trường hợp)
        if self.global_oat_idx is not None:
            oat_k = self._to_kelvin(float(obs_arr[self.global_oat_idx]), self.oat_mean, self.oat_std)
        else:
            oat_k = self.prev_oat
        if self.step_count == 0:
            self.oat_ema_slow = oat_k
        else:
            self.oat_ema_slow = 0.995 * self.oat_ema_slow + 0.005 * oat_k

        # Cảm biến nhiệt độ nước cấp từ hệ thống nước nóng (Kelvin thô)
        if self.hws_temp_sensor_idx is not None:
            w_raw = float(obs_arr[self.hws_temp_sensor_idx])
            water_temp_now = w_raw if (math.isfinite(w_raw) and w_raw > 250.0) else self.prev_water_temp
        else:
            water_temp_now = self.prev_water_temp

        # Dải nhiệt độ mục tiêu đọc trực tiếp từ cảm biến từng zone (đồng bộ với bộ chấm điểm)
        def_lo, def_hi = self.comfort_window if comfort_now else self.eco_window
        band_lo, band_hi = self._read_zone_bands(obs_arr, def_lo, def_hi)

        # 2) Cập nhật bộ quan sát Kalman 2 trạng thái (T_air, T_mass) và tham số nhiệt trực tuyến
        self._observer_step(t_meas, oat_k, comfort_now, has_people)

        # 3) Chạy MPC chân trời ngắn nhiều bước để lấy công suất nhiệt mục tiêu Q*_hvac cho từng zone
        q_target, eff_lo, eff_hi, occ_weight = self._compute_mpc_targets(
            oat_k=oat_k,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
            band_lo=band_lo,
            band_hi=band_hi,
        )

        # 4) Tối ưu điểm làm việc cho từng AHU cùng các hộp VAV trực thuộc
        zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)
        zone_t_sup = np.full(self.num_zones, 293.0, dtype=np.float64)
        zone_q_deliv = np.zeros(self.num_zones, dtype=np.float64)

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
                water_temp_k=water_temp_now,
                q_target=q_target,
                eff_lo=eff_lo,
                eff_hi=eff_hi,
                occ_weight=occ_weight,
                comfort_now=comfort_now,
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
                zone_q_deliv[z_i] = float(sol["q_deliv"][k_local])

            self.prev_ahu_on[a_idx] = int(sol["run"])
            self.prev_ahu_sup_temp[a_idx] = float(sol["t_sup_actual"])
            self.prev_ahu_pressure[a_idx] = float(sol["p_static"])

        # 5) Nghịch đảo tổng nhu cầu nhiệt reheat thành lệnh hệ thống nước nóng áp suất tối thiểu
        hws_run, water_sp, dp_bar, zone_valves = self._solve_hot_water_system(
            zone_reheat_w=zone_reheat_w,
            zone_t_sup=zone_t_sup,
            water_temp_now=water_temp_now,
            oat_k=oat_k,
            comfort_soon=comfort_soon,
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

        # Lưu trạng thái hiện tại để dự đoán bộ quan sát 2 trạng thái ở bước kế tiếp
        self.prev_oat = oat_k
        self.prev_water_temp = water_temp_now
        self.prev_comfort_now = comfort_now
        self.prev_q_hvac = zone_q_deliv
        self.step_count += 1

        # Chốt an toàn số học trước khi trả về môi trường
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
