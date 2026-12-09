# Feature Contract, Action Codec Contract & Environment Wrapper Specification

Tài liệu này định nghĩa hợp đồng dữ liệu bất biến theo kích thước tòa nhà (**Scale-Free Contract**) dùng chung cho toàn bộ các mô hình ML/RL độc lập sau này (DeepSets, GNN, Attention, Behavior Cloning, IQL, CQL, PPO).

- Mã nguồn triển khai:
  - `ml_rl/envs/representation.py` (`CausalObservationExtractor`, `StructuredObservation`)
  - `ml_rl/envs/action_codec.py` (`HybridActionCodec`, `StructuredAction`)
  - `ml_rl/envs/wrapper.py` (`SmartBuildingMLRLEnv`)

---

## 1. Nguyên tắc bất biến & Ràng buộc cuộc thi

1. **Bất biến kích thước tòa nhà (Scale-Free):** Chiều đặc trưng cố định (`D_GLOBAL=25`, `D_PLANT=12`, `D_AHU=22`, `D_ZONE=20`) trên mọi tòa nhà; chỉ số lượng node AHU $K$ và Zone $V$ thay đổi.
2. **Nhân quả tuyệt đối (Strictly Causal):** Tại bước $t$, đặc trưng chỉ dùng $o_0, \dots, o_t$, hành động trước $a_{t-1}$ (nếu có), và `building_meta_data` tĩnh. Không dùng dữ liệu tương lai, không dùng building ID, weather ID hay biến nội tại simulator.
3. **Đồng nhất đồng hồ Training / Inference:** Thời gian ngày/tuần (`hod_sin_000`, `hod_cos_000`, `dow_sin_000`, `dow_cos_000`) được đọc trực tiếp từ vector observation của simulator (khớp 100% đồng hồ `SetpointSchedule`), triệt tiêu hoàn toàn lỗi lệch UTC/local time từng xuất hiện ở pipeline `ml/` cũ.
4. **Chuẩn hóa vật lý, không rò rỉ thống kê:** Mọi sensor được khử chuẩn hóa về đơn vị SI vật lý bằng chính `observation_normalization_metadata` (tra cứu khớp chính xác `measurement_name` giống `StandardScoreObservationNormalizer`), sau đó đưa về thang vật lý cố định. **Không** fit scaler trên Validation hoặc OOD.
5. **Hợp đồng thiếu dữ liệu & NaN/Inf:**
   - Sensor cốt lõi thiếu trong `observation_field_names` → `RepresentationError` ngay khi khởi tạo.
   - Giá trị `NaN` hoặc `Inf` ở bất kỳ sensor nào được đọc → `RepresentationError` (tuyệt đối không âm thầm thay bằng 0).
   - Hình học `zone_map`/`floor_plan` không bắt buộc: nếu vắng mặt, cờ `zone_has_geometry = 0.0`, `zone_rel_area = 1.0`, `zone_ext_exposure = 0.0`, `zone_int_wall_ratio = 0.0`, `zone_edge_index` rỗng `(2, 0)`.
   - Bước khởi tạo `t = 0` chưa có hành động trước: cờ `has_prev_action = 0.0`, các trường `*_prev_*` = `0.0`.
6. **Tính đẳng biến hoán vị (Permutation Equivariance):** Hoán vị thứ tự AHU hoặc Zone sẽ hoán vị tương ứng hàng của `ahu_features`/`zone_features`, ánh xạ `zone_to_ahu` và cạnh `zone_edge_index`, trong khi `global_features` và `plant_features` bất biến hoàn toàn.

---

## 2. Cấu trúc `StructuredObservation`

| Thành phần | Dtype | Shape | Mô tả |
|---|---|---|---|
| `global_features` | `float32` | `(25,)` | Thời tiết, lịch sử OAT nhân quả, giờ địa phương, lịch comfort, mật độ người, tóm tắt nhiệt toàn tòa nhà |
| `plant_features` | `float32` | `(12,)` | Trạng thái Hot Water System (HWS), xu hướng nhiệt nước, hành động plant bước trước |
| `ahu_features` | `float32` | `(K, 22)` | Trạng thái từng AHU, áp suất tĩnh, lưu lượng, tóm tắt vùng phục vụ, hành động AHU bước trước |
| `zone_features` | `float32` | `(V, 20)` | Nhiệt độ từng zone, biên độ comfort, xu hướng nhiệt, hình học, vị trí van/damper, hành động zone bước trước |
| `zone_to_ahu` | `int32` | `(V,)` | Chỉ số AHU phụ trách từng zone, giá trị trong `[0, K-1]` |
| `zone_edge_index` | `int32` | `(2, E)` | Đồ thị kề tường nội bộ đối xứng `(src, dst)` trích từ `zone_map` |
| `zone_edge_weight` | `float32` | `(E,)` | Diện tích tường chung chuẩn hóa `wall_area_m2 / 50.0`, giới hạn `[0, 5]` |

---

## 3. Bảng Feature Contract chi tiết

### 3.1. Global Features (`shape = (25,)`, `float32`)

| # | Tên | Ý nghĩa | Nguồn obs / metadata | Đơn vị gốc | Chuẩn hóa áp dụng | Phạm vi điển hình | Xử lý thiếu / khởi tạo | Hợp lệ tại inference |
|---:|---|---|---|---|---|---|---|---|
| 0 | `oat_norm` | Nhiệt độ không khí ngoài trời (OAT) | Mean `ahs_ahu_*_outside_air_temperature_sensor` | K | `(OAT - 293.15) / 20.0` | `[-3.5, +1.5]` | Thiếu/NaN → lỗi | Có |
| 1 | `oat_delta_15m` | Biến thiên OAT 15 phút (3 bước) | Lịch sử OAT nhân quả | K | `(OAT_t - OAT_{t-3}) / 5.0` | `[-1.5, +1.5]` | `0.0` khi `n < 4` | Có |
| 2 | `oat_delta_1h` | Biến thiên OAT 1 giờ (12 bước) | Lịch sử OAT nhân quả | K | `(OAT_t - OAT_{t-12}) / 10.0` | `[-2.0, +2.0]` | `0.0` khi `n < 13` | Có |
| 3 | `oat_delta_3h` | Biến thiên OAT 3 giờ (36 bước) | Lịch sử OAT nhân quả | K | `(OAT_t - OAT_{t-36}) / 15.0` | `[-2.0, +2.0]` | `0.0` khi `n < 37` | Có |
| 4 | `oat_delta_6h` | Biến thiên OAT 6 giờ (72 bước) | Lịch sử OAT nhân quả | K | `(OAT_t - OAT_{t-72}) / 20.0` | `[-2.0, +2.0]` | `0.0` khi `n < 73` | Có |
| 5 | `oat_ema_fast_diff` | Độ lệch OAT so với EMA 1h (`α=2/13`) | Lịch sử OAT nhân quả | K | `(OAT_t - EMA_1h) / 5.0` | `[-2.0, +2.0]` | `0.0` tại `t=0` | Có |
| 6 | `oat_ema_slow_diff` | Độ lệch OAT so với EMA 6h (`α=2/73`) | Lịch sử OAT nhân quả | K | `(OAT_t - EMA_6h) / 10.0` | `[-2.5, +2.5]` | `0.0` tại `t=0` | Có |
| 7 | `oat_rel_mean_24h` | Vị trí OAT so với trung bình trượt 24h | Cửa sổ 288 bước OAT | K | `(OAT_t - mean_24h) / 15.0` | `[-2.0, +2.0]` | Dùng cửa sổ hiện có `1..288` | Có |
| 8 | `oat_std_24h` | Biên độ dao động OAT trong 24h | Cửa sổ 288 bước OAT | K | `std_24h / 10.0` | `[0.0, 2.0]` | `0.0` tại `t=0` | Có |
| 9 | `oat_hist_fill_frac` | Mức độ lấp đầy cửa sổ 24h (warmup flag) | Đếm bước nhân quả | Tỷ lệ | `min(n, 288) / 288.0` | `[1/288, 1.0]` | Luôn xác định | Có |
| 10 | `hod_sin_1` | Sin giờ trong ngày (đồng hồ lịch địa phương) | `obs["hod_sin_000"]` | Không thứ nguyên | Giữ nguyên | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 11 | `hod_cos_1` | Cos giờ trong ngày | `obs["hod_cos_000"]` | Không thứ nguyên | Giữ nguyên | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 12 | `hod_sin_2` | Hài bậc 2 `sin(2·hod)` | Từ `hod_sin_000, hod_cos_000` | Không thứ nguyên | `2·sin·cos` | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 13 | `hod_cos_2` | Hài bậc 2 `cos(2·hod)` | Từ `hod_cos_000` | Không thứ nguyên | `2·cos² - 1` | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 14 | `dow_sin_1` | Sin thứ trong tuần | `obs["dow_sin_000"]` | Không thứ nguyên | Giữ nguyên | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 15 | `dow_cos_1` | Cos thứ trong tuần | `obs["dow_cos_000"]` | Không thứ nguyên | Giữ nguyên | `[-1.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 16 | `comfort_mode_now` | Đang trong giờ comfort hay không | `obs["comfort_mode_now"]` | Nhị phân | Giữ nguyên | `{0.0, 1.0}` | Thiếu/NaN → lỗi | Có |
| 17 | `comfort_mode_soon` | Sẽ vào giờ comfort sau 60 phút | `obs["comfort_mode_soon"]` | Nhị phân | Giữ nguyên | `{0.0, 1.0}` | Thiếu/NaN → lỗi | Có |
| 18 | `hours_to_morning_norm` | Khoảng cách giờ có dấu tới `morning_start_hour` | `hod` + `metadata["morning_start_hour"]` | Giờ | `signed_cyclic_h / 12.0` | `[-1.0, 1.0]` | Mặc định `6.0` nếu meta thiếu | Có |
| 19 | `hours_to_evening_norm` | Khoảng cách giờ có dấu tới `evening_start_hour` | `hod` + `metadata["evening_start_hour"]` | Giờ | `signed_cyclic_h / 12.0` | `[-1.0, 1.0]` | Mặc định `19.0` nếu meta thiếu | Có |
| 20 | `occupants_per_zone` | Mật độ người bất biến theo số zone | `obs["num_occupants"]` và hệ số `c = occupancy_normalization_constant` trong metadata (mặc định 0) | Người | Khôi phục `occ = round(obs * (c + 1) + c)`, sau đó `clip(occ / V, 0.0, 5.0)` | `[0.0, 2.5]` | Thiếu/NaN → lỗi | Có |
| 21 | `mean_zone_temp_err_norm` | Lệch nhiệt trung bình toàn tòa so với tâm dải | Tổng hợp từ `zone_temp` & setpoints | K | `mean((T_v - T_mid_v) / 5.0)` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 22 | `max_zone_cold_violation_norm` | Vi phạm lạnh nặng nhất toàn tòa nhà | Tổng hợp từ `zone_temp` & `heat_sp` | K | `max(max(0, T_h - T_v)) / 5.0` | `[0.0, +5.0]` | Thiếu/NaN → lỗi | Có |
| 23 | `max_zone_hot_violation_norm` | Vi phạm nóng nặng nhất toàn tòa nhà | Tổng hợp từ `zone_temp` & `cool_sp` | K | `max(max(0, T_v - T_c)) / 5.0` | `[0.0, +5.0]` | Thiếu/NaN → lỗi | Có |
| 24 | `has_prev_action` | Cờ báo có hành động bước trước $a_{t-1}$ | Trạng thái vòng lặp | Nhị phân | `1.0` nếu có `prev_action`, ngược lại `0.0` | `{0.0, 1.0}` | `0.0` tại `t=0` | Có |

### 3.2. Plant Features (`shape = (12,)`, `float32`)

| # | Tên | Ý nghĩa | Nguồn obs / metadata | Đơn vị gốc | Chuẩn hóa áp dụng | Phạm vi điển hình | Xử lý thiếu / khởi tạo | Hợp lệ tại inference |
|---:|---|---|---|---|---|---|---|---|
| 0 | `hws_supply_temp_norm` | Nhiệt độ nước cấp thực tế | `hws_supply_water_temperature_sensor` | K | Denorm → `(T - 330.0) / 20.0` | `[-2.5, +1.5]` | Thiếu/NaN → lỗi | Có |
| 1 | `hws_supply_temp_sp_norm` | Setpoint nhiệt độ nước cấp | `hws_supply_water_temperature_setpoint` | K | Denorm → `(T_sp - 330.0) / 20.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 2 | `hws_supply_temp_err_norm` | Sai lệch nước cấp so với setpoint | HWS temp & setpoint | K | `(T - T_sp) / 10.0` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 3 | `hws_supply_temp_delta_1step` | Biến thiên nhiệt nước cấp 5 phút | Lịch sử HWS nhân quả | K | `(T_t - T_{t-1}) / 5.0` | `[-2.0, +2.0]` | `0.0` tại `t=0` | Có |
| 4 | `hws_supply_temp_ema_diff` | Độ lệch nhiệt nước so với EMA 1h | Lịch sử HWS nhân quả | K | `(T_t - EMA_1h) / 10.0` | `[-2.0, +2.0]` | `0.0` tại `t=0` | Có |
| 5 | `hws_dp_sensor_norm` | Áp suất chênh lệch bơm nước thực tế | `hws_differential_pressure_sensor` | bar/đơn vị gốc `[0,20]` | Denorm → `(dp - 10.0) / 10.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 6 | `hws_dp_setpoint_norm` | Setpoint áp suất chênh lệch bơm | `hws_differential_pressure_setpoint` (normalized `μ=10,σ=6`) | `[0, 20]` | Denorm qua `obs_norm` → `(dp_sp - 10.0) / 10.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 7 | `hws_heating_request_frac` | Tỷ lệ zone đang yêu cầu sưởi | `hws_heating_request_count / V` | Tỷ lệ | Chia `V` | `[0.0, 1.0+]` | Thiếu/NaN → lỗi | Có |
| 8 | `hws_run_status` | Trạng thái chạy hệ nước nóng | `hws_run_status` (normalized `μ=0.5,σ=0.5`) | Nhị phân | Denorm qua `obs_norm` | `{0.0, 1.0}` | Thiếu/NaN → lỗi | Có |
| 9 | `hws_prev_discrete_cmd` | Lệnh bật/tắt plant bước trước | `prev_action.plant_discrete` | Nhị phân | Giữ nguyên | `{0.0, 1.0}` | `0.0` khi `has_prev_action=0` | Có |
| 10 | `hws_prev_water_temp_cmd` | Lệnh nhiệt nước bước trước | `prev_action.plant_continuous[0]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |
| 11 | `hws_prev_dp_cmd` | Lệnh chênh áp bơm bước trước | `prev_action.plant_continuous[1]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |

### 3.3. AHU Features (`shape = (K, 22)`, `float32`)

| # | Tên | Ý nghĩa | Nguồn obs / metadata | Đơn vị gốc | Chuẩn hóa áp dụng | Phạm vi điển hình | Xử lý thiếu / khởi tạo | Hợp lệ tại inference |
|---:|---|---|---|---|---|---|---|---|
| 0 | `ahu_sup_temp_norm` | Nhiệt độ gió cấp thực tế | `ahs_{ahu}_supply_air_temperature_sensor` | K | Denorm → `(T - 295.0) / 10.0` | `[-3.0, +1.5]` | Thiếu/NaN → lỗi | Có |
| 1 | `ahu_sup_temp_sp_norm` | Setpoint nhiệt độ gió cấp | `ahs_{ahu}_supply_air_temperature_setpoint` | K | Denorm → `(T_sp - 295.0) / 10.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 2 | `ahu_sup_temp_err_norm` | Sai lệch gió cấp so với setpoint | AHU temp & setpoint | K | `(T - T_sp) / 5.0` | `[-5.0, +2.0]` | Thiếu/NaN → lỗi | Có |
| 3 | `ahu_sup_temp_delta_1step` | Biến thiên gió cấp 5 phút | Lịch sử AHU nhân quả | K | `(T_t - T_{t-1}) / 5.0` | `[-2.0, +2.0]` | `0.0` tại `t=0` | Có |
| 4 | `ahu_sup_temp_vs_oat_norm` | Chênh lệch gió cấp – OAT | `T_sup - OAT` | K | `(T_sup - OAT) / 20.0` | `[-1.5, +3.0]` | Thiếu/NaN → lỗi | Có |
| 5 | `ahu_static_p_norm` | Áp suất tĩnh ống gió thực tế | `ahs_{ahu}_supply_air_static_pressure_sensor` | Pa | Denorm → `(P - 1000.0) / 1000.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 6 | `ahu_static_p_sp_norm` | Setpoint áp suất tĩnh | `ahs_{ahu}_supply_air_static_pressure_setpoint` | Pa | Denorm → `(P_sp - 1000.0) / 1000.0` | `[-1.0, +1.0]` | Thiếu/NaN → lỗi | Có |
| 7 | `ahu_recirc_frac` | Tỷ lệ tuần hoàn gió hồi | `ahs_{ahu}_recirculation_percentage_command` | Tỷ lệ | Denorm | `[0.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 8 | `ahu_airflow_per_zone` | Lưu lượng gió chuẩn hóa theo công suất VAV | `supply_air_flowrate_sensor / (2.0·V_k)` | m³/s | Chia `2.0 * V_k` | `[0.0, 1.0+]` | Thiếu/NaN → lỗi | Có |
| 9 | `ahu_oa_flow_frac` | Tỷ lệ gió tươi thực tế | `oa_flow / max(supply_flow, 1e-3)` | Tỷ lệ | `clip(..., 0, 1)` (`0` khi quạt tắt) | `[0.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 10 | `ahu_supply_fan_speed` | Tốc độ quạt cấp | `ahs_{ahu}_supply_fan_speed_percentage_command` | Tỷ lệ | Denorm | `[0.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 11 | `ahu_run_status` | Trạng thái chạy AHU | `ahs_{ahu}_supervisor_run_command` | Nhị phân | Denorm | `{0.0, 1.0}` | Thiếu/NaN → lỗi | Có |
| 12 | `ahu_cooling_request_frac` | Tỷ lệ zone thuộc AHU yêu cầu làm lạnh | `cooling_request_count / V_k` | Tỷ lệ | Chia `V_k` | `[0.0, 1.0+]` | Thiếu/NaN → lỗi | Có |
| 13 | `ahu_zone_share_frac` | Tỷ trọng số zone của AHU trong tòa nhà | `V_k / V` từ `ahu_zone_assignments` | Tỷ lệ | `V_k / V` | `(0.0, 1.0]` | Luôn xác định | Có |
| 14 | `ahu_served_mean_temp_err` | Lệch nhiệt TB của các zone thuộc AHU | Tổng hợp trên $\mathcal{Z}_k$ | K | `mean((T_v - T_mid_v) / 5.0)` | `[-3.0, +3.0]` | `0.0` nếu $V_k=0$ | Có |
| 15 | `ahu_served_min_cold_margin` | Biên độ lạnh chặt nhất trong $\mathcal{Z}_k$ | Tổng hợp trên $\mathcal{Z}_k$ | K | `min((T_v - T_h_v) / 5.0)` | `[-3.0, +3.0]` | `0.0` nếu $V_k=0$ | Có |
| 16 | `ahu_served_min_hot_margin` | Biên độ nóng chặt nhất trong $\mathcal{Z}_k$ | Tổng hợp trên $\mathcal{Z}_k$ | K | `min((T_c_v - T_v) / 5.0)` | `[-3.0, +3.0]` | `0.0` nếu $V_k=0$ | Có |
| 17 | `ahu_served_mean_reheat` | Độ mở van reheat TB trong $\mathcal{Z}_k$ | Tổng hợp trên $\mathcal{Z}_k$ | Tỷ lệ | `mean(reheat_v)` | `[0.0, 1.0]` | `0.0` nếu $V_k=0$ | Có |
| 18 | `ahu_prev_discrete_cmd` | Lệnh bật/tắt AHU bước trước | `prev_action.ahu_discrete[k]` | Nhị phân | Giữ nguyên | `{0.0, 1.0}` | `0.0` khi `has_prev_action=0` | Có |
| 19 | `ahu_prev_temp_cmd` | Lệnh nhiệt gió cấp bước trước | `prev_action.ahu_continuous[k, 0]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |
| 20 | `ahu_prev_pressure_cmd` | Lệnh áp suất tĩnh bước trước | `prev_action.ahu_continuous[k, 1]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |
| 21 | `ahu_prev_recirc_cmd` | Lệnh tuần hoàn gió bước trước | `prev_action.ahu_continuous[k, 2]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |

### 3.4. Zone Features (`shape = (V, 20)`, `float32`)

| # | Tên | Ý nghĩa | Nguồn obs / metadata | Đơn vị gốc | Chuẩn hóa áp dụng | Phạm vi điển hình | Xử lý thiếu / khởi tạo | Hợp lệ tại inference |
|---:|---|---|---|---|---|---|---|---|
| 0 | `zone_temp_norm` | Nhiệt độ không khí phòng | `{vav}_zone_air_temperature_sensor` (norm `μ=295,σ=5`) | K | Denorm qua `obs_norm` → `(T - 295.0) / 5.0` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 1 | `zone_heat_sp_norm` | Giới hạn dưới dải comfort hiện hành | `{vav}_zone_air_heating_temperature_setpoint_sensor` | K | Denorm → `(T_h - 295.0) / 5.0` | `[-1.5, +0.5]` | Thiếu/NaN → lỗi | Có |
| 2 | `zone_cool_sp_norm` | Giới hạn trên dải comfort hiện hành | `{vav}_zone_air_cooling_temperature_setpoint_sensor` | K | Denorm → `(T_c - 295.0) / 5.0` | `[0.0, +1.5]` | Thiếu/NaN → lỗi | Có |
| 3 | `zone_temp_err_mid` | Độ lệch so với tâm dải comfort | `T_v - 0.5(T_h + T_c)` | K | Chia `5.0` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 4 | `zone_margin_to_heat` | Khoảng an toàn tới ngưỡng lạnh (`<0` = vi phạm) | `T_v - T_h` | K | Chia `5.0` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 5 | `zone_margin_to_cool` | Khoảng an toàn tới ngưỡng nóng (`<0` = vi phạm) | `T_c - T_v` | K | Chia `5.0` | `[-3.0, +3.0]` | Thiếu/NaN → lỗi | Có |
| 6 | `zone_temp_vs_oat` | Chênh lệch nhiệt phòng – ngoài trời | `T_v - OAT` | K | Chia `20.0` | `[-1.5, +3.5]` | Thiếu/NaN → lỗi | Có |
| 7 | `zone_temp_vs_ahu_sup` | Chênh lệch nhiệt phòng – gió cấp AHU phục vụ | `T_v - T_sup[ahu(v)]` | K | Chia `10.0` | `[-1.5, +3.0]` | Thiếu/NaN → lỗi | Có |
| 8 | `zone_temp_delta_1step` | Đạo hàm nhiệt độ 5 phút | Lịch sử zone nhân quả | K | `(T_t - T_{t-1}) / 2.0` | `[-1.5, +1.5]` | `0.0` khi `n < 2` | Có |
| 9 | `zone_temp_delta_15m` | Xu hướng nhiệt độ 15 phút | Lịch sử zone nhân quả | K | `(T_t - T_{t-3}) / 3.0` | `[-2.0, +2.0]` | `0.0` khi `n < 4` | Có |
| 10 | `zone_temp_delta_1h` | Xu hướng nhiệt độ 1 giờ | Lịch sử zone nhân quả | K | `(T_t - T_{t-12}) / 5.0` | `[-2.0, +2.0]` | `0.0` khi `n < 13` | Có |
| 11 | `zone_temp_ema_diff` | Độ lệch so với EMA 1h (`α=2/13`) | Lịch sử zone nhân quả | K | `(T_t - EMA_1h) / 3.0` | `[-2.0, +2.0]` | `0.0` tại `t=0` | Có |
| 12 | `zone_damper_pos` | Vị trí thực tế damper (sau sàn thông gió 10%) | `{vav}_supply_air_damper_percentage_command` (norm `μ=0.5,σ=0.5`) | Tỷ lệ | Denorm qua `obs_norm` | `[0.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 13 | `zone_reheat_pos` | Vị trí thực tế van sưởi reheat | `{vav}_reheat_valve_percentage_command` (norm `μ=0.5,σ=0.5`) | Tỷ lệ | Denorm qua `obs_norm` | `[0.0, 1.0]` | Thiếu/NaN → lỗi | Có |
| 14 | `zone_rel_area` | Diện tích tương đối `area_v / mean(area)` | `metadata["zone_map"]` | Tỷ lệ | `clip(..., 0.1, 5.0)` | `[0.1, 5.0]` | `1.0` nếu thiếu `zone_map` | Có |
| 15 | `zone_ext_exposure` | Tỷ số tường ngoài / diện tích sàn | `metadata["zone_map"]` | m²/m² | `clip(ext_area / area, 0, 5)` | `[0.0, 5.0]` | `0.0` nếu thiếu `zone_map` | Có |
| 16 | `zone_int_wall_ratio` | Tỷ số tường nội bộ / diện tích sàn | `metadata["zone_map"]` | m²/m² | `clip(int_area / area, 0, 5)` | `[0.0, 5.0]` | `0.0` nếu thiếu `zone_map` | Có |
| 17 | `zone_has_geometry` | Cờ báo hình học khớp `zone_map` | Từ đối sánh `zone_map` | Nhị phân | `{0.0, 1.0}` | `{0.0, 1.0}` | `0.0` nếu thiếu `zone_map` | Có |
| 18 | `zone_prev_damper_cmd` | Lệnh damper bước trước | `prev_action.zone_continuous[v, 0]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |
| 19 | `zone_prev_reheat_cmd` | Lệnh van reheat bước trước | `prev_action.zone_continuous[v, 1]` | Normalized | Giữ nguyên | `[-1.0, 1.0]` | `0.0` khi `has_prev_action=0` | Có |

---

## 4. Action Codec Contract (`ml_rl/envs/action_codec.py`)

### 4.1. StructuredAction

| Thành phần | Dtype | Shape | Cột / Ý nghĩa | Phạm vi hợp lệ |
|---|---|---|---|---|
| `ahu_discrete` | `int32` | `(K,)` | Bật/tắt từng AHU | `{0, 1}` |
| `plant_discrete` | `int` | scalar | Bật/tắt hệ nước nóng (HWS pump/boiler) | `{0, 1}` |
| `ahu_continuous` | `float32` | `(K, 3)` | `[0]: supply_air_temp`, `[1]: static_pressure`, `[2]: recirculation` | `[-1.0, 1.0]` |
| `plant_continuous` | `float32` | `(2,)` | `[0]: supply_water_temp`, `[1]: differential_pressure` | `[-1.0, 1.0]` |
| `zone_continuous` | `float32` | `(V, 2)` | `[0]: supply_air_damper`, `[1]: reheat_valve` | `[-1.0, 1.0]` |

### 4.2. Ánh xạ sang giao diện chính thức của Simulator

- `continuous_action`: `float32`, shape `(3K + 2 + 2V,)`, bounds `[-1.0, 1.0]`.
- `discrete_action`: `int32`, shape `(K + 1,)`, values `{0, 1}`.
- Mọi chỉ số được đọc hoàn toàn từ `building_meta_data`: `temp_indices`, `pressure_indices[:K]`, `recirculation_indices`, `water_indices[0]`, `pressure_indices[K]`, `zone_action_indices[VAV_N]`, và `ahu_discrete_indices`/`plant_discrete_index`.
- Kiểm tra **song ánh tuyệt đối (bijection)** khi khởi tạo: không trùng lặp, không bỏ sót bất kỳ actuator nào.
- **Quy tắc validation / projection tường minh:**
  - Mặc định (`clip_continuous=False`): từ chối mọi giá trị ngoài `[-1 - 1e-5, 1 + 1e-5]` (khớp `ACTION_TOLERANCE` của simulator), mọi `NaN`/`Inf`, và mọi giá trị rời rạc khác `{0, 1}`.
  - Khi `clip_continuous=True`: chỉ chiếu giá trị hữu hạn về `[-1.0, 1.0]`; vẫn từ chối `NaN`/`Inf` và giá trị rời rạc sai.
  - **Không** chèn heuristic vật lý và **không** tự ý ghi đè setpoint liên tục khi thiết bị đang tắt (đảm bảo `encode(decode(a)) == a` cả khi ON và OFF).

---

## 5. Environment Wrapper Contract (`ml_rl/envs/wrapper.py`)

- **Căn chỉnh timestep chuẩn MDP:**
  - `o_0, info_0 = env.reset()` (`has_prev_action = 0.0`).
  - `o_{t+1}, r_t, terminated, truncated, info_t = env.step(a_t)`:
    - `r_t` là reward chính thức không chỉnh sửa từ simulator.
    - `info_t["reward_decomposition"]` tách rõ `comfort_loss`, `energy_cost`, `carbon_cost` (tổng bằng `-r_t`).
    - `o_{t+1}` nhận chính `a_t` làm `prev_action` (không lệch bước).
- **Phân biệt `terminated` vs `truncated`:**
  - Điều khiển HVAC tòa nhà là bài toán tiếp diễn hữu hạn chân trời (không có trạng thái hấp thụ thất bại) → `terminated = False`.
  - Khi đạt giới hạn bước của simulator (`8640`) hoặc `max_steps` → `truncated = True` (cho phép RL value bootstrapping hợp lệ tại ranh giới thời gian).
- **Không tự động reset:** Wrapper trả nguyên `o_{t+1}` cuối cùng và chặn gọi `step()` tiếp cho đến khi caller chủ động gọi `reset()`.
- **Chẩn đoán khi thu thập:** `info_t["equipment_energy_audit"]` đọc công suất sưởi và làm lạnh cơ học từ reward telemetry chính thức sau bước điều khiển. Collector chỉ lưu tổng số bước hoạt động trong record; các giá trị này không thuộc observation, action hoặc feature của model.
- **Khóa bảo vệ `strict_final_ood`:** Từ chối mở kịch bản thuộc `strict_final_ood` nếu không truyền cờ tường minh `allow_strict_final_ood=True`.
