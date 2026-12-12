# TASK 17 / 18 — Experimental Protocol & Evaluation Gates (`EXPERIMENTAL_PROTOCOL.md`, Corrected for V22 SHE-MPC)

> **Trạng thái:** Đã cập nhật đồng bộ theo **Task 18.0 & Task 18.4**.
> **Nguyên tắc bất biến:** Không data leakage, khóa cứng `strict_final_ood`, đánh giá ghép cặp (`paired evaluation`) trên cùng simulator/seeds/prefix, chỉ khóa **duy nhất 1 cấu hình** trước khi chạm `fast_dev` và `validation_set`, không tuning sau holdout, báo cáo song song **official score** và **terminal-adjusted score**, và đo thực tế toàn bộ runtime (`mean/p95/max`) + `peak_rss_mib`.

---

## 1. Phân tầng đánh giá & Thứ tự Cổng kiểm chứng (Task 18.4)

| Giai đoạn | Tập dữ liệu / Phạm vi | Mục đích & Điều kiện chuyển tiếp | Quyền chỉnh sửa |
|---|---|---|---|
| **Gate P0 (Integrity & Parity)** | Unit tests + `v_13_physics` parity + `python -I` mock Kaggle | Khóa nguyên `v_13_physics`; chứng minh all-flags-off parity **`0.0`**; pass toàn bộ unit tests (kể cả sensitivity, feasibility, coast abort, observer delay, holiday/EOD, boiler start-of-step `T_w`); `0` invalid/NaN/fallback; `python -I` mock `SmartBuildingsInferenceServer` PASS. | Được sửa bug kỹ thuật |
| **Short Screen (Mechanism Check)** | Các cửa sổ mục tiêu thuộc `training_set` (ví dụ `b2/fairbanks_2`, `b1/denver_7`, `b1/fairbanks_1`, `b1/phoenix_5`) **có continuation không reset observer** | Chứng minh action thực sự thay đổi so với V13, cơ chế tiết kiệm hoạt động thật và không bị rebound xóa sạch trong đoạn continuation (duy trì đúng trạng thái observer/RLS nhân quả của mỗi nhánh!). | Được sửa/tinh chỉnh cơ chế trong `training_set` |
| **Stage 1A (720-step Ablations)** | 6 kịch bản `training_set` × 720 bước (`Sun 06:00 -> Tue 18:00`) | Chạy độc lập **`H1-only` (`A1`)** và **`H2-only` (`A2`, `she_pooled_id = 0`)** trước; chỉ xem xét ghép `H1+H2` (`A3`) và thành phần tùy chọn Task 18.3 (`she_pooled_id`, `she_antiphase`) khi có bằng chứng audit rõ ràng. | Nơi duy nhất chọn cấu hình trên `training_set` |
| **Stage 1B (1.152-step Multi-Day)** | 3 kịch bản `training_set` × 1.152 bước (đa tòa nhà `b1/b2/b5`, nhiều chu kỳ ngày–đêm) | Xác nhận lợi ích duy trì ổn định qua nhiều ngày, không trôi slab, không phụ thuộc điều kiện biên đầu/cuối. | Khóa **duy nhất 1 cấu hình** trước Stage 2 |
| **Gate P2 (`fast_dev` 4×2.016)** | `b8/fairbanks_8`, `b8/phoenix_4`, `b7/singapore_6`, `b7/atlanta_8` | Xác nhận 1 lần duy nhất trên cấu hình đã khóa (tòa nhà nhỏ chưa thấy $V = 30, 36$). | **CẤM TUNING SAU KHI XEM KẾT QUẢ** |
| **Gate P3 (`validation_set` ngoài `fast_dev`)** | Các kịch bản độc lập thuộc `validation_set` ngoài `fast_dev` (`b7, b8`) | Xác nhận độc lập cuối cùng trước khi đóng gói `submissions/physics/adaptive_empc/v_22_physics.py` và cập nhật `submissions/registry.json`. | **CẤM TUNING SAU KHI XEM KẾT QUẢ** |
| **KHÓA VĨNH VIỄN** | `strict_final_ood` | Không sử dụng dưới bất kỳ hình thức nào. | **CẤM TRUY CẬP** |

- **Thiết lập simulator thống nhất:** `workers = 1`, `random_seed = 42`, `occupancy_seed = 17321`, giữ nguyên simulator, hàm thưởng và `score_leaderboard.py`.

---

## 2. Danh sách Kịch bản Stage 1 (`training_set`, đã đối chiếu số lượng zone chính xác)

### 2.1 Tập 1A (6 kịch bản × 720 bước)
Số liệu hình học đã kiểm chứng trực tiếp từ `FiniteDifferenceSolver` và `zone_map.npy` (lưu trong `ml_rl/eval/evidence/task17_physics_audit_archive.json`):

| # | Kịch bản (`training_set`) | Quy mô thực (`K` AHU, `V` Zone, `Core/Perim`, Diện tích) | Khí hậu & Vai trò kiểm chứng |
|---|---|---|---|
| 1 | `building_train_2/fairbanks_2` | `9 AHU, 85 zones (40 core / 45 perim), 9.232,4 m²` | Lạnh sâu, tỷ trọng lõi cao (`47,1%` diện tích) + sáng Thứ Hai lạnh sâu (`H1 + H2`) |
| 2 | `building_train_1/fairbanks_1` | `4 AHU, 39 zones (5 core / 34 perim), 5.668,3 m²` | Lạnh sâu, tòa nhà nhỏ hơn (`12,8%` diện tích lõi, $\lambda_c$ dốc hơn `2,18×`) |
| 3 | `building_train_1/denver_7` | `4 AHU, 39 zones (5 core / 34 perim), 5.668,3 m²` | Chuyển mùa lạnh–mát (`H1` duty-cycle + phân tách làm lạnh lõi hữu ích vs làm lạnh thừa) |
| 4 | `building_train_1/atlanta_2` | `4 AHU, 39 zones (5 core / 34 perim), 5.668,3 m²` | Chuyển mùa ẩm–mát (`H1` kiểm tra không phản tác dụng) |
| 5 | `building_train_1/phoenix_5` | `4 AHU, 39 zones (5 core / 34 perim), 5.668,3 m²` | Nóng khô cực đoan (guardrail hồi quy) |
| 6 | `building_train_1/singapore_8` | `4 AHU, 39 zones (5 core / 34 perim), 5.668,3 m²` | Nóng ẩm quanh năm (guardrail hồi quy) |

### 2.2 Tập 1B (3 kịch bản × 1.152 bước = 4 ngày)
- `building_train_2/fairbanks_2` (`9 AHU, 85 zones`)
- `building_train_1/denver_7` (`4 AHU, 39 zones`)
- `building_train_5/denver_3` (`6 AHU, 69 zones`) hoặc `building_train_4/fairbanks_4` (`6 AHU, 54 zones`) — mở rộng sang tòa nhà training thứ 3 với nhiều chu kỳ ngày–đêm hoàn chỉnh.

---

## 3. Ma trận Ablation Study

| Mã | `she_h1` | `she_h2` | `she_antiphase` | `she_pooled_id` | Thứ tự & Điều kiện chạy |
|---|---:|---:|---:|---:|---|
| **`A0`** | `0` | `0` | `0` | `0` | **Bắt buộc (Gate P0):** Chứng minh parity `0.0` với frozen `v_13_physics`. |
| **`A1`** | `1` | `0` | `0` | `0` | **Ưu tiên #1 (Task 18.1):** H1 độc lập, chưa bật anti-phase hay pooled ID. |
| **`A2`** | `0` | `1` | `0` | `0` | **Ưu tiên #2 (Task 18.2):** H2 độc lập với `she_pooled_id = 0`, kiểm tra cả `06:00` và `>= 2h` sau `06:00`. |
| **`A3`** | `1` | `1` | `0` | `0` | Chỉ chạy nếu ít nhất một trong `A1/A2` khả quan và cần đánh giá tương tác H1+H2. |
| **`A4` (Tùy chọn)** | `1` | `0/1` | `1` | `0` | **Task 18.3:** Chỉ chạy nếu `A1` có lợi ích VÀ audit chứng minh simultaneous pulses tăng đáng kể chi phí plant chung. |
| **`A5` (Tùy chọn)** | `0/1` | `1` | `0/1` | `1` | **Task 18.3:** Chỉ chạy nếu `A2` có sai số reachability thực sự do thiếu nhận dạng tham số. |

---

## 4. Chỉ số báo cáo & Quy chuẩn Terminal Adjustment

Mỗi lần chạy bắt buộc báo cáo đầy đủ (tuyệt đối không thay thế official score bằng terminal-adjusted score):
1. **Official Score (chính thức):** `score`, `C`, `E`, `G` ghép cặp với `v_13_physics`, báo cáo **cả tỷ lệ giảm của mean loss lẫn tỷ lệ giảm từng kịch bản riêng biệt**.
2. **Terminal-Adjusted Score (bổ trợ chống rút nhiệt cuối kỳ):** Tính từ năng lượng nhiệt chênh lệch thực tế của lưới không khí + thermal mass + bồn boiler cuối episode (`FiniteDifferenceSolver` & `HotWaterSystem`, chỉ đọc tại observer chấm điểm ngoại tuyến) quy đổi theo chi phí biên cuối kỳ. Báo cáo **song song** với official score.
3. **Chỉ số cơ chế:** Số bước đổi action so với V13 (`changed_action_steps`), `ahu_on_pct`, `ahu_switches`, công tơ `fan_kwh / chiller_el_kwh / pump_kwh / boiler_gas_kwh`, comfort tại `06:00` và 2 giờ sau `06:00` (`06:00–08:00`).
4. **Chỉ số vận hành thực đo (KHÔNG dùng dự toán):** `invalid_action_count`, `nan_inf_count`, `unexpected_fallback_count`, `inference_ms_mean`, `inference_ms_p95`, `inference_ms_max`, `peak_rss_mib`, `wall_clock_s`.

---

## 5. Tiêu chí nghiệm thu cứng & Điều kiện dừng sớm

### 5.1 Tiêu chí PASS để đi tiếp từng Gate
- **Gate P0:** `A0` sai khác `0.0` với `v_13_physics`; `100%` unit tests PASS; `0` invalid/NaN/fallback; `python -I` mock Kaggle server PASS.
- **Stage 1 (Training Screening — 1A + 1B):**
  1. **Giảm mean loss ghép cặp $\ge 1{,}0\%$ trên training**, giữ vững $\ge 1{,}0\%$ ở **cả official score lẫn terminal-adjusted score**.
  2. **Ít nhất 2 khí hậu khác nhau** cùng cải thiện thực sự.
  3. **Không có regression đáng kể ở BẤT KỲ kịch bản nào** (không chỉ 2 khí hậu nóng!): mọi kịch bản không được xấu hơn $\max(10^{-8},\; 0{,}002 \cdot \text{loss}_{\text{V13}})$ (tối đa `+0,2%` ở ca bất lợi nhất, và `<= +0,1%` ở khí hậu nóng).
  4. **Hiệu năng thực đo:** `inference_ms_mean <= 25 ms/step`, `peak_rss_mib <= 900 MiB`, `workers = 1`, `0` invalid/NaN/fallback.
- **Gate P2 (`fast_dev` 4×2.016) & Gate P3 (`validation_set` ngoài `fast_dev`):**
  1. Cấu hình khóa cứng duy nhất từ Stage 1 phải **giảm mean official score** trên cả `fast_dev` lẫn `validation_set` độc lập so với `v_13_physics`.
  2. Không xuất hiện hồi quy đáng kể ở bất kỳ kịch bản holdout nào (đặc biệt trên tòa nhà nhỏ `b7`/`b8`).
  3. Chỉ khi vượt **P0 + Stage 1 + P2 + P3** mới đóng gói `submissions/physics/adaptive_empc/v_22_physics.py` và cập nhật `submissions/registry.json`.

### 5.2 Điều kiện dừng sớm (Early Stopping)
1. **Dừng sớm từng trụ cột:** Nếu `A1` (H1-only) hoặc `A2` (H2-only) không tạo được cải thiện dương thuyết phục ở Short Screen (có continuation không reset observer) hoặc gây hồi quy đáng kể trên Stage 1A → **dừng ngay trụ cột đó** và ghi nhận evidence trung thực, không rơi vào vòng lặp grid-search ngưỡng.
2. **Dừng sớm toàn Task 18:** Nếu không có cấu hình nào đạt $\ge 1{,}0\%$ mean loss reduction trên training (cả official lẫn terminal-adjusted) hoặc không qua được P2/P3 → **giữ nguyên `v_13_physics` (`Kaggle Public 0.00941`)**, lưu đầy đủ evidence, cập nhật `HANDOFF.md`, `PROGRESS.md`, `DECISIONS.md` và `reports/PHYSICS_TECHNICAL_REPORT.md`, và kết thúc Task 18 sạch sẽ.
