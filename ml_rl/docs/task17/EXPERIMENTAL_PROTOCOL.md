# TASK 17 — Experimental Protocol & Acceptance Gates (`EXPERIMENTAL_PROTOCOL.md`)

> **Trạng thái:** **DESIGN ONLY (Chưa chạy thí nghiệm trong Task 17).**
> **Nguyên tắc tối cao:** Không data leakage, khóa cứng `strict_final_ood`, đánh giá ghép cặp (`paired evaluation`) trên cùng simulator/seeds/prefix, chỉ khóa **duy nhất 1 cấu hình** trước khi chạm bất kỳ tập holdout nào (`fast_dev` và `validation_set`), và đặt sẵn điều kiện dừng sớm rõ ràng để tránh vòng lặp tuning vô ích.

---

## 1. Quản trị dữ liệu & Phân tầng đánh giá chống Data Leakage

Tuân thủ tuyệt đối `ml_rl/configs/splits.yaml` và `AGENTS.md`:

| Tầng đánh giá | Tập dữ liệu | Mục đích hợp lệ | Quyền chỉnh sửa / Tuning |
|---|---|---|---|
| **Stage 0** | Synthetic unit layouts + mock Kaggle server | Kiểm tra parity `0.0`, bất biến toán học, biên an toàn, `python -I` packaging | Cho phép sửa bug mã nguồn |
| **Stage 1 (Phát triển & Ablation)** | `training_set` (`b1, b2, b4, b5`) | Đo từng trụ cột (H1, H2, Anti-Phase, Pooled ID), sàng lọc cấu hình, kiểm chứng tồn kho nhiệt | **Nơi DUY NHẤT được phép tinh chỉnh thuật toán/cấu hình** |
| **Stage 2 (Xác nhận 1 lần)** | `fast_dev` (`4 × 2.016`: `b8/fb8`, `b8/phx4`, `b7/sg6`, `b7/atl8`) | Xác nhận khả năng tổng quát hóa ngoài mẫu (tòa nhà nhỏ chưa thấy $V=30/36$) | **KHÓA CỨNG 1 CẤU HÌNH. Tuyệt đối KHÔNG tune lại sau khi xem kết quả!** |
| **Stage 3 (Xác nhận độc lập)** | `validation_set` ngoài `fast_dev` (tối đa `6 × 2.016` trên `b7, b8`) | Kiểm chứng độc lập trước khi quyết định có thay `v_13_physics` để nộp Kaggle hay không | **KHÓA CỨNG 1 CẤU HÌNH. Chỉ đọc 1 lần để ra quyết định GO/NO-GO.** |
| **KHÓA VĨNH VIỄN** | `strict_final_ood` | Không sử dụng trong bất kỳ bước nào của Task 17–18 | **CẤM TRUY CẬP TUYỆT ĐỐI** |

- **Thiết lập simulator thống nhất cho mọi Stage:** `workers = 1`, `random_seed = 42`, `occupancy_seed = 17321`, giữ nguyên 100% lõi simulator, hàm thưởng chính thức (`0.6 Comfort + 0.2 Energy + 0.2 Carbon`) và `score_leaderboard.py`.
- **Đối chứng bắt buộc:** Mọi kịch bản đều chạy **ghép cặp (paired)** với `v_13_physics.py` nguyên bản (`source_sha256` đã khóa trong `submissions/registry.json`) trên cùng runner, cùng `simulator_fingerprint` và cùng seeds.

---

## 2. Thiết kế Ma trận Ablation Study (Stage 1 — `training_set`)

### 2.1 Danh sách kịch bản sàng lọc Stage 1 (đã chốt trước khi chạy)

**Tập 1A — Sàng lọc đa khí hậu 6 kịch bản × 720 bước (`2.5` ngày, bao gồm cả Chủ nhật nghỉ + sáng Thứ Hai cold-start + Thứ Ba vận hành chuẩn):**

| # | Kịch bản (`training_set`) | Quy mô ($K$ AHU, $V$ Zone, Core/Perim) | Chế độ vật lý kiểm tra | Cơ chế mục tiêu |
|---|---|---|---|---|
| 1 | `building_train_2/fairbanks_2` | `9 AHU, 85 zones (40c / 45p)` | Lạnh sâu + nhiều lõi ấm + sụp `room_26` sáng Thứ Hai | **H1 (Duty-Cycle) + H2 (Reachability Preheat) + Anti-Phase** |
| 2 | `building_train_1/fairbanks_1` | `4 AHU, 39 zones (13c / 26p)` | Lạnh sâu, tòa nhà nhỏ hơn ($\lambda_c$ dốc hơn $2.18\times$) | **H1 + H2 + Kiểm tra ổn định theo $V$** |
| 3 | `building_train_1/denver_7` | `4 AHU, 39 zones (13c / 26p)` | Chuyển mùa lạnh–mát (`137.6%` gió lạnh thừa ở V13) | **H1 (Chuyển mùa duty-cycle 17%–33%)** |
| 4 | `building_train_1/atlanta_2` | `4 AHU, 39 zones (13c / 26p)` | Chuyển mùa ẩm–mát | **H1 (Kiểm tra không phản tác dụng ở chuyển mùa ẩm)** |
| 5 | `building_train_1/phoenix_5` | `4 AHU, 39 zones (13c / 26p)` | Nóng khô cực đoan (guardrail đối chứng) | **Guardrail: 0% hồi quy khí hậu nóng** |
| 6 | `building_train_1/singapore_8` | `4 AHU, 39 zones (13c / 26p)` | Nóng ẩm quanh năm (guardrail đối chứng) | **Guardrail: 0% hồi quy khí hậu nóng ẩm** |

**Tập 1B — Kiểm chứng dài ngày (`1.152` bước = 4 ngày) trên 2 kịch bản nhạy nhất (`b2/fairbanks_2` và `b1/denver_7`) + 1 tòa nhà training khác (`b5/denver_3`, `6 AHU, 69 zones`):**
- Chỉ mở Tập 1B **sau khi** Tập 1A vượt cổng cải thiện; dùng để xác minh lợi ích duy trì qua nhiều chu kỳ ngày–đêm, không bị trôi slab dài hạn và không đến từ rút tồn kho nhiệt cuối kỳ.

### 2.2 Các cấu hình Ablation bắt buộc (tách biệt từng trụ cột)

| Mã Ablation | `she_duty_cycle` | `she_antiphase` | `she_reach_preheat` | `she_pooled_fd_id` | Mục tiêu kiểm chứng |
|---|---:|---:|---:|---:|---|
| **`A0` (Parity Check)** | `0` | `0` | `0` | `0` | Chứng minh sai khác hành động & điểm số = **`0.0`** so với frozen `v_13_physics.py`. |
| **`A1` (Pillar 1 Only)** | `1` | `0` | `0` | `0` | Cô lập hoàn toàn lợi ích của **H1 (Switched AHU ON/OFF Duty-Cycling)**. |
| **`A2` (Pillar 2 Only)** | `0` | `0` | `1` | `1` | Cô lập hoàn toàn lợi ích của **H2 (3R3C Forward-Reachability Preheat + Pooled Free-Drift ID)**. |
| **`A2b` (H2 without Pooled ID)** | `0` | `0` | `1` | `0` | Kiểm chứng riêng đóng góp của Pooled Free-Drift ID $(\alpha_U, \alpha_C)$ đối với H2 (giữ lại chỉ khi thực sự cải thiện `A2b → A2`). |
| **`A3` (Combined `SHE-MPC`)** | `1` | `0` | `1` | `1*` | Kiểm chứng tính cộng hưởng giữa H1 + H2 (`*`: bật `she_pooled_fd_id` theo kết quả `A2 vs A2b`). |
| **`A4` (Full `SHE-MPC` + Anti-Phase)** | `1` | `1` | `1` | `1*` | Cô lập đóng góp của **Anti-Phase Multi-AHU Staggering** trên tòa nhà nhiều AHU (`b2` 9 AHU, `b5` 6 AHU). |

> **Quy tắc chọn cấu hình cuối cùng sau Stage 1:** Chỉ giữ lại những trụ cột thực sự mang lại cải thiện ròng rõ ràng và ổn định (ví dụ nếu chỉ H1 đạt cổng mà H2 trung tính/yếu, hoặc ngược lại, thì khóa đúng cấu hình tốt nhất đã chứng minh, không ghép thêm thành phần không có ích).

---

## 3. Các chỉ số đo bắt buộc & Kiểm định Tồn kho nhiệt cuối kỳ (Chống lợi ích giả)

Mỗi episode trong Stage 1–3 bắt buộc ghi nhận đầy đủ:
1. **Điểm chính thức & Phân rã:** `score`, `comfort_loss (C)`, `energy_cost (E)`, `carbon_cost (G)` (chính xác từng bước từ simulator).
2. **Phân rã công tơ thiết bị:** `fan_kwh`, `chiller_kwh`, `pump_kwh`, `boiler_gas_kwh`, tổng lưu lượng gió tươi tích lũy $\sum F_{\text{oa}}$, tỷ lệ bước AHU ON (`ahu_duty_cycle`), tỷ lệ bước chuyển trạng thái ON/OFF.
3. **Chẩn đoán Comfort & Sáng Thứ Hai:** `max_cold_violation_K`, `max_hot_violation_K`, `occupied_violation_rate`, riêng comfort loss trong khung `06:00–08:00` sáng Thứ Hai (`monday_morning_comfort_loss`).
4. **Kiểm định Tồn kho nhiệt cuối kỳ (Thermal-Stock Parity Check — kế thừa kỷ luật Task 9/10/15):**
   Đọc trực tiếp trạng thái lưới nhiệt cuối kỳ của simulator (chỉ dùng trong observer chấm điểm ngoại tuyến, tuyệt đối không cấp cho policy) để tính chênh lệch năng lượng nhiệt tích trữ ròng giữa nhánh thử (`cand`) và nhánh đối chứng (`V13`):
   $$\Delta E_{\text{stock}} = \sum_{i \in \text{air}} C_{i}^{\text{sim}} \big(T_i^{\text{cand}}(T) - T_i^{\text{V13}}(T)\big) + \sum_{j \in \text{mass}} C_{j}^{\text{sim}} \big(T_j^{\text{cand}}(T) - T_j^{\text{V13}}(T)\big) + C_w \big(T_w^{\text{cand}}(T) - T_w^{\text{V13}}(T)\big)$$
   Quy đổi $\Delta E_{\text{stock}}$ theo giá năng lượng biên tại cuối episode để tính **`thermal_stock_adjusted_score`**. Một cải thiện chỉ được coi là **thật** khi thắng ở **cả điểm chính thức lẫn điểm sau điều chỉnh tồn kho nhiệt**!
5. **Hiệu năng & An toàn vận hành:** `invalid_action_count`, `fallback_count`, `inference_ms_mean`, `inference_ms_p95`, `inference_ms_max`, `peak_rss_mib`, `wall_clock_s`.

---

## 4. Tiêu chí nghiệm thu định lượng (Promotion Gates P0–P4)

| Cổng | Giai đoạn | Tiêu chí PASS bắt buộc (Đạt TẤT CẢ mới được đi tiếp) |
|---|---|---|
| **Gate P0 (Integrity & Packaging)** | Stage 0 | 1. `A0` khớp tuyệt đối `0.0` diff với `v_13_physics.py`.<br>2. Toàn bộ unit tests cũ (`48` tools + `ml_rl` physics tests) và `test_v14_she_mpc.py` đạt `100% PASS`.<br>3. `0` invalid actions, `0` NaN/Inf, `0` fallback.<br>4. Pass kiểm thử độc lập `python -I` với mock `SmartBuildingsInferenceServer` (không `ml_rl/`, không SciPy/PyTorch).<br>5. Mean inference `<= 25 ms/step`, Peak RSS `<= 900 MiB` trên tòa nhà 85 zone. |
| **Gate P1 (Training Screening)** | Stage 1A + 1B (`training_set`) | 1. **Giảm điểm chính thức trung bình ghép cặp $\ge 1.0\%$** so với `v_13_physics` trên Tập 1A (và giữ mức giảm $\ge 1.0\%$ sau `thermal_stock_adjusted_score`).<br>2. **Ít nhất 2 khí hậu khác nhau** (ví dụ lạnh + chuyển mùa) cùng cải thiện thực sự.<br>3. **Guardrail khí hậu nóng (`phoenix_5`, `singapore_8`):** Không xấu hơn `v_13_physics` quá $\max(10^{-8},\; 0.001 \cdot \text{loss}_{\text{V13}})$ (tức hồi quy tối đa `< 0.1%`).<br>4. **Tập 1B (`1.152` bước):** Duy trì mức cải thiện dương ổn định qua 4 ngày, không trôi slab hay sụp comfort về sau. |
| **Gate P2 (Fast Dev Out-of-Sample)** | Stage 2 (`fast_dev` 4×2.016, 1 cấu hình khóa cứng) | 1. **Giảm mean score Fast Dev 4×2.016 rõ rệt** so với `v_13_physics` (`0.00786257`), mục tiêu $\ge 0.5\%–1.0\%$ (nhắc lại: Fast Dev chỉ gồm tòa nhà nhỏ `b7/b8` 30–36 zone với 2/4 ca là khí hậu nóng `phoenix_4`, `singapore_6`, nên mức giảm phần trăm trung bình toàn Fast Dev sẽ thấp hơn mức giảm trên `b2/fairbanks_2` 85 zone!).<br>2. **Không kịch bản nào** trong 4 ca Fast Dev xấu hơn quá $\max(10^{-8},\; 0.001 \cdot \text{loss}_{\text{V13}})$ (ngăn lặp lại lỗi `v_12_physics` Task 6).<br>3. `0` invalid actions, `0` fallback, mean inference `<= 25 ms/step`. |
| **Gate P3 (Disjoint Validation)** | Stage 3 (`validation_set` ngoài `fast_dev`, tối đa 6×2.016) | 1. **Giảm mean score** trên tập validation độc lập so với `v_13_physics` (ngăn lặp lại lỗi Task 8 `v14_oat` thắng Fast Dev nhưng thua `fairbanks_7`).<br>2. Tỷ lệ thắng theo kịch bản không xuất hiện hồi quy nghiêm trọng trên bất kỳ khí hậu nào (mọi ca xấu nhất vẫn nằm trong ngưỡng `<= +0.2%`). |
| **Gate P4 (Kaggle Candidate Promotion)** | Đăng ký & Bàn giao | Chỉ khi đạt **P0 + P1 + P2 + P3**: đóng gói chính thức `submissions/physics/adaptive_empc/v_14_physics.py`, cập nhật `submissions/registry.json`, lưu đầy đủ evidence JSON, commit + push lên `origin/ML_RL`, và đề xuất người dùng submit Kaggle vượt `0.00941`. |

---

## 5. Điều kiện dừng sớm bắt buộc (Early-Stopping Rules)

Để bảo vệ thời gian và không lặp lại các chu kỳ tuning kéo dài như Tasks 8–16, áp dụng 4 quy tắc dừng cứng:

1. **Dừng sớm Pillar 1 (`A1`):** Nếu trên cặp mục tiêu mạnh nhất (`b2/fairbanks_2` + `b1/denver_7`, 720 bước), `A1` giảm loss thực (sau điều chỉnh tồn kho nhiệt) **dưới `1.5%`** HOẶC làm tăng comfort loss trên `b1/fairbanks_1` vượt quá phần tiết kiệm `E+G` → **DỪNG và loại Pillar 1** sau tối đa 1 lần kiểm tra nguyên nhân gốc rễ (không grid-search tinh chỉnh hàng loạt ngưỡng).
2. **Dừng sớm Pillar 2 (`A2`):** Nếu trên `b2/fairbanks_2` (720 bước), `A2` không loại bỏ được sự cố sụp nhiệt sáng Thứ Hai (`room_26`) hoặc giảm net score `C+E+G` **dưới `1.0%`** (hoặc làm tăng gas preheat vượt quá phần comfort cứu được trên `b1/fairbanks_1`) → **DỪNG và loại Pillar 2**.
3. **Dừng sớm trước Holdout (Cổng Stage 1):** Nếu cấu hình tốt nhất trong `{A1, A2, A3, A4}` sau kiểm định Tập 1A + 1B đạt mức cải thiện trung bình ghép cặp **dưới `1.0%`** (hoặc gây hồi quy khí hậu nóng vượt ngưỡng) → **KẾT THÚC TASK 18 NGAY TẠI STAGE 1**, không mở `fast_dev` hay `validation_set`, không đăng ký `v_14_physics`, giữ nguyên `v_13_physics` (`0.00941`) làm bản nộp cuối cùng và lưu toàn bộ kết quả vào Technical Report.
4. **Dừng sớm tại Holdout (Zero-Tuning Rule):** Nếu cấu hình đã khóa đạt Stage 1 nhưng **FAIL Gate P2 (`fast_dev`) hoặc FAIL Gate P3 (`validation_set`)** → **DỪNG NGAY**, tuyệt đối không quay lại sửa tham số để chạy lại trên `fast_dev`/`validation_set` (tránh overfitting holdout). Lưu kết quả ở trạng thái `Experimental / NOT_RECOMMENDED_OVER_V13` tương tự `v_12_physics` (Task 6).

---

## 6. Thứ tự thực thi dự kiến nếu Task 18 được phê duyệt

1. **Bước 1 (Thiết kế & Unit Tests — ~15–20 phút):** Triển khai bản thử `v_14_she_mpc` với 4 cờ ablation, viết `test_v14_she_mpc.py`, xác nhận **Gate P0** (`0.0` parity với V13 + mọi test PASS).
2. **Bước 2 (Stage 1A Ablation — ~45–60 phút máy, có checkpoint/resume):** Chạy `A1` và `A2` trước trên 2 ca mục tiêu (`b2/fairbanks_2`, `b1/denver_7`) để kiểm tra sớm điều kiện dừng; nếu đạt tín hiệu `>= 1.5%`, mở rộng đủ 6 ca Tập 1A + `A3`/`A4` và 3 ca dài ngày Tập 1B.
3. **Bước 3 (Khóa cấu hình & Gate P2 Fast Dev — ~35 phút):** Nếu vượt Gate P1, khóa 1 cấu hình duy nhất và chạy ghép cặp 4×2.016 trên `fast_dev`.
4. **Bước 4 (Gate P3 Validation & Đóng gói Kaggle — ~50 phút):** Nếu vượt Gate P2, chạy xác nhận trên tập `validation_set` độc lập; nếu đạt Gate P3, đóng gói chính thức `submissions/physics/adaptive_empc/v_14_physics.py`, chạy `python -I` mock server, commit + push và bàn giao đường dẫn nộp Kaggle.
