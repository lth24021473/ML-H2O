# Nhật ký các quyết định kỹ thuật (`ml_rl/`)

Tài liệu ghi lại các quyết định kiến trúc/khoa học cốt lõi và nguyên nhân gốc rễ, nhằm đảm bảo mọi AI Coding Agent tiếp quản không vô tình đảo ngược quyết định đúng hoặc lặp lại sai lầm đã xử lý.

---

## D-01: Tách hoàn toàn hướng ML/RL (`ml_rl/`) khỏi pipeline `ml/` cũ và nhánh Physics
- **Quyết định:** Mọi mã nguồn ML/RL độc lập đặt trong `ml_rl/`, giữ nguyên `ml/` cũ (của V8/V10) và không phụ thuộc phát triển mới của nhánh Physics.
- **Lý do:** Nhóm làm việc song song 2 hướng độc lập trước khi ghép Hybrid. Fast Dev 4×2016 cho thấy `v_10` trùng khít `v_9` đến từng bit (0.0000% cải thiện) do cấu hình mặc định tắt Residual/Value ML, nên hướng ML/RL cần xây dựng lại bài bản từ biểu diễn bất biến kích thước đến BC/Offline RL.

## D-02: Cấm dùng `v_8`, `v_10` và `ml/artifacts/*` làm teacher/dữ liệu cho ML/RL
- **Quyết định:** Chỉ cho phép 3 pure-physics frozen teachers (`v_9`, `v_7`, `pid_water`) trong `ml_rl/data/collector.py`; từ chối thẳng `v_8`, `v_10`, `v10_*`, `v8_ml`.
- **Lý do:** Audit `ml/collect_data.py` chứng minh `oat_dataset.npz` (trọng số OAT Ridge nhúng trong `v_8`/`v_10`) chỉ loại trừ `b7/b8` và **đã fit trên cả các dải thời tiết thuộc `dev_ood` và `strict_final_ood`** của 5 trạm thi đấu. Dùng `v_9`/`v_7` (0 tham số học) đảm bảo zero data leakage.

## D-03: Phân chia 6 tầng dữ liệu & khóa cứng `strict_final_ood` theo cả tên lẫn nội dung
- **Quyết định:** `training_set` (20 kịch bản `b1,b2,b4,b5`; dự trữ procedural `1000..1999`), `validation_set` (10 kịch bản `b7,b8`), `fast_dev` (tập con 4 khí hậu của `validation_set`), `dev_ood` (`5101..5102` + `minneapolis`), `strict_final_ood` (`9502, 9504, 9505, 9506` + dải thời tiết rời rạc ±1 ngày), `full_official_training_benchmark` (30×8640), và tách ASHP thành stress test riêng.
- **Lý do:**
  - `9501` và `9503` ban đầu bị loại vì `check_zone_floor_areas()` phát hiện phòng `< 20 m²` (sẽ gây phân kỳ nhiệt); đã thay bằng `9505` và `9506` và khóa bằng test tự động.
  - `assert_not_strict_final_ood()` và `assert_allowed_training_scenario()` kiểm tra trực tiếp `weather_csv_path`, `start_timestamp` và `seed` trong `config.gin`/`config.yaml` để chống vượt rào bằng cách truyền `config_dir` hoặc đổi tên thư mục.
  - `scenario_generator.py` chính thức chỉ khởi tạo `Boiler`, nên ASHP là stress test ngoài phân phối.

## D-04: Chuẩn hóa SHA-256 theo LF chuẩn đa nền tảng
- **Quyết định:** Mọi kiểm tra hash file mã nguồn/manifest (`submissions/registry.py`, `ml_rl/eval/splits.py`, `compute_simulator_fingerprint()`) đều chuẩn hóa `\r\n -> \n` trước khi tính SHA-256.
- **Lý do:** `core.autocrlf=true` trên Windows tạo CRLF trên đĩa trong khi Git blob lưu LF; không chuẩn hóa sẽ làm hỏng kiểm chứng khi clone sạch trên Linux/Kaggle.

## D-05: Biểu diễn Scale-Free cố định (`25/12/22/20` + graph) & Denormalize động
- **Quyết định:** Biểu diễn observation thành `global (25,)`, `plant (12,)`, `ahu (K, 22)`, `zone (V, 20)`, `zone_to_ahu (V,)`, `zone_edge_index (2, E)` với denormalization động qua `observation_normalization_metadata` rồi chuẩn hóa vật lý cố định.
- **Lý do:**
  - Trên simulator thực tế, `StandardScoreObservationNormalizer` khớp chính xác theo `measurement_name`, khiến `obs` trộn lẫn sensor đã z-score (`zone_air_temperature_sensor`, `damper`, `reheat`, `hws_differential_pressure_setpoint`, `hws_run_status`) và sensor vật lý thô (K, Pa, m³/s).
  - Không dùng thống kê fit từ Validation/OOD; overhead đo thực tế chỉ `0.27–0.48 ms/step` (< 0.8% bước simulator).

## D-06: Đọc đồng hồ thời gian trực tiếp từ `obs` (loại bỏ lệch UTC/local time)
- **Quyết định:** `hod_sin`, `hod_cos`, `dow_sin`, `dow_cos` và khoảng cách giờ tới `morning/evening_start_hour` được tính trực tiếp từ `obs["hod_sin_000"]` / `obs["hod_cos_000"]`.
- **Lý do:** `Environment._get_observation()` tạo `hod/dow` từ `current_simulation_timestamp` trùng khớp đồng hồ `SetpointSchedule`; pipeline `ml/` cũ tính từ CSV UTC gây train-serve skew.

## D-07: Phân biệt `terminated=False` với `truncated=True` & trung thực khi `reset()`
- **Quyết định:** Trong `SmartBuildingMLRLEnv`, luôn trả `terminated=False` và `truncated=True` tại giới hạn thời gian (không auto-reset trước khi trả `o_{t+1}` cuối). Chặn `reset(..., recreate_env=False)` khi đổi `occupancy_seed` hoặc sau khi đã `step()`.
- **Lý do:** HVAC là bài toán tiếp diễn hữu hạn chân trời (bootstrapping giá trị ở biên thời gian là hợp lệ), còn `RandomizedArrivalDepartureOccupancy` chỉ khởi tạo RNG trong `__init__` nên tái tạo simulator là cách duy nhất đảm bảo tái lập trung thực theo seed.

## D-08: Lưu trajectory bằng NPZ nén zero-pickle + tách `teacher_action` và `executed_action`
- **Quyết định:** Lưu từng episode thành `.npz` nén (`allow_pickle=False`), atomic write + SHA-256, không đệm toàn bộ tòa nhà thành 1 tensor cố định; streaming reader hỗ trợ cả `padded` (có mask) và `graph` batching. Khi bật exploration, bắt buộc lưu riêng 5 mảng `teacher_*`.
- **Lý do:** Bảo mật, chống corrupt file khi gián đoạn, tiết kiệm RAM trên máy 15.69 GB (~2.0 KB/transition), hỗ trợ cùng lúc DeepSets/Attention và GNN, và không bao giờ làm bẩn nhãn chuyên gia cho Behavior Cloning.

## D-09: Yêu cầu độ dài tối thiểu 7 ngày (`2.016` bước) cho tập BC & Loss cân bằng lớp
- **Quyết định:** Pilot 288 bước chỉ dùng kiểm chứng pipeline; tập huấn luyện BC chính thức bắt buộc dùng `>= 2.016` bước/episode (7 ngày) và tách loss có trọng số lớp cho discrete ON/OFF + active-masked loss cho continuous actions.
- **Lý do:** Pilot 5×288 cho thấy 24 giờ đầu của nhiều dải rơi vào cuối tuần/lễ (`comfort_mode_step_rate = 0%`, `ahu_on_rate = 1.28%`, `boundary_frac > 98%`). Nếu huấn luyện trên dữ liệu mất cân bằng nặng không mask/weight, policy BC sẽ sụp đổ về trạng thái luôn tắt.

## D-10: Thực thi đơn luồng (`workers=1`) & Ngưỡng RAM động theo kích thước tòa nhà
- **Quyết định:** Khóa mặc định `workers=1` với ngưỡng dừng an toàn theo số zone (`700 MB` thường, `1100 MB` cho >65 zone, `2100 MB` cho >90 zone).
- **Lý do:** Đo thực tế cho thấy Peak RAM tăng mạnh theo quy mô tòa nhà (`b8` 30z: `433 MB`, `b5` 79z: `707 MB`, `b2` 85z: `735 MB`, `building_ood_5101` 101z: `1.85 GB`) trên máy 15.69 GB tổng (RAM trống dao động `0.5–3.5 GB`).

## D-11: Tách thu thập Expert 7 ngày, chuẩn bị dataset, huấn luyện và xuất submission

- Task 1.1 chỉ thu và nghiệm thu dataset `train_bc_v9_7d` bằng frozen `v_9`. Preset `expert_7d` lấy 20 kịch bản từ duy nhất `splits.yaml`, seed occupancy 17321, seed ngẫu nhiên 42, một worker và exploration tắt.
- Task 1.2 chuẩn bị dữ liệu và giao thức huấn luyện. Task 2.1 huấn luyện DeepSets Behavior Cloning bằng PyTorch CPU. Task 2.2 xuất, benchmark và đóng gói submission đầu tiên.
- Feature contract v3 đọc hệ số chuẩn hóa occupancy đang hoạt động từ metadata (mặc định 0 như evaluator local), khôi phục số người trước khi chia theo số zone. Thử nghiệm v2 bị dừng sau khi phát hiện evaluator gán 125 vào tên thuộc tính riêng trong khi simulator đọc thuộc tính công khai với giá trị 0. Episode v2 đã cách ly khỏi tập chính thức.

## D-12: Grouped Building Split (`val = building_train_4`), Building-Size Invariant Loss & Kiến trúc `ml_bc_v1` (Task 1.2)
- **Quyết định:** Chia nội bộ theo tòa nhà (`train = {b1, b2, b5}` 30.240 transitions, `internal_val = {b4}` 10.080 transitions; kèm 4-fold LOBO manifest); tuyệt đối không chia ngẫu nhiên theo transition. Tính class weights duy nhất trên `train` (`plant_pos_weight = 6.269`, `ahu_pos_weight = 1.638`). Chuẩn hóa loss theo trung bình nút hợp lệ **trên từng mẫu** trước khi trung bình theo batch để tòa nhà 85 zone không lấn át tòa nhà 39 zone; giữ `inactive_weight = 0.10` (active = `1.0`) với Huber $\delta = 0.25$.
- **Lý do:** Giữ `{b1, b2, b5}` trong `train` đảm bảo phủ đủ cả 4 khí hậu (chỉ `b1` và `b2` có `hot_dry`) và toàn dải quy mô (`39..85` zone), trong khi `b4` (`54` zone, 6 AHU) kiểm tra zero-shot imitation trên tòa nhà chưa thấy. Kiến trúc Hierarchical DeepSets `ml_bc_v1` gọn nhẹ (**78.377** tham số, ~306 KB fp32) giúp train nhanh trên PyTorch CPU và xuất trực tiếp sang suy luận thuần NumPy không gọi Physics Controller.

## D-13: Chuẩn hóa Loss theo `valid_count`, dùng `F.huber_loss` & `torch==2.6.0+cpu` trên Windows (Task 2.1)
- **Quyết định:**
  1. Trong `_per_sample_masked_mean()` (cả NumPy `losses.py` và PyTorch `losses_torch.py`), chia tổng loss có trọng số cho **số phần tử hợp lệ (`valid_count`)** thay vì tổng trọng số `sum(eff_w)`.
  2. Dùng `F.huber_loss(..., delta=0.25, reduction="none")` (không dùng `F.smooth_l1_loss` vốn lệch hệ số `1/delta` khi `delta != 1.0`).
  3. Cài đặt **`torch==2.6.0+cpu`** từ index chính thức `https://download.pytorch.org/whl/cpu` (không CUDA, không torchvision/torchaudio).
- **Lý do:**
  1. Chia cho `sum(eff_w)` trước đây làm triệt tiêu hoàn toàn `inactive_weight = 0.10` khi cả mẫu đều OFF (đặc biệt trên `plant_continuous`). Chuẩn hóa theo `valid_count` bảo toàn chính xác tỷ lệ gradient `0.10x` cho mẫu OFF đồng thời giữ padding bằng `0.0` và bất biến kích thước tòa nhà.
  2. Bản mới nhất `torch==2.15.0+cpu` bị Windows Smart App Control chặn `torch_python.dll` (`WinError 4551`) do chưa có danh tiếng đám mây Microsoft, trong khi `torch==2.6.0+cpu` vượt kiểm duyệt sạch trong sandbox mà không cần tắt chính sách bảo mật Windows hay thay đổi bất kỳ dependency nào của simulator.

## D-14: Đóng gói Single-File Thuần NumPy, Dừng mở rộng Validation tại Fast Dev Gate & Xác định Nguyên nhân Lỗi Closed-Loop (Task 2.2)
- **Quyết định:**
  1. Đóng gói `submissions/machine_learning/imitation_learning/ml_bc_v1.py` (480,9 KB) hoàn toàn tự chứa (stdlib + NumPy, trọng số float32 zlib+base64 tự kiểm SHA-256 `021a9459...`, vá tương thích `@dataclass` Python 3.12 khi nạp động qua `spec_from_file_location`), đăng ký `registry.json` với `category="machine_learning"`, `status="Experimental"`, giữ `best_ml.policy_id = null`.
  2. Dừng mở rộng 6 kịch bản `validation_set` còn lại và đánh nhãn **`NOT_READY_FOR_TRIAL_SUBMISSION`** (tuy **technically valid** với parity <= `2.86e-6` và 0 invalid actions) do Fast Dev 4×2016 phơi bày lỗi comfort vòng kín nghiêm trọng (`mean_score = 0.090993` kém hơn `pid_water = 0.075786`, quá lạnh `-7.15K` tại Phoenix, `-6.93K` tại Singapore, `-7.94K` tại Fairbanks, vi phạm comfort có người `92.4%–98.7%`).
- **Lý do (bằng chứng thực nghiệm):**
  - Open-loop shadow trên quỹ đạo `v_9` tại Fairbanks cho thấy `ml_bc_v1` đạt đồng thuận discrete `98.66%` (0% FN) và chỉ sai số `zone_damper MAE = 0.183`, nhưng khi chạy vòng kín `zone_damper` trôi từ `-0.618` (`v_9`) sang `+0.133` (lệch `+0.75`, gấp 4× open-loop MAE!) kết hợp `plant_w_cmd` (+0.773 vs +0.175) và `ahu_sat`, gây **compounding error / covariate shift** đẩy vùng vào vùng quá lạnh `< -5K` (phạt bậc hai không chặn) mà tập expert `v_9` sạch không bao giờ đi qua.
  - Ngoài ra, tỷ lệ loss discrete/continuous lệch ~25× khiến early stopping dừng ở epoch 4 khi continuous heads chưa hội tụ sâu, và `pos_weight` đẩy xác suất ON→OFF trễ (`0.0%` tức thời). Đây là mục tiêu trực tiếp của Task 3.1 (`ml_bc_v2` với cân bằng loss continuous + DAgger/recovery data).

## D-15: Khóa Frozen ML Baseline (`ml_bc_v1`) & Pre-Defined Readiness Gate cho `ml_bc_v2` (Task 3.1)
- **Frozen ML Baseline (`ml_bc_v1`):** Khóa nguyên bản `submissions/machine_learning/imitation_learning/ml_bc_v1.py` (`source_sha256 = 32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2`, `canonical_weights_sha256 = 021a945949bb74978c2a0a145b88bbb6c40d5ebfca6c371878495f7f5cd87883`, Fast Dev 4×2016: `0.09099338`, `comfort_loss = 0.07146372`, `occ_viol = 96.15%`). Không sửa hoặc ghi đè file, trọng số, checkpoint hay evidence của V1.
- **Pre-Defined Readiness Gate cho Trial Kaggle Submission (`ml_bc_v2`, chốt TRƯỚC khi chạy benchmark — không thay đổi sau khi thấy kết quả):**
  - **G1 (Technical Validity):** `0` invalid actions, `0` NaN/Inf, standalone `python -I` PASS, PyTorch/NumPy parity `<= 1e-5`, zero Physics fallback.
  - **G2 (Beat `pid_water` trên Fast Dev 4×2016):** Mean Fast Dev score `< 0.07578583` (`pid_water`) và cải thiện rõ rệt so với `ml_bc_v1` (`0.09099338`).
  - **G3 (Không hy sinh khí hậu nào):** Không có kịch bản Fast Dev nào có score `> 0.080` hay `comfort_loss > 0.045`.
  - **G4 (Phục hồi Comfort thực chất):** Mean Fast Dev `comfort_loss < 0.025` (giảm `>= 65%` so với V1 và tốt hơn `pid_water = 0.0451`), `mean_occ_comfort_violation_rate < 0.55`, và không có độ lệch nhiệt khi có người vượt `5.0 K` kéo dài (ngưỡng phạt bậc hai không chặn của simulator).
  - **G5 (Validation Confirmation):** Nếu đạt G1–G4 trên Fast Dev, chạy tiếp 6 kịch bản còn lại của `validation_set` (tổng 10×2016) và xác nhận 0 invalid actions, mean score `< 0.075`, không có kịch bản nào có `comfort_loss > 0.050`.

## D-16: Kết luận thực nghiệm Task 3.1 (`ml_bc_v2`), Nguyên nhân DAgger Lạnh & Tuân thủ Cứng Cổng D-15 (2026-12-10)
- **Phát hiện nhân quả (Task 3.1A):** Thí nghiệm thay thế từng nhóm action (720 bước trên `phoenix_4` và `fairbanks_8`) chứng minh `>99%` khoảng cách giữa `ml_bc_v1` và `v_9` đến từ continuous actions (riêng `zone_damper` giải thích `99.8%` comfort loss trên `phoenix_4`; thay toàn bộ continuous trong khi giữ nguyên discrete của `ml_bc_v1` đạt `0.009675` vs `v_9 = 0.009673` trên Phoenix và `0.012420` vs `v_9 = 0.012368` trên Fairbanks). Hiệu chỉnh ngưỡng `ml_bc_v1_cal` (`0.90/0.70` từ `b4`) hầu như không tác động (`-0.13%` Phoenix, `+0.58%` Fairbanks).
- **Lựa chọn ứng viên `ml_bc_v2`:** Trong 4 ứng viên đối chứng trên Fast Dev 4×2016 (`ml_bc_v2_loss_5x = 0.029795`, `ml_bc_v2_loss_10x = 0.020209`, `ml_bc_v2_dagger35 = 0.023065`, `ml_bc_v2_ws15 = 0.030336`), **`ml_bc_v2_loss_10x_seed42`** (ep 13, `composite_bc_v2 = 0.104342`, commit sạch `dcb2337`) đạt kết quả tốt nhất toàn cục (**`0.02020933`**, giảm **`77.8%`** so với `ml_bc_v1 = 0.090993`, vượt `pid_water = 0.075786` tới **`3.75×`**, `comfort_loss` giảm **`82.4%`** xuống `0.012592`) và được chọn đóng gói thành `submissions/machine_learning/imitation_learning/ml_bc_v2.py`.
- **Phát hiện gốc rễ DAgger khí hậu lạnh (`dagger_v31_round1`):** Rollout DAgger với `beta_expert=0.0` không giới hạn can thiệp đã cho phép 2 episode lạnh (`b1/fairbanks_1` `-12.20K`, `b2/fairbanks_2` `-19.14K`) làm nguội bình nước boiler ra ngoài miền vận hành bình thường của V9. Vì EMPC của V9 điều kiện theo `water_temp_now`, V9 gắn nhãn `plant_water` thấp hơn (`0.536` thay vì `0.909`) và bù bằng `SAT=0.907`. Hệ quả: trộn DAgger cải thiện vượt bậc khí hậu nóng tới tiệm cận V9 (`phoenix_4 = 0.00992 C=0.00101`, `singapore_6 = 0.00541 C=0.00049 occ_viol=37.7%`), nhưng làm suy giảm khả năng sưởi lạnh trên `fairbanks_8` (`0.01984 → 0.03616 / 0.07114`).
- **Tuân thủ cứng Readiness Gate D-15 (không dời mốc sau thực nghiệm):** `ml_bc_v2` **PASS G1, G2, G3** và điều kiện `comfort_loss < 0.025` của G4, nhưng **STRICT FAIL G4** tại hai chỉ số khóa sẵn (`mean_occ_comfort_violation_rate = 0.9708` vs `< 0.55`; `35` bước lệch lạnh `> 5.0 K` trên `atlanta_8`, đỉnh `6.01 K`). Vì vậy dừng mở rộng 6 kịch bản `validation_set` (G5 `NOT_RUN`), giữ trạng thái `Experimental` và kết luận **`NOT_READY_FOR_TRIAL_SUBMISSION`**. Bước tiếp theo (Task 3.2): DAgger có can thiệp an toàn (`beta_expert > 0`, `intervention_margin_k <= 3.0 K`) kết hợp Offline RL / comfort-weighted objective (IQL/AWR) để vượt trọn vẹn G4 & G5.

## D-17: Kết luận Thực nghiệm Task 3.2 (`ml_bc_v3`), Safe-Intervention DAgger Round 2 & Comfort-Aware Weighting (2026-12-10)
- **Khắc phục triệt để lệch nhãn DAgger mùa lạnh (`09cc2a5`):** Nâng cấp `dagger_collector.py` dùng biên độ nhiệt Kelvin thô không clipping (`compute_raw_thermal_state`) và `SafeInterventionController` (preheat `comfort_mode_soon` 3.0K, bảo vệ nhiệt độ bình nước boiler `>= 40°C`, hysteresis `6..18` bước / ngưỡng nhả `1.5K`, `beta_expert = 0.30`). Kết quả trên `b1/fairbanks_1`: `bw_pre_p10` tăng từ `28.8°C → 55.32°C` và nhãn nước nóng của V9 phục hồi từ `0.536 → 0.896` (khớp 98,6% với expert gốc `0.909`), không còn runaway (`1.68K` pilot / `2.25K` Round 2 vs `12.20K` Round 1), trong khi learner vẫn thực thi `59–74%` số bước.
- **Tác động từng thành phần (Ablation sạch trên Fast Dev 4×2016):**
  - `ml_bc_v1` → `ml_bc_v2` (`10×` loss): `0.090993 → 0.020209` (`-77.8%`), `C: 0.071464 → 0.012592`.
  - `ml_bc_v2` → `ml_bc_v3_dagger` (`+20%` Safe DAgger Round 2): `0.020209 → 0.016719` (`-17.3%`), `C: 0.012592 → 0.008820`, `occ_viol: 97.1% → 84.1%`.
  - `ml_bc_v3_dagger` → **`ml_bc_v3` (`ml_bc_v3_comfort`, bật trọng số nhân quả comfort-aware `<= 3.0` chỉ từ `obs_t`):** `0.016719 → 0.012549` (`-24.9%`, tổng **`-86.2%` vs V1**, **`-37.9%` vs V2**, **`6.04×` tốt hơn `pid_water`**), `C = 0.004207` (`-94.1%` vs V1, `-66.6%` vs V2), `occ_viol = 63.57%` (`-33.5pp` vs V2), thắng `ml_bc_v2` trên **cả 4 khí hậu** (`fairbanks 0.01863`, `phoenix 0.01070 / 39.2% viol`, `singapore 0.00543 / 26.1% viol`, `atlanta 0.01544`).
- **Tuân thủ cứng D-15 (không nới lỏng gate):** `ml_bc_v3` **PASS G1, G2, G3** và `comfort_loss = 0.004207 << 0.025`, nhưng **STRICT FAIL G4** tại `mean_occ_comfort_violation_rate = 63.57%` (cách `< 55%` đúng `8.57pp`) và `16` bước liên tiếp `> 5.0 K` trên `atlanta_8` (đỉnh `5.52 K`; 0 bước ở 3 khí hậu còn lại) → G5 `NOT_RUN`, kết luận **`NOT_READY_FOR_TRIAL_SUBMISSION`**. Khóa `ml_bc_v1`, `ml_bc_v2`, `ml_bc_v3` làm chuỗi mốc BC độc lập; khoảng cách cuối cùng (`0.01255` vs V9 `0.00793`) là động lực khoa học trực tiếp cho **Task 4.1 — Offline RL (IQL/AWR khởi tạo từ `ml_bc_v3`)** tối ưu hóa return đa bước thay vì chỉ bắt chước hành động tức thời.

## D-18: Nguyên nhân Gốc rễ Kaggle Error trên `ml_bc_v2`, Tiêu chuẩn Đóng gói Kaggle & Chuyển hướng sang Offline RL / Hybrid Residual RL (2026-12-10)
- **Nguyên nhân gốc rễ đã kiểm chứng thực nghiệm (`ml_bc_v2.py` vs `v_9.py` 0.00944 LB):**
  1. **Nguyên nhân chính (100% gây Kaggle Error):** Toàn bộ 18/18 bản Physics/Hybrid (`v_1..v_10`) kết thúc bằng khối `if __name__ == "__main__":` nạp `kaggle_evaluation.smart_buildings_inference_server`, định nghĩa `SubmissionPolicy(TransferPolicy, smart_buildings_inference_server.Policy)`, và gọi `SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))`. Cả `ml_bc_v1.py`, `ml_bc_v2.py` lẫn bản đầu `ml_bc_v3.py` đều **thiếu hoàn toàn khối này** (`has_main_server=False`), nên khi chạy trên Kaggle Notebook chương trình thoát với exit code 0 mà không bao giờ khởi chạy inference server.
  2. **6 lỗi tương thích thứ cấp trên môi trường Kaggle (đều PASS ở `v_9.py`, CRASH ở `ml_bc_v2.py`):** `action_spec` dạng JSON dict (`AttributeError`), thứ tự key `ahu_zone_assignments` khi `K>=10` qua JSON/gRPC (`ActionCodecError`), `occupancy_normalization_constant=None` (`TypeError`), thiếu sensor tùy chọn trên tòa nhà ẩn (`RepresentationError`), giá trị `NaN`/`Inf` đơn lẻ trong `obs` (`RepresentationError`), và `from __future__ import annotations` + `@dataclass` + `sys.modules` hack lỗi khi dán vào cell notebook.
- **Quyết định đóng gói (`ml_rl/export/build_submission.py`):** Nâng cấp builder để mọi submission ML xuất ra đều: (i) có khối `SmartBuildingsInferenceServer` `__main__` giống hệt `v_9.py`, (ii) loại bỏ `from __future__ import annotations`, `@dataclass`, `sys.modules` hack, (iii) hardening metadata/obs/output tương đương `v_9.py` (không làm thay đổi 1 bit đầu ra trên môi trường chuẩn, 24-step PyTorch parity = `1.49e-07`, 12/12 edge cases + isolated mock server PASS). Đóng gói lại `ml_bc_v3.py` (không đổi trọng số: `canonical_weights_sha256 = 9e400779...`), giữ nguyên byte-for-byte `ml_bc_v1.py` và `ml_bc_v2.py`.
- **Phân tách rõ tiêu chí & bước tiếp theo:** Tách bạch **Kaggle Technical Readiness (`ml_bc_v3.py`: READY_FOR_KAGGLE_SCORING_TEST)** với **Internal Research Gate D-15 (G4 FAIL)**. Kết thúc hẳn nhánh Behavior Cloning thuần tại `ml_bc_v3`.

## D-19: Chuyển thẳng sang Hybrid Physics (`v_9_plus` 0.00943 LB) + Bounded Contextual Residual RL & Đánh giá Sàn Vật lý `0.0090x` (Task 4, 2026-12-10)
- **Quyết định:** Khóa nguyên bản `submissions/physics/adaptive_empc/v_9_plus.py` (`LF_SHA256 = 94a65972...`) làm frozen physics baseline, không sửa lõi trực tiếp; xây dựng lớp bọc Hybrid (`ml_rl/hybrid/v9_plus_hybrid.py`) kết hợp (1) Clean Causal 7-Horizon OAT Ridge Forecaster (chỉ fit trên `{b1, b2, b5}` tránh rò rỉ dữ liệu `v_8/v_10`) và (2) Coordinate-Wise Bounded Contextual Residual RL tối ưu trực tiếp trên reward thực simulator (`{b1/fairbanks_1, b1/phoenix_5, b1/singapore_8}`), bảo toàn `0.0` bit-for-bit identity khi residual = 0 và đồng bộ 100% lịch sử 3R3C/hành động.
- **Bằng chứng thực nghiệm & Các hướng đã loại bỏ:**
  - Mọi can thiệp vĩ mô trên `v_9_plus` (tắt/bật Tier-2/3 flags, burst-and-coast `+10.9..+18.7%`, TOU pre-cool `+3.5..+22.1%`, đẩy `target_lo < band_lo` `+12.4%`, kéo dài horizon `+0.03%`, SPSA 20-D đồng thời `+0.29%`) đều làm xấu điểm rõ rệt vì `v_9_plus` đã vận hành sát sàn vật lý của simulator (`P_stat = 200 Pa`, `recirc = 0.70`, `SAT = 285 K`, `C = 1.02%`, observer 3R3C chỉ lệch `~7 mK`).
  - Coordinate-Wise Contextual Residual RL chọn 4 tham số thưa có diễn giải vật lý rõ ràng (`u_ow_log_scale*oat_cold=-0.35`, `u_bank_scale*oat_cold=-0.45`, `u_sw_hurdle*oat_mild=+0.30`, `u_pre_t_shift*bias=-0.45`), đạt `-0.247%` trên train và tổng quát hóa zero-shot trên Fast Dev 4×2016 (`b7, b8`) với **`0.00788368`** vs `v_9_plus = 0.00788883` (**`-0.0652%`**, thắng đồng thời cả `C`, `E`, `G`, nổi bật `atlanta_8 -0.3432%` và `fairbanks_8 -0.0453%`, `0` invalid actions).
  - Đóng gói độc lập tại `submissions/hybrid/physics_rl/hybrid_v9_plus_res_v1.py` (`source_sha256 = 86dbfcae...`, `SmartBuildingsInferenceServer` entrypoint, `python -I` PASS, **129/129 tests PASS**). Giữ nguyên kết luận khoa học trung thực: `0.0090x` (`-4.5%` dưới `v_9_plus`) không khả thi chỉ bằng bounded residual quanh điểm cân bằng hiện tại của `v_9_plus`.

## D-20: Chuyển hướng Advanced Pure-Physics (`v_11_physics.py`) — Loại bỏ Hướng Gây Thoái hóa & Giữ Nâng cấp Thuần Vật lý Không Siêu Tham số (Task 5, 2026-12-11)
- **Quyết định:** Đóng gói ứng viên Physics mới tại `submissions/physics/adaptive_empc/v_11_physics.py` (`LF_SHA256 = 94bf2f9e...`, giữ nguyên byte-for-byte `v_9_plus.py`, `ml_bc_v1..v3.py`, `hybrid_v9_plus_res_v1.py`) chỉ giữ đúng 2 sửa đổi thuần vật lý không cần tuning (`v11_lean_preheat = 1`):
  1. **Sửa lỗi ghép chéo đa AHU trong `force_cold` (`cold_def -> ahu_cold`):** Thay biến toàn tòa nhà `cold_def` bằng biến riêng từng AHU `ahu_cold` (đã được tính sẵn ngay phía trên), chấm dứt việc 1 AHU góc lạnh kéo toàn bộ $K-1$ AHU ấm dậy sớm tới 75 phút.
  2. **Mở rộng `pre_tau_gate` cho mọi dải `OAT` (gỡ giới hạn `oat_k >= 263 K`):** Giữ các phòng nội thất ấm ở `PRE_WAIT` trong khí hậu âm sâu thay vì hút $30\%$ gió tươi $-25^\circ\text{C}$ qua vùng nhàn rỗi.
- **Bằng chứng loại bỏ các hướng khác:** Pass-2 Multi-AHU $\Delta P$ + `plant_coopt` (`+0.183%` `b2/fairbanks_2`), Early/Bang-Bang Thaw (`+3.01%..+4.10%` Fairbanks), Pulse-and-Coast (`+4.88%` Denver, `+16.31%` Atlanta), EOD taper + `sym_bank/newsvendor/temper` (`+0.524%`), và biến thể `V3` hạ `occ_w`/`force_cold` (`+0.304%` out-of-sample Fast Dev do lệch comfort sáng sớm) đều bị loại bỏ nghiêm ngặt vì không vượt `v_9_plus` ngoài mẫu.
- **Kết quả kiểm chứng `v_11_physics.py`:** Cải thiện mạnh theo số lượng AHU trên `training_set` (`b1/fairbanks_1: -0.674%`, 9-AHU `b2/fairbanks_2: -0.546%`) và thắng đồng thời cả `C/E/G` ngoài mẫu trên Fast Dev 4×2016 (`0.00788454` vs `v_9_plus = 0.00788883`, `-0.0543%`; `atlanta_8 -0.2470%`, `fairbanks_8 -0.0434%`, `phoenix_4 0.0000%`, `singapore_6 +0.0001%`; `0` invalid actions, `6.07 ms/step`, `python -I` mock server PASS). Xác nhận trung thực mốc `0.0090x` nằm ngoài giới hạn nhiệt động học quanh điểm vận hành sát sàn của `v_9_plus`, trong khi `v_11_physics.py` là ứng viên Physics thuần sạch nhất, nhanh nhất và ít rủi ro nhất để nộp Kaggle vượt `0.00943`.
