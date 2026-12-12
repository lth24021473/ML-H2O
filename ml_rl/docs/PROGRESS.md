# Tiến độ thực hiện (`ml_rl/` — Branch `ML_RL`)

Cập nhật ngày `2026-12-11` trên nhánh `ML_RL`. Task 8 đạt **48/48** regression lịch sử và **15/15** kiểm thử liên quan. Kiểm thử tổng hợp bản thử Task 8 đạt **6/6**.

---

## 1. Bảng các Task đã hoàn thành

| Task | Phạm vi chính | Commit SHA (đã push `origin/ML_RL`) | Kiểm thử tại mốc |
|---|---|---|---|
| **Task 0.1** | Tổ chức `submissions/` (`physics/`, `hybrid/`, `experiments/`), khôi phục `v_8_mixing`, hợp nhất `submissions/registry.json` & `registry.py` | `8c73790` | 46/46 PASS |
| **Review 0.1** | Chuẩn hóa SHA-256 theo LF đa nền tảng, áp dụng `alias_tuning` cho `v10_*` trong `POLICY_MAP`, sửa `verify_benchmark.py` (0.0 diff) | `10b78cf` | 48/48 PASS |
| **Task 0.2** | Xây dựng `ml_rl/`: 6-tier `splits.yaml`, leakage checks, `ExperimentLogger`, `benchmark.py` (1 worker, resume, RAM guard), khóa 4 frozen baselines (`pid_water`, `v_7`, `v_9`, `v_10`) & chạy Fast Dev 4×2016 | `005962f`, `83ba719` | 62/62 PASS |
| **Review 0.2** | Khóa resume theo `policy_config_sha256` & `simulator_fingerprint`, thay 2 seed OOD lỗi diện tích (`9501->9505`, `9503->9506`), thêm `materialize_scenario()`, xuất `task02_fast_dev_baselines.json`, kiểm chứng Windows iGPU (`Intel Iris Xe`) | `e7b49d8` | 65/65 PASS |
| **Task 0.3** | Xây dựng `ml_rl/envs/`: `CausalObservationExtractor` (`25/12/22/20` + zone adjacency graph), `HybridActionCodec`, `SmartBuildingMLRLEnv`, sửa backslash Windows trong `config.gin`, tài liệu `FEATURE_AND_ACTION_CONTRACT.md` | `d897343`, `0cd8dc6` | 75/75 PASS |
| **Review 0.3** | Chặn `recreate_env=False` khi đổi seed hoặc sau khi `step()`, khóa `strict_final_ood` theo nội dung `config_dir`, bảo vệ thứ tự số AHU khi fallback, thêm `feature_contract_sha256()` | `9ae8675` | 78/78 PASS |
| **Task 0.4** | Xây dựng `ml_rl/data/`: `schema.py`, `storage.py` (zero-pickle NPZ + atomic write + SHA-256), `collector.py` (teacher governance + controlled exploration + dynamic RAM guard + resume), `validator.py`, `dataset.py` (streaming padded & graph collators) & chạy Pilot 5×288 | `b4f05dc` | **92/92 PASS** |
| **Task 1.1** | Thu thập và kiểm chứng `train_bc_v9_7d`, frozen V9, 20×2.016 bước | `9d1bf19`, `7c3b7f3`, `9ed5cea`; evidence tại `ml_rl/eval/evidence/task11_train_bc_v9_7d.json` | **95/95 PASS; dataset validator PASS** |
| **Task 1.2** | Grouped building split (`val=b4`, 4-fold LOBO), lazy `BCDataLoader`, class-weighted + active-masked Huber loss, streaming metrics, đặc tả `ml_bc_v1` (78.377 params) & kiểm chứng occupancy parity | `4a4acb9`, `b954dab`; evidence tại `ml_rl/eval/evidence/task12_bc_training_prep.json` | **101/101 PASS** |
| **Task 2.1** | Sửa chuẩn hóa loss theo `valid_count` (`b954dab`), cài `torch==2.6.0+cpu`, triển khai & huấn luyện `ml_bc_v1` (`ml_bc_v1_train_seed42`, 78.377 params, early stop ep 12, `best_epoch=4`, `val_loss=0.176197`), smoke closed-loop 2 tòa nhà chưa thấy | `b954dab`, `244ed89`; evidence tại `ml_rl/eval/evidence/task21_ml_bc_v1_training.json` | **108/108 PASS** |
| **Task 2.2** | Xuất thuần NumPy (`parity <= 2.86e-6`), đóng gói `submissions/machine_learning/imitation_learning/ml_bc_v1.py`, switching diagnostics (`b4`), Fast Dev 4×2016 (`0.090993`, dừng `validation_set` do comfort blocker), Fairbanks analysis vs `v_9`, đăng ký `registry.json` (`Experimental`, `NOT_READY_FOR_TRIAL_SUBMISSION`) | `b94822e`; evidence tại `ml_rl/eval/evidence/task22_ml_bc_v1_export_and_eval.json` | **114/114 PASS** |
| **Task 3.1** | Chẩn đoán thay thế action group (>99% lỗi từ continuous), hiệu chỉnh `ml_bc_v1_cal`, ablation cân bằng loss (`5×` vs `10×` + `composite_bc_v2`), xây dựng `V9ExpertTeacherAdapter` & DAgger collector (`pilot_4` 4×864 + `round1` 15×1152 trên `{b1,b2,b5}`), train `dagger35`/`ws15`, chọn & đóng gói `ml_bc_v2.py` (`0.020209`, **-77.8%** vs V1, **3.75×** tốt hơn `pid_water`, parity `3.81e-6`, `python -I` PASS, dừng G5 nghiêm ngặt do G4 `occ_viol`/`atlanta_8 >5K`) | `dcb2337`, `420d69a`, `5b9c556`, `adf3713`; evidence tại `ml_rl/eval/evidence/task31_ml_bc_v2_recovery_and_eval.json` | **119/119 PASS** |
| **Task 3.2** | Đối soát baseline evidence Task 0.2/2.2/3.1 (`828c03c`), Safe-Intervention DAgger Round 2 (`09cc2a5`), `ml_bc_v3_comfort` (`0.012549`), sửa đóng gói Kaggle cho `ml_bc_v3.py` (`SmartBuildingsInferenceServer`, 12/12 edge cases PASS) | `828c03c`, `09cc2a5`, `f5cf837`, `f889db8`; evidence tại `ml_rl/eval/evidence/task32_ml_bc_v3_safe_dagger_and_comfort.json` | **125/125 PASS** |
| **Task 4** | Import & khóa frozen `v_9_plus` (`0.00943` Kaggle LB, Fast Dev `0.00788883`), xây dựng Hybrid `v_9_plus` + Clean Causal OAT Ridge + Bounded Contextual Residual RL (`hybrid_v9_plus_res_v1`, Fast Dev `0.00788368`, `-0.0652%`, `19.94 ms/step`) | `b92e40b`; evidence tại `ml_rl/eval/evidence/task40_v9_plus_fast_dev_baseline.json` & `task40_hybrid_v9_plus_res_v1_eval.json` | **129/129 PASS** |
| **Task 5** | Pháp y vật lý simulator thực, ablation tách biệt các hướng Advanced Physics (loại Pass-2 dP, Early Thaw, Pulse-and-Coast, EOD taper), chốt & đóng gói `submissions/physics/adaptive_empc/v_11_physics.py` (sửa lỗi đa AHU `cold_def -> ahu_cold` + gỡ cắt `oat >= 263 K` của `pre_tau_gate`, zero tuning, `-0.674%` trên `b1/fairbanks_1`, `-0.546%` trên 9-AHU `b2/fairbanks_2`, Fast Dev 4×2016 **`0.00788454`** [`-0.0543%` vs `v_9_plus`, `C/E/G` cùng giảm, `6.07 ms/step`, `0` invalid, `python -I` mock server PASS]) | `80c359c`; evidence tại `ml_rl/eval/evidence/task50_v11_physics_fast_dev.json` | **56/56 PASS** (`48 tools/` + `8` Task 4/5/frozen) |
| **Task 6** | Kiểm toán định lượng EMPC Audits #1–#3 (3R3C MAE `0.028–0.060 K`, điện `<1.8%`, chứng minh pruning top-16 và lưới `(T_cmd, P_static)` không phải nút thắt), ablation cấu trúc (`S1/S2/S3/V12A` bị loại; `V12_S4_PROTECTED` đạt `-0.411%` trung bình `b1`), đóng gói & benchmark ngoài mẫu `submissions/physics/adaptive_empc/v_12_physics.py` (Fast Dev 4×2016 **`0.00789341`**, `+0.0581%` kém hơn `v_9_plus` & `+0.1125%` kém hơn `v_11_physics` do độ dốc phạt comfort $\lambda_c = 0.12/V$ lớn trên tòa nhà nhỏ `b7/b8` → lưu `Experimental`, `NOT_RECOMMENDED_OVER_V11`; `0` invalid, `python -I` mock server PASS) | Commit Task 6; evidence tại `ml_rl/eval/evidence/task60_v12_physics_fast_dev.json` | **59/59 PASS** (`48 tools/` + `11` Task 4/5/6/frozen) |

---

## 2. Mốc Baseline đã khóa (Fast Dev 4×2016, 7 ngày — sàng lọc, không so với 30 ngày)

Nguồn evidence: `ml_rl/eval/evidence/task02_fast_dev_baselines.json` & `ml_rl/configs/frozen_baselines.json` (`occupancy_seed=17321`, `random_seed=42`, `workers=1`, điểm càng thấp càng tốt):

| Policy | Mean Score (7d) | Mean Comfort (`C`) | Mean Energy (`E`) | Mean Carbon (`G`) | Inference Mean | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| `pid_water` | **0.075786** | 0.045105 (59.5%) | 0.017595 (23.2%) | 0.013085 (17.3%) | 0.47 ms | 455.35 MB |
| `v_7` | **0.007940** | 0.000086 (1.08%) | 0.003915 (49.31%) | 0.003939 (49.61%) | 6.22 ms | 459.46 MB |
| `v_9` | **0.007933** | 0.000087 (1.09%) | 0.003911 (49.30%) | 0.003936 (49.61%) | 5.77 ms | 461.38 MB |
| `v_10` | **0.007933** | 0.000087 (1.09%) | 0.003911 (49.30%) | 0.003936 (49.61%) | 5.19 ms | 470.35 MB |

---

## 3. Kết quả Pilot Dataset (`pilot_train_v04`, Task 0.4)

Nguồn evidence: `ml_rl/eval/evidence/task04_pilot_dataset_evidence.json` (dữ liệu thực tế nằm tại `results/ml_rl_datasets/pilot_train_v04/`, trong `.gitignore`):

- **5/5 episode COMPLETED** (`training_set`, `288` bước/episode, `1.440` transitions, `7.488` AHU samples, `72.000` Zone samples, `passed=true`).
- **Hiệu năng đo thực tế:** `8.32 transitions/s`, `1.999 bytes/transition` (~`2.0 KB/step`, tổng `2.88 MB` nén NPZ), Peak RAM `558.6–706.7 MB`.
- **Giới hạn pilot:** Lịch 24 giờ đầu của các dải pilot cho `comfort_mode_step_rate = 0%` và `ahu_on_rate = 1.28%`. Pilot vẫn là kiểm thử thao tác thu thập và không dùng cho BC chính thức.

---

## 4. Trạng thái hiện tại

- **Tiếp quản từ Antigravity:** xác nhận local và origin cùng ở `c47b4da` trước khi phát triển, kiểm thử lịch sử đạt 92/92 và dùng lại evidence của Task 0.1–0.4.
- **Checkpoint chuẩn bị Task 1.1:** preset `expert_7d` lấy đúng 20 kịch bản từ manifest, sửa occupancy, khôi phục record khi resume gián đoạn giữa hai lần ghi, bổ sung kiểm tra coverage và checksum. Kết quả collection sẽ ghi riêng sau khi hoàn tất.
- **Regression trước collection:** 94/94 PASS (48 tests lịch sử + 46 tests ML/RL). Kiểm tra collector sau khi thêm assertion resume hoàn tất: 4/4 PASS.
- **Kiểm tra trực tiếp episode đầu:** Phát hiện giả định 125 ở contract v2 làm trạng thái trống bị ghi thành 125 người. Evaluator gán 125 vào tên riêng, nhưng thuộc tính công khai mà simulator dùng có giá trị 0. Collector đã dừng; cách ly episode v2 ở `results/ml_rl_datasets/diagnostics/train_bc_v9_7d_contract_v2/`. Contract v3 đọc hệ số thực tế. Sau sửa, 94/94 tests PASS, gồm kiểm tra số người trên cả sáu tòa nhà công khai.
- **Checkpoint chạy chính thức:** Bản sửa `9d1bf19` đã push. Episode đầu hợp lệ (`building_train_1/atlanta_2`, 2.016 bước): 779 bước có người, 780 bước comfort và 0 bước có người vào thứ Bảy/Chủ nhật. Validator một phần xác nhận đầy đủ checksum và căn chỉnh episode.
- **Đo coverage làm lạnh:** Sửa bộ đếm dùng trị tuyệt đối công suất làm lạnh có dấu âm, theo cách tính điện của simulator. Các NPZ thu trước bản sửa vẫn dùng cùng feature contract và frozen teacher. Giữ các episode đã xác minh, resume phần còn lại và chỉ tính số bước làm lạnh cơ học trên những episode có telemetry đã sửa.
- **Checkpoint 5/20:** 10.080 transitions từ tòa nhà 1 đã khớp SHA-256 từng NPZ. Bản sửa telemetry đạt **95/95 tests** (48 lịch sử + 47 ML/RL).
- **Checkpoint 10/20:** Validator streaming xác minh 20.160 transitions và checksum từng episode. Có 7.484 bước có người, 7.800 bước comfort, 38,05% lệnh AHU bật và 14,96% bước plant bật. Đã xác nhận 2.577 bước làm lạnh cơ học trong 10.080 bước có telemetry chuẩn. RAM đỉnh 756,02 MiB.
- **Kiểm toán pilot:** Cả 5 artifact NPZ khớp SHA-256 trong evidence Task 0.4. SHA-256 manifest local đã khác evidence sau lần resume cũ có ghi lại timestamp. Resume trên dataset đã hoàn tất nay giữ nguyên manifest sau khi xác minh checksum.
- **Giai đoạn sau:** Task 1.2 chuẩn bị dữ liệu; Task 2.1 huấn luyện DeepSets BC bằng PyTorch CPU; Task 2.2 đóng gói submission đầu tiên. Dừng ở Task 1.1 để người dùng review.

## 5. Nghiệm thu Task 1.1

- **Dataset:** 20/20 episode, 40.320 transitions, 272.160 mẫu AHU và 2.590.560 mẫu zone. Bốn tòa nhà có 39–85 zone và 4–9 AHU. Coverage gồm 8 kịch bản chuyển mùa, 4 lạnh, 2 nóng khô và 6 nóng ẩm.
- **Occupancy và lịch:** 14.968/40.320 bước có người (37,12%) và 15.600 bước comfort (38,69%). Hai ngày cuối tuần đều có 0 bước có người và 0 bước comfort. Occupancy ngày thường dao động theo lịch quan sát được.
- **Hành động:** AHU ON/OFF 37,95%/62,05%; plant ON/OFF 14,31%/85,69%. Có 2.002 lần bật và 2.002 lần tắt AHU, 172 lần bật và 172 lần tắt plant trong episode. Trong lệnh active, 76,20% setpoint nhiệt nước và 62,75% van reheat nằm gần biên chuẩn hóa `|a| ≥ 0.98`. Evidence ghi phân phối lệnh và tập con active.
- **Chế độ thiết bị:** 11.707 bước sưởi. Xác nhận 7.941 bước làm lạnh cơ học trong 30.240 bước từ 15 episode có telemetry đã sửa. Năm episode đầu giữ nguyên dữ liệu hợp lệ và nằm ngoài mẫu số thống kê làm lạnh.
- **Toàn vẹn và chống leakage:** Validator PASS cho split, frozen teacher, checksum 20 NPZ, feature contract, action/observation alignment, reward decomposition và provenance. Sai số reward decomposition lớn nhất `2.98e-08`. Kết quả đo trung bình trên các lượt 7 ngày là `0.00614395`.
- **Tài nguyên:** 109.655.287 byte NPZ (~104,58 MiB), tổng thời gian episode 5.039,167 giây (~84 phút), RAM đỉnh 756,02 MiB. Thời gian từ lượt chính thức bắt đầu đến lúc collector thoát khoảng 89 phút, gồm khoảng dừng giữa hai lượt.
- **Bàn giao:** Dataset đạt độ phủ quan sát để bắt đầu nghiên cứu Behavior Cloning. Task 1.2 nên bảo toàn nhóm theo episode, chuẩn bị loss cân bằng ON/OFF và mask hành động theo thiết bị. Dừng sau Task 1.1 để người dùng review. PyTorch và huấn luyện thuộc giai đoạn sau.

## 6. Nghiệm thu Task 1.2 (Dataset Validation & Training Preparation)

- **Tiếp quản & Final Review Task 1.1:** Antigravity tiếp quản từ Codex tại `9ed5cea`, xác minh `validator --official-expert` PASS 20/20 episode (40.320 transitions), xác minh parity occupancy giữa `SmartBuildingMLRLEnv` và `evaluate.create_building_meta_data` (Kaggle `TransferPolicy`), và xác nhận 5 episode đầu có telemetry làm lạnh cũ không ảnh hưởng `obs`/`action`/`reward`.
- **Grouped Building Split (`split_manifest_sha256 = 68051e57...`):** `train = {b1, b2, b5}` (15 episodes, 30.240 transitions, phủ cả 4 khí hậu và quy mô 39–85 zone) và `internal_val = {b4}` (5 episodes, 10.080 transitions, 54 zone), kèm 4-fold LOBO manifest.
- **Class weights (chỉ tính từ `train`):** `plant_pos_weight = 6.269231` (ON 13,76%), `ahu_pos_weight = 1.638151` (ON 37,91%); hoạt động continuous: `plant 13,76%`, `ahu 37,91%`, `zone_damper 37,90%`, `zone_reheat 13,47%`.
- **Hiệu năng `BCDataLoader` streaming (`batch_size=64`, `episode_window_size=2`):** 1 epoch train (30.240 transitions) mất `5.76 s` (`5.247 transitions/s`), 1 epoch val + loss + metrics (10.080 transitions) mất `3.86 s`, RSS sau train `64.24 MB`, Peak RAM `133.69 MB`.
- **Kiến trúc & cấu hình `ml_bc_v1`:** Hierarchical DeepSets gọn nhẹ **78.377 tham số (~306 KB fp32)** tại `ml_rl/configs/bc_v1_training.yaml` và `ml_rl/docs/BC_V1_ARCHITECTURE_AND_TRAINING_SPEC.md`; chưa cài PyTorch và chưa train. Dừng chờ phê duyệt **Task 2.1 — Train DeepSets Behavior Cloning bằng PyTorch CPU**.

## 7. Nghiệm thu Task 2.1 (Train DeepSets Behavior Cloning `ml_bc_v1`)

- **Sửa lỗi loss Task 1.2 (`b954dab`):** Sửa `_per_sample_masked_mean()` chia cho số phần tử hợp lệ (`valid_count`) thay vì tổng trọng số `sum(eff_w)`, bảo toàn chính xác tỷ lệ `inactive_weight/active_weight = 0.10` cả trên loss lẫn gradient PyTorch (`F.huber_loss` với `delta=0.25`, khớp NumPy reference < `1e-5`).
- **Môi trường PyTorch CPU:** Cài `torch==2.6.0+cpu` từ index chính thức `https://download.pytorch.org/whl/cpu` (không CUDA, không làm đổi dependency simulator; tránh `WinError 4551` Smart App Control gặp trên `torch==2.15.0+cpu`).
- **Huấn luyện chính thức (`ml_bc_v1_train_seed42`, 78.377 tham số):** Chạy 12/30 epochs (early stopping `patience=8`, Peak RAM `444.07 MB`), `best_epoch = 4`, `best_val_loss = 0.176197` (`train_loss = 0.108696 → 0.082035`). Tại `best_epoch=4` trên `building_train_4`: Plant `bal_acc=0.985`, `F1=0.953`, `pred_on=17.06%` vs `true_on=15.97%`; AHU `bal_acc=0.983`, `F1=0.976`, `pred_on=39.11%` vs `true_on=38.10%`; `zone_damper active_mae=0.0895`, `zone_reheat active_mae=0.0359`, `invalid_action_rate=0.0`.
- **Checkpoint local (`.gitignore`d):** `results/ml_rl_runs/ml_bc_v1_train_seed42/checkpoints/best_val.pt` (`SHA-256: 5082bc99...`) và `last.pt` (`SHA-256: 87455f25...`).
- **Closed-loop smoke (2 ngày = 576 bước gồm Thứ Hai hoạt động, chỉ để kiểm tra ổn định — không phải benchmark chính thức):** `building_train_8/fairbanks_8` (`K=3, V=30`, `occ=156`, `plant_on=33.5%`, `ahu_on=33.2%`, `invalid=0`, `12.50 ms/step`) và `building_train_7/singapore_6` (`K=4, V=36`, `plant_on=0.0%`, `ahu_on=11.3%`, `invalid=0`, `12.47 ms/step`).
- **Bàn giao:** Dừng tại cuối Task 2.1 để người dùng review trước **Task 2.2 — Export NumPy, Benchmark Fast Dev/Validation & First ML Submission**.

## 8. Nghiệm thu Task 2.2 (NumPy Export, Closed-Loop Benchmark & First ML Submission)

- **NumPy Export & Parity:** Xuất `best_val.pt` (`5082bc99...`, ep 4) sang float32 thuần NumPy (`ml_rl/export/numpy_bc_v1.py`, `canonical_weights_sha256 = 021a9459...`). Parity trên 1.280 mẫu thực tế `train_bc_v9_7d`: max abs diff `2.86e-6 <= 1e-5` trên toàn bộ 5 head, đồng nhất discrete `100.0%` (`1.280/1.280` Plant, `5.120/5.120` AHU); 12-step simulator parity trên `evaluate.create_building_meta_data` khớp `<= 1e-5`.
- **Single-File Submission:** Đóng gói tự chứa `submissions/machine_learning/imitation_learning/ml_bc_v1.py` (`480.913` bytes, `source_sha256 = 32b69933...`), pass kiểm tra cách ly `python -I` (0 `torch`, 0 `ml_rl`, 0 file ngoài), đăng ký `submissions/registry.json` (`category = machine_learning`, `status = Experimental`, `best_ml.policy_id = null`). Tốc độ forward thuần NumPy `0.45–4.10 ms/step`, kiểm tra 8.640 bước trên tòa nhà 85 zone có biến thiên RAM `+0.07 MB` (không leak).
- **Switching Diagnostics (`internal_val` `b4`):** Không phải persistence mù (tỷ lệ lật phản thực `prev_action` chỉ `1.99%` Plant / `1.26%` AHU), phát hiện tức thời `60.9%` Plant / `51.3%` AHU OFF→ON (`p90_lag = 1 bước`), nhưng trễ chiều ON→OFF (`0.0%` / `0.2%` tức thời) do dịch xác suất từ `pos_weight`.
- **Fast Dev 4×2016 (`ml_bc_v1.py`, 0 invalid actions, inference `4.12 ms/step`, Peak RAM `458.4 MB`):** `mean_score = 0.090993` (`C = 0.071464`, `E = 0.011072`, `G = 0.008458`) — thắng `pid_water` ở Fairbanks (`0.0416` vs `0.0802`) và Atlanta (`0.0228` vs `0.0506`), nhưng **thất bại comfort nặng** ở Phoenix (`0.1837`, quá lạnh `-7.15K`) và Singapore (`0.1159`, quá lạnh `-6.93K`), tỷ lệ vi phạm comfort khi có người `92.4%–98.7%`.
- **Fairbanks Root Cause vs Frozen `v_9`:** Open-loop trên trạng thái của `v_9`, `ml_bc_v1` đạt đồng thuận Plant `98.66%` (`0%` FN) và `zone_damper MAE = 0.183`, nhưng khi chạy vòng kín `zone_damper` trôi `+0.75` (`-0.618 -> +0.133`), đẩy vùng lạnh nhất xuống `-7.94K` (compounding error / covariate shift + continuous loss bị discrete loss lấn át ~25×).
- **Readiness Gate & Validation Stage 2:** Dừng 6 kịch bản `validation_set` còn lại theo Mục G; kết luận **Technically Valid & Experimental, `NOT_READY_FOR_TRIAL_SUBMISSION`** cho đến khi khắc phục lỗi comfort vòng kín ở Task 3.1.

## 9. Nghiệm thu Task 3.1 (Closed-Loop Recovery & Improved Behavior Cloning `ml_bc_v2`)

- **Final Review Task 2.2 & Lock V1 (`dcb2337`):** Khóa nguyên bản `ml_bc_v1.py` (`SHA-256 = 32b69933...`), đối soát chính xác 8 chữ số thập phân giữa `registry.json` và `task22_ml_bc_v1_export_and_eval.json`, chốt sẵn Pre-Defined Readiness Gate G1–G5 (`D-15`) trước khi chạy bất kỳ benchmark V2 nào.
- **Task 3.1A (Diagnostics, Calibration & Loss Balancing):**
  - Thí nghiệm thay thế từng nhóm action (720 bước, `phoenix_4` & `fairbanks_8`): thay `zone_damper` đơn lẻ giảm `99.8%` comfort loss Phoenix (`0.1721 → 0.0003`); thay toàn bộ continuous trong khi giữ nguyên discrete của V1 đạt `99.98%` hiệu năng V9 trên Phoenix (`0.009675`) và `99.58%` trên Fairbanks (`0.012420`).
  - `ml_bc_v1_cal` (`0.90/0.70` từ `b4`): gần như không tác động (`-0.13%` Phoenix, `+0.58%` Fairbanks).
  - Ablation cân bằng loss (kiến trúc DeepSets 78.377 params giữ nguyên, chọn checkpoint theo `composite_bc_v2`): `5×` đạt `comp=0.126371` / Fast Dev `0.029795`; **`10×` (`ml_bc_v2_loss_10x_seed42`, ep 13)** đạt **`comp=0.104342`** (`plant_f1=0.974`, `ahu_f1=0.977`, `zone_reheat active_mae=0.0195`, `zone_damper active_mae=0.0497`) và **Fast Dev 4×2016 = `0.02020933`** (`C=0.012592`, giảm **77.8%** score và **82.4%** comfort loss so với V1, vượt `pid_water = 0.075786` tới **3.75×**!).
- **Task 3.1B & 3.1C (Synchronized V9 DAgger & Mixed Training):**
  - Kiểm toán trạng thái `v_9.py`, xây dựng `V9ExpertTeacherAdapter` đồng bộ đủ 5 biến lịch sử hành động (`prev_ahu_on`, `prev_ahu_t_ret`, `last_water_sp_cmd`, `prev_zone_f_act`, `hist_km1`) và `dagger_collector.py` khóa cứng chỉ thu trên `{b1, b2, b5}`.
  - Hoàn tất & pass validator `dagger_v31_pilot` (4×864 = `3.456` transitions) và `dagger_v31_round1` (15×1152 = `17.280` transitions, peak RAM `681.6 MB`, commit sạch `420d69a`).
  - Huấn luyện đối chứng `ml_bc_v2_dagger35` (train từ đầu, 65% expert + 35% DAgger: Fast Dev `0.023065`) và `ml_bc_v2_ws15` (warm-start từ `10×` + 15% DAgger: Fast Dev `0.030336`, trong đó **khí hậu nóng tiệm cận V9**: `phoenix_4 = 0.00992`, `singapore_6 = 0.00541`, `occ_viol = 37.7%`). Xác minh nguyên nhân gốc rễ làm suy giảm khí hậu lạnh: rollout `beta_expert=0.0` không can thiệp làm sập nhiệt bình nước boiler ở `b1/fb1` (`-12.2K`) và `b2/fb2` (`-19.1K`), kéo nhãn `plant_water` của V9 từ `0.909 → 0.536`.
- **Đóng gói `ml_bc_v2.py` & Cổng sẵn sàng (D-15):** Chọn ứng viên toàn diện nhất (`ml_bc_v2_loss_10x_seed42`, `0.02020933`) đóng gói thành `submissions/machine_learning/imitation_learning/ml_bc_v2.py` (`481.664` bytes, `source_sha256 = b1e14b6c...`, `canonical_weights_sha256 = 5c753453...`), parity PyTorch/NumPy `3.81e-6 <= 1e-5`, `python -I` PASS (`2.84 ms/step` tòa nhà 85 zone, không leak RAM), đăng ký `registry.json` (`Experimental`). Đạt **G1, G2, G3** và `comfort_loss < 0.025`, nhưng **STRICT FAIL G4** (`occ_viol = 97.08%` vs `< 55%`; `35` bước `> 5.0 K` trên `atlanta_8`, đỉnh `6.01 K`) → dừng G5 (`NOT_RUN`), kết luận **`NOT_READY_FOR_TRIAL_SUBMISSION`** theo đúng kỷ luật D-15. Dừng để người dùng review trước Task 3.2.

## 10. Nghiệm thu Task 3.2 (Safe-Intervention DAgger Round 2 & Comfort-Aware BC `ml_bc_v3`)

- **Final Review Task 3.1 & Baseline Evidence (`828c03c`):** Đối soát trực tiếp `frozen_baselines_fast_dev_4x2016_reference` trong `task31_ml_bc_v2_recovery_and_eval.json` khớp tuyệt đối với `task02_fast_dev_baselines.json` (`v_9 = 0.00793339 / C=0.00008669`, `v_7 = 0.00794016`, `v_10 = 0.00793339`, `pid_water = 0.07578583 / C=0.04510531`) và `task22_ml_bc_v1_export_and_eval.json`, kèm unit test tự động `test_baseline_evidence_consistency_across_tasks_and_registry`. Khóa nguyên bản cả `ml_bc_v1.py` và `ml_bc_v2.py`.
- **Safe-Intervention DAgger Round 2 (`09cc2a5`):** Bổ sung `compute_raw_thermal_state()` (Kelvin thô không clipping) và `SafeInterventionController` (can thiệp preheating `comfort_mode_soon` 3.0K, bảo vệ boiler `>= 40°C`, hysteresis `6..18` bước / nhả `1.5K`, `beta_expert = 0.30`). Hoàn tất & pass validator `dagger_v32_pilot` (4×864 = `3.456` transitions, phục hồi nhãn `T_pw = 0.896` vs expert `0.909`, `bw_pre_p10 = 55.32°C`) và `dagger_v32_round2` (15×1152 = `17.280` transitions chỉ trên `{b1, b2, b5}`, Peak RAM `751.2 MB`, `lrn = 59–74%`).
- **Controlled Ablations & Đóng gói `ml_bc_v3.py`:** Warm-start từ `ml_bc_v2`, 80% expert + 20% `dagger_v32_round2`, `lr = 1.5e-4`:
  - `ml_bc_v3_dagger` (giữ loss V2): Fast Dev **`0.01671901`** (`C=0.008820`, `occ_viol=84.12%`).
  - **`ml_bc_v3_comfort` (bật trọng số nhân quả comfort-aware `<= 3.0`, chỉ từ `obs_t`):** Fast Dev **`0.01254945`** (**-86.2% vs V1**, **-37.9% vs V2**, **6.04× tốt hơn `pid_water`**), `C = 0.00420679` (**-94.1% vs V1**, **-66.6% vs V2**), `occ_viol = 63.57%` (`singapore 26.1%`, `phoenix 39.2%`, `fairbanks 91.0% / 0 bước >5K`, `atlanta 97.9% / 16 bước >5K`), thắng `ml_bc_v2` trên **cả 4 khí hậu**.
- **Readiness Gate D-15:** Đóng gói `submissions/machine_learning/imitation_learning/ml_bc_v3.py` (`481.673` bytes, `source_sha256 = 128f87d6...`, `canonical_weights_sha256 = 9e400779...`, parity `1.49e-07`, `python -I` PASS). **PASS G1, G2, G3** và `comfort_loss < 0.025`, nhưng **STRICT FAIL G4** → kết thúc nhánh BC thuần.

## 11. Nghiệm thu Task 4 (Hybrid Physics `v_9_plus` + Clean OAT + Bounded Residual RL `hybrid_v9_plus_res_v1`)

- **Frozen Baseline `v_9_plus` (`94a65972...`, Kaggle Public LB `0.00943`):** Fast Dev 4×2016 = **`0.00788883`** (`-0.56%` vs `v_9 = 0.00793339`; `C = 0.00008057`, `E = 0.00389173`, `G = 0.00391653`, `12.50 ms/step`). Kiểm toán bộ chấp hành cho thấy `v_9_plus` đã chạm sát sàn vật lý của simulator (`P_stat = 200 Pa`, `recirc = 0.70`, `SAT = 285 K`, sai số observer 3R3C chỉ `6.3–7.9 mK`, `C` chỉ `1.02%`).
- **Huấn luyện Hybrid (`ml_rl/hybrid/train_coord_residual_rl.py`, chỉ trên `{b1/fairbanks_1, b1/phoenix_5, b1/singapore_8}` — tuyệt đối không chạm `b4`/`b7`/`b8`/`OOD`):**
  - Clean Causal 7-Horizon OAT Ridge Forecaster (`{b1, b2, b5}`): giảm `-10.3%` đến `-38.9%` OAT MAE trên `b4` chưa thấy (`oat_alpha = 0.50`).
  - Coordinate-Wise Bounded Contextual Residual RL hội tụ tại 4 tham số thưa có ý nghĩa vật lý (`u_ow_log_scale*oat_cold = -0.35`, `u_bank_scale*oat_cold = -0.45`, `u_sw_hurdle*oat_mild = +0.30`, `u_pre_t_shift*bias = -0.45`), đạt `-0.247%` trung bình trên 3 khí hậu huấn luyện (`worst = -0.004%`).
- **Out-of-sample Fast Dev 4×2016 (`submissions/hybrid/physics_rl/hybrid_v9_plus_res_v1.py`, `194.735` bytes, `source_sha256 = 86dbfcae...`):**
  - Mean Score = **`0.00788368`** (**`-0.0652%`** vs `v_9_plus`, **`-0.6266%`** vs `v_9`), cải thiện đồng thời cả 3 thành phần (`C: 0.00007947 [-1.37%]`, `E: 0.00388988 [-0.048%]`, `G: 0.00391432 [-0.056%]`), `0` invalid actions, `19.94 ms/step`.
  - Theo khí hậu: `atlanta_8 = 0.004548 (-0.3432%)`, `fairbanks_8 = 0.013561 (-0.0453%)`, `phoenix_4 = 0.008721 (0.0000%)`, `singapore_6 = 0.004705 (+0.0259%)`.
  - Kiểm thử: `0.0` zero-residual identity vs `v_9_plus`, `0.0` export parity, isolated `python -I` mock `SmartBuildingsInferenceServer` PASS, **129/129 tests PASS**.

## 12. Nghiệm thu Task 5 (Advanced Pure-Physics `v_11_physics.py`)

- **Pháp y vật lý & Ablation tách biệt (`training_set`):**
  - Loại bỏ các hướng đã kiểm chứng làm xấu điểm: Pass-2 Multi-AHU $\Delta P$ + `plant_coopt` (`+0.183%` `b2/fairbanks_2`), Early/Bang-Bang Thaw (`+3.01%..+4.10%` Fairbanks), Adaptive-Horizon Pulse-and-Coast (`+4.88%` Denver, `+16.31%` Atlanta), EOD taper + `sym_bank/newsvendor/temper` (`+0.524%`), và giảm `occ_w`/nâng ngưỡng `force_cold` (`V3`, `+0.304%` out-of-sample Fast Dev do lệch comfort sáng sớm).
  - Giữ lại nâng cấp thuần vật lý không cần siêu tham số (`v11_lean_preheat = 1`): (1) sửa lỗi ghép chéo đa AHU `cold_def -> ahu_cold` trong `force_cold` (giữ nguyên hằng số `7.0 K / 0.90` & `occ_w`), và (2) mở rộng `pre_tau_gate` cho mọi dải `OAT >= 220 K` (gỡ giới hạn `263 K`). Kết quả `training_set`: `b1/fairbanks_1` **`-0.674%`** (`0.029838 -> 0.029637`), 9-AHU `b2/fairbanks_2` **`-0.546%`** (`0.019336 -> 0.019230`).
- **Out-of-sample Fast Dev 4×2016 (`submissions/physics/adaptive_empc/v_11_physics.py`, `source_sha256 = 94bf2f9e...`):**
  - Mean Score = **`0.00788454`** (**`-0.0543%`** vs `v_9_plus = 0.00788883`, **`-0.6158%`** vs `v_9 = 0.00793339`), cải thiện đồng thời `C` (`-1.12%`), `E` (`-0.030%`), `G` (`-0.057%`); theo khí hậu: `atlanta_8 -0.2470%`, `fairbanks_8 -0.0434%`, `phoenix_4 0.0000%`, `singapore_6 +0.0001%`.
  - Tốc độ suy luận **`6.07 ms/step`** (nhanh gấp 3,3× `hybrid_v9_plus_res_v1`), `0` invalid actions, `0.0` parity khi `v11_lean_preheat=0`, `python -I` mock `SmartBuildingsInferenceServer` PASS. Giữ nguyên byte-for-byte toàn bộ `v_9_plus.py`, `ml_bc_v1..v3.py`, `hybrid_v9_plus_res_v1.py`.

## 13. Nghiệm thu Task 6 (EMPC Model/Search Audit & Experimental `v_12_physics.py`)

- **Kiểm toán định lượng Audits #1–#3 (`training_set`, `b1`, 5 khí hậu × 720 bước):**
  - **Audit #1 (EMPC vs Simulator thực):** Sai số 1 bước 3R3C là `0.0277–0.0602 K` MAE (`fairbanks_1 0.0602 K`, `phoenix_5 0.0480 K`, `singapore_8 0.0277 K`, `denver_7 0.0384 K`, `atlanta_2 0.0364 K`); dự báo điện năng sai lệch `< 1.8%` (sau khi tính bơm `150 W`); gas trên Fairbanks lệch `-1.20%`, nhưng định giá cao hơn thực tế trên khí hậu chuyển mùa do lượng nhiệt đã tích sẵn trong bồn nước `340 K` (`denver_7 +38.8%`).
  - **Audit #2 (Bỏ cắt tỉa top-16):** `0.000%` trên `fairbanks_1`, `phoenix_5`, `singapore_8`; làm xấu `+1.339%` trên `denver_7` và `+1.667%` trên `atlanta_2` (unpruned rollout khai thác sai lệch của `val_bank` trên khí hậu chuyển mùa) → khẳng định top-16 pruning **không** làm mất nghiệm tối ưu.
  - **Audit #3 (Lưới `(T_cmd, P_static)` dày + không pruning):** cải thiện cực nhỏ `-0.001%..-0.005%` ở khí hậu nóng nhưng làm xấu `+1.69%..+1.91%` ở khí hậu chuyển mùa → lưới tìm kiếm không phải nút thắt.
- **Ablation cấu trúc trên `training_set`:**
  - Loại bỏ `S1` (zero-leak `q_bias`, `+0.110%` trung bình), `S2` (envelope-damped `val_bank`, `+0.012%`; kết hợp `S4+S2` yếu hơn `S4`), `S3` (giảm giá gas dư bình `0.05×`, `+0.381%`), và `V12A` (`_err_pos_ema` với sàn `0.55×`, `+0.297%` Phoenix).
  - Ứng viên thắng trên `training_set`: `V12_S4_PROTECTED` (Single-Buffered Calibrated Newsvendor Target: hạ double-buffer `goal_off 0.35 -> 0.15`, `err_floor 0.02 -> 0.012`, `margin_min 0.015 -> 0.008` cho cooling/mild, giữ nguyên bảo vệ lạnh sâu `oat_k < band_lo - 6 K`) đạt `-0.009%` Fairbanks, `-0.096%` Phoenix, `-0.274%` Singapore, `-1.085%` Denver, `-0.562%` Atlanta (`-0.411%` trung bình `b1`; `+0.012%` `b2/fairbanks_2`).
- **Out-of-sample Fast Dev 4×2016 (`submissions/physics/adaptive_empc/v_12_physics.py`, `source_sha256 = fe00bb7d...`, `ml_rl/eval/evidence/task60_v12_physics_fast_dev.json`):**
  - Mean Score = **`0.00789341`** (**`+0.0581%` KÉM HƠN `v_9_plus = 0.00788883`** và **`+0.1125%` KÉM HƠN `v_11_physics = 0.00788454`**): `fairbanks_8 -0.0394%`, `atlanta_8 -0.0202%` (vẫn kém `v_11`), nhưng **`phoenix_4 +0.2011%`** (`C: 0.000029 -> 0.000056`) và **`singapore_6 +0.1497%`** (`C: 0.000012 -> 0.000027`).
  - **Nguyên nhân toán học:** Trên tòa nhà nhỏ chưa thấy (`b8` $V=30$, `b7` $V=36$), độ dốc phạt comfort mỗi zone $\lambda_c = 0.12 / V$ lớn hơn tới $2,8\times$ so với tòa nhà lớn ($V=85$), khiến rủi ro trượt nhẹ biên nóng tăng `C` mạnh hơn phần tiết kiệm `E+G` trên $2\times$.
  - **Kết luận & Kiểm thử:** Đăng ký `v_12_physics` với `status = Experimental`, `recommendation = NOT_RECOMMENDED_OVER_V11`; giữ `best_physics.candidate = v_11_physics`. `0` invalid actions, `13.63 ms/step`, `0.0` parity khi `v12_single_buffer_nv=0`, `python -I` mock `SmartBuildingsInferenceServer` PASS, **59/59 PASS**, giữ nguyên byte-for-byte toàn bộ `v_11_physics.py`, `v_9_plus.py`, `ml_bc_v1..v3.py`, `hybrid_v9_plus_res_v1.py`.

## 14. Nghiệm thu Task 7 (Physics V13)

- Bắt đầu ở checkpoint `7f84879`. Sàng lọc 4 đối chứng và 8 episode ablation × 720 bước trên `training_set`, với các tòa nhà 39, 54 và 85 zone. Dùng một worker và seed `42/17321`. [Evidence training](../eval/evidence/task70_v13_training_screen.json).
- Đồng bộ tải nhiệt giảm điểm `0,463%` trên Denver và `0,184%` trên Singapore ở vòng ngắn. OFF rollout làm Denver xấu hơn `0,035%` và giữ nguyên Singapore. Nhiệt dư bồn làm Denver xấu hơn `2,322%` và giữ nguyên Fairbanks. RLS dẫn nhiệt giảm `0,112%` ở Fairbanks và làm Phoenix xấu hơn `0,165%`. Chỉ tải nhiệt được đưa qua vòng 1.152 bước.
- Ở vòng 1.152 bước, trung bình ghép cặp V11 là `0,0037824962`, V13 là `0,0037792811`, giảm `0,085%`. Comfort giảm ở cả hai ca. Energy và Carbon tăng đủ để tổng điểm Denver xấu hơn `0,847%`, còn Singapore tốt hơn `0,222%`.
- Fast Dev 4×2.016 ghép cặp đạt `0,0078625683` so với `0,0078845441` của V11, giảm `0,279%`. Điểm từng ca giảm `0,454%` ở Fairbanks, `0,045%` ở Phoenix, `0,063%` ở Singapore và `0,428%` ở Atlanta. V9 Plus `0,00788883` và Hybrid V1 `0,00788368` là mốc lịch sử Fast Dev. Lượt V11 mới tái lập cả bốn ca lịch sử đến tám chữ số thập phân. [Evidence Fast Dev](../eval/evidence/task73_v13_fast_dev.json).
- V13 đạt Comfort `0,00005454`, Energy `0,00389045` và Carbon `0,00391758`. Inference trung bình `13,48 ms/step`, peak RSS `458,12 MiB`, tổng thời gian các episode `841,1 s`. Cả 8.064 hành động đạt yêu cầu và bộ đếm fallback bằng 0. Regression `48/48` và `97/97`, kiểm thử lại package và registry `20/20`.
- Gói nộp `submissions/physics/adaptive_empc/v_13_physics.py` bật mặc định `causal_internal_gains=1`. SHA cấu hình hiệu lực trùng Fast Dev và kiểm tra byte xác nhận chỉ đổi một mặc định. Entrypoint `python -I` đạt với mock Kaggle. Registry ghi nhận V13 là `Candidate`. Benchmark 30×8.640 của V13 chưa có. Điểm Kaggle đã xác nhận được ghi ở mục 17.

## 15. Nghiệm thu Task 8 (Physics trên nền V13)

- Khóa đối chứng ở `3442749` theo gói V13 người dùng đã chấp nhận. Vòng sàng lọc dùng `training_set`, seed `42/17321`, 720 bước và một worker. Bổ sung đối chứng Phoenix và Fairbanks cho hai chế độ tải cao. Đối chiếu thêm Denver và Singapore từ Task 7 với cùng cấu hình hiệu lực, simulator và độ dài.
- Đã xác định sáu ablation độc lập về công suất điện lạnh, biểu giá, trộn hồi gió, trạng thái tường, dự báo OFF và đồng hồ PRE. Các probe và tiêu chí mở ca thứ hai đã ghi ở D-23 và handoff. V13 được giữ làm ứng viên sau vòng sàng lọc.
- Sáu probe đã hoàn tất. Tính điện lạnh cuối bước làm Phoenix xấu hơn `0,111%`. Hồi gió, trạng thái tường, dự báo OFF và đồng hồ PRE giữ nguyên điểm trong ca đầu tương ứng. Đồng bộ biểu giá giảm `0,00057%` ở Phoenix và `0,12061%` ở Fairbanks. Mở rộng riêng biểu giá tới hai ca training còn lại, cùng probe OAT độc lập.
- Đã hoàn tất mở rộng. Biểu giá làm Denver xấu hơn `0,192%` và gần hòa ở Singapore. OAT giảm `0,12024%` ở Denver, giảm `0,00034%` ở Fairbanks và hòa ở hai ca nóng. Kiểm tra 1.152 bước tại Denver trước Fast Dev vì phần lớn chênh lệch ngắn tập trung ở ca này.
- Kiểm tra 1.152 bước Denver xác nhận OAT giảm từ `0,0009786734` xuống `0,0009784364` (`-0,02422%`). Cấu hình OAT đã khóa trước Fast Dev. Nguồn V14 và cấu hình hiệu lực có SHA trong evidence, cùng fingerprint và seed của V13.
- Fast Dev 4×2.016 cho V14 `0,0078624917` và V13 `0,0078625683`, giảm `0,00097%` nhờ Atlanta. Ba ca còn lại bằng điểm. V14 có inference trung bình `8,37 ms/bước`, RSS đỉnh `458,87 MiB`, tổng `547,8 s` và 0 hành động lỗi, 0 fallback.
- Validation 2×1.152 ngoài Fast Dev cho V14 `0,0052611291` và V13 `0,0052601441`, tăng `0,01873%`. Fairbanks 7 xấu hơn `0,04306%` do Carbon và Comfort tăng, Singapore 7 bằng điểm. Giữ V13 là ứng viên và lưu bản thử tại `results/task8_trial_archive/`. [Evidence Fast Dev và validation](../eval/evidence/task84_v14_oat_confirmation.json).

## 16. Task 9 (Hierarchical Economic MPC)

- Giai đoạn kiểm toán dùng V13 khóa tại `3e0a0fc`, Fairbanks và Phoenix trên hai quy mô tòa nhà training. Tách công tơ fan, chiller, boiler, heat pump và pump, cân bằng nhiệt bồn và đo tải gió tươi. Dùng các đối chứng vật lý có điều kiện để chọn cơ chế điều khiển đáng sàng lọc.
- V13 hoàn tất 4×720 bước, 0 hành động lỗi, 0 fallback, tổng thời gian episode 417,1 giây và RSS đỉnh 747,11 MiB. Ở Fairbanks, gas boiler chiếm 96,5% và 89,9% tổng điểm. Ở Phoenix, chiller chiếm 94,7% và 94,0%. Gió tươi ở sát mức tối thiểu cho lưu lượng đã cấp trên cả bốn ca. [Evidence kiểm toán](../eval/evidence/task90_v13_energy_headroom.json).
- Loại hướng chỉ lập lịch boiler vì ngay cả khi giữ nguyên nhiệt cấp, trả lại trạng thái bồn cuối kỳ và giả định bỏ hết điểm bơm, mức giảm tối đa ở Fairbanks 1 là 0,962%. Ngưỡng ở Fairbanks 2 là 1,099% và cần bỏ ít nhất 88,5% điểm bơm để đạt 1%, với gas đã tiết kiệm tối đa. Sàng lọc đúng một planner dự báo chuyển tải lạnh khi AHU đang chạy ở hai ca Phoenix.
- Sàng lọc ghép cặp hoàn tất. Phoenix 5 đạt `0,0125294744` và Phoenix 6 đạt `0,0087951041` ở cả hai cấu hình. Từng C/E/G, kWh theo thiết bị và biến thiên nhiệt tích trữ ròng khớp đối chứng. Cả 240 lượt lập kế hoạch giữ mục tiêu V13, 0 hành động lỗi và 0 fallback trên 1.440 bước thử. Tổng thời gian hai episode thử là 191,4 giây, RAM tiến trình đỉnh 744,29 MiB, inference trung bình 13,60 ms/bước.
- Giữ V13 sau khi cổng 1% không đạt. Fast Dev và validation chưa chạy cho Task 9. Bộ kiểm thử lịch sử `48/48` và kiểm thử liên quan `18/18` đạt, gồm kiểm toán công tơ, resume, V13 mock Kaggle, hash frozen baselines và split leakage. [Evidence sàng lọc](../eval/evidence/task91_v15_hot_screen.json).

## 17. Kết quả Kaggle Public Leaderboard đã xác nhận

Người dùng xác nhận năm điểm Public ngày 12/12/2026. **Physics V13 có điểm Public tốt nhất hiện tại trong các bản của dự án đã xác nhận.** Chưa có kết quả Private Leaderboard. [Evidence Kaggle](../eval/evidence/kaggle_public_leaderboard_2026-12-12.json).

| Submission | ID trong registry | Điểm Public |
|---|---|---:|
| Physics V13 | `v_13_physics` | `0.00941` |
| Physics V11 | `v_11_physics` | `0.00942` |
| V9 Plus | `v_9_plus` | `0.00943` |
| Hybrid Residual V1 | `hybrid_v9_plus_res_v1` | `0.00943` |
| Pure ML BC V3 | `ml_bc_v3` | `0.74668` |

## 18. Task 10 (Advanced Adaptive Nonlinear Economic MPC)

- Khóa đối chứng V13 tại `4ac5ebe`. SciPy 1.16.3 hoạt động trên Windows với Python 3.12.10 và NumPy 2.0.2. Không cần cài thêm bộ giải để chạy oracle.
- Giai đoạn 1 tối ưu trực tiếp các lệnh thiết bị trong 18 bước, dùng quỹ đạo V13 làm điểm khởi tạo. Đánh giá cả cửa sổ lẫn 72 bước chạy tiếp bằng V13 trên simulator. Bốn ca đã chốt theo hai quy mô 39/85 zone và hai khí hậu Fairbanks/Phoenix, chỉ thuộc `training_set`. Chi tiết giao thức và điều kiện mở giai đoạn online ở D-25.
- Đã hoàn tất bốn cặp với prefix và trạng thái nhiệt đầu khớp theo SHA-256. Hai nhánh cùng khởi tạo lại bộ điều khiển V13 tại thời điểm chuyển giao và tiếp tục trên trạng thái simulator của mỗi nhánh. Trung bình loss trong 18 bước giảm `3,912%`. Loss phần chạy tiếp tăng `0,596%`. Gộp cả 90 bước, loss trung bình từ `0,0826523763` xuống `0,0824368676`, giảm `0,261%`.

| Ca training | Giảm loss trong 18 bước | Giảm loss cả 90 bước |
|---|---:|---:|
| Fairbanks 1, 39 zone | 7,076% | 1,064% |
| Phoenix 5, 39 zone | 0,751% | −0,154% |
| Fairbanks 2, 85 zone | 1,532% | 0,352% |
| Phoenix 6, 85 zone | 0,843% | −0,304% |

- Bốn nghiệm đổi đủ 72 hành động can thiệp. Tổng cộng 4.032 bước simulator gồm prefix, 0 hành động lỗi và 0 fallback. Bốn lượt L-BFGS-B chạm giới hạn 24 vòng, dùng nghiệm cục bộ khả thi và chọn lại lịch ON/OFF của V13. Thời gian giải 2,12–21,09 giây mỗi cửa sổ, tổng thời gian phát lại kể cả giải 759,4 giây và RSS đỉnh 758,33 MiB.
- Dừng Task 10 tại giai đoạn oracle theo ngưỡng 1%. Bốn cặp là chẩn đoán training, với bồn cuối kỳ trùng và sai lệch điểm lưới nhiệt lớn nhất 0,049 K. Kiểm thử lịch sử `48/48` và kiểm thử liên quan `19/19` đạt. [Checkpoint, C/E/G và công tơ thiết bị](../eval/evidence/task100_oracle_screen.json).

## 19. Task 12 (Geometry-Aware Energy-Conserving Thermal Network)

- Khóa V13 ở `916bd6c` làm đối chứng. Kiểm toán hai thay đổi độc lập gồm tích phân liên zone đồng thời A và nhiệt dung tường ngoài từ hình học B. So sánh dự báo open-loop 1, 6, 12 và 36 bước với cùng trạng thái đầu và cùng forcing trong từng lane. Thí nghiệm chỉ dùng Fairbanks 1, Phoenix 6 và Denver 7 trong `training_set`.
- Hoàn tất kiểm toán. Với forcing đo được, MAE trung bình của V13 tại 1/6/12/36 bước là `0,1394/0,3081/0,5215/1,2207 K`. A hạ sai số cân bằng nhiệt tối đa từ `337,60 W` xuống `2,8e-8 W`, song MAE 36 bước tăng ở cả ba ca. B giảm MAE 36 bước tại Fairbanks `2,3975 → 2,3852 K`, Phoenix `0,6997 → 0,6887 K`, tăng tại Denver `0,5649 → 0,6058 K`. [Evidence dự báo](../eval/evidence/task120_open_loop.json).
- Mở một vòng sàng lọc điều khiển ngắn cho B trên ba ca. Khôi phục đúng prefix bằng V13, chuyển trạng thái observer/RLS nhân quả tại mốc tách, rồi điều khiển bằng mô hình nhiệt dung tường từ hình học 36 bước. Trung bình loss giảm ít nhất 1% mới xem xét vòng dài. Giữ nguyên ngưỡng và logic tìm hành động của V13.
- B đã hoàn tất ba cặp với branch khớp SHA-256, đổi hành động đầu tiên ở cả ba ca và có 0 hành động lỗi, 0 fallback. Loss giảm `0,02423%` tại Fairbanks, tăng `0,00303%` tại Phoenix và tăng `0,51346%` tại Denver. Loss trung bình `0,0475326615 → 0,0475239340`, giảm `0,01836%`. Comfort giảm trung bình `1,837e-5`, Energy tăng `5,074e-6` và Carbon tăng `4,568e-6`. [Evidence vòng kín](../eval/evidence/task122_wall_control.json).
- Kiểm toán dự báo mất `340,5 s`, vòng điều khiển mất `704,4 s` tính cả prefix. RSS đỉnh toàn đợt `744,41 MiB`. Kiểm thử lịch sử `48/48` và kiểm thử liên quan `22/22` đạt. Dừng trước benchmark dài, Fast Dev và validation. Giữ mã nguồn V13 và toàn bộ registry phiên bản nộp.

## 20. Task 13 (Multi-Timescale Physical Parameter Identification)

- Khóa baseline V13 tại `620e8d5`. Kiểm toán riêng đồng bộ sample nhiệt trễ với lịch sử action, sai số forcing và độ nhận dạng tham số. So sánh A hằng số thời gian của slab với B nhận dạng nhiều chân trời có ràng buộc. Toàn bộ dữ liệu nhận dạng lấy từ lịch sử observation hợp lệ và sổ nhiệt do V13 tính nhân quả.
- Hoàn tất sáu cửa sổ ở Fairbanks, Phoenix và Denver. Sau khi ghép đúng độ trễ, MAE sensor so với nhiệt độ simulator tương ứng ở cả sáu cửa sổ dưới `7,8e-6 K`. Ghép cùng timestamp cho `0,00356–0,03086 K`. MAE 36 bước cùng sổ nhiệt V13 là `0,668554 K` với V13, `0,659291 K` với A và `0,668201 K` với B.
- A chấp nhận `2/6` cập nhật. Cửa sổ Fairbanks bước 648 tăng trung vị thời hằng slab từ `1,383 h` lên `1,598 h` và giảm MAE 36 bước từ `0,392201 K` xuống `0,337331 K`. Phoenix cải thiện `0,000706 K`. B chấp nhận `1/6` cập nhật `G_am` tại Fairbanks bước 576, giảm MAE 36 bước `0,002118 K` và tăng MAE 1 bước `0,004005 K`. Tất cả đề xuất tại Denver giữ nguyên tham số sau kiểm tra.
- Trên đúng ba cửa sổ Task 12, MAE tải ngoài phần gió trước `Q_bias` là `38,53/36,20/27,60 W` cho Fairbanks/Phoenix/Denver. Khi tính cả `Q_bias` đóng băng, MAE là `198,76/273,43/177,95 W`. Sai lệch thiết bị/chiếu sáng bằng 0 trên ba cửa sổ. Sai lệch tải người là thành phần vật lý lớn nhất, còn reheat có MAE `7,63 W` tại Fairbanks và gần 0 ở hai ca còn lại. [Checkpoint, Jacobian và phân rã theo cửa sổ](../eval/evidence/task130_identification_replay.json).
- Dừng trước 720 bước do tín hiệu đáng kể tập trung ở một cửa sổ Fairbanks. Replay mất `347,9 s`, RSS đỉnh `745,89 MiB`, nhận dạng tốn tối đa `89,4 ms` mỗi lần gọi. Có 0 hành động lỗi và 0 fallback ở đối chứng. Kiểm thử lịch sử `48/48` và kiểm thử liên quan `27/27` đạt. Giữ V13.

## 21. Task 14 (Physics-Consistent Augmented State Observer)

- Đối chứng `24169fd`. Kiểm toán cách tái sử dụng innovation ở V13 và phân riêng giả thuyết sai lệch tồn kho nhiệt với tải ngoài kéo dài. Hai ablation giữ chung động học 3R3C và cùng lịch sử action. Phát lại trên sáu cửa sổ training Fairbanks/Phoenix/Denver, có phân loại chế độ HVAC và thời điểm chuyển chế độ.
- Chốt hai cửa sổ 36 bước trên mỗi ca `building_train_1/fairbanks_1`, `building_train_2/phoenix_6`, `building_train_1/denver_7`. Mốc thứ hai cách mốc Task 12 sáu giờ. Hai ablation bắt đầu warmup từ cùng một trạng thái V13 và tự cập nhật đến mốc chốt dự báo. Mỗi bộ quan sát dùng trạng thái ước lượng riêng tại mốc. Sổ điều khiển sau mốc chỉ dùng để chấm open-loop dưới cùng tác động.

| Chân trời (bước) | MAE V13 (K) | MAE A (K) | MAE B (K) |
|---:|---:|---:|---:|
| 1 | 0,056234 | 0,057028 | 0,165945 |
| 6 | 0,140587 | 0,142071 | 0,238238 |
| 12 | 0,264564 | 0,266688 | 0,339105 |
| 36 | 0,668554 | 0,673149 | 0,671733 |

- Mỗi cửa sổ có trọng số bằng nhau trong bảng. MAE innovation trước hiệu chỉnh trên 11.736 mẫu zone–bước là `0,024828/0,025350/0,103261 K` cho V13/A/B. Trong ba bước đầu sau khi HVAC đổi chế độ, MAE nhiệt độ hiện tại trên 917 mẫu lần lượt là `0,026916/0,026936/0,060538 K`.
- B giảm MAE 36 bước ở cả hai cửa sổ Denver, trung bình `43,19%`, đồng thời làm xấu trung bình ở Fairbanks `4,86%` và Phoenix `21,52%`. A tăng MAE trung bình ở cả bốn chân trời trong từng khí hậu. Hai ablation dừng ở cổng dự báo. V13 tiếp tục là ứng viên với Kaggle Public `0.00941`. Chưa đo loss vòng kín, Fast Dev, validation hoặc kết quả nhiệt cuối kỳ của ablation.
- Replay ba ca, gồm prefix, mất `447,87 s` với một worker và RSS đỉnh `748,91 MiB`. Giá trị p95 lớn nhất giữa các cửa sổ của bước cập nhật A và B lần lượt là `6,60 ms` và `7,04 ms`. V13 chạy `0` invalid action và `0` fallback. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `33/33`. [Evidence, cấu hình và checksum](../eval/evidence/task140_observer_replay.json).

## 22. Task 15 (Self-Consistent HVAC Inverse Model)

- Đối chứng `de69286`. Truy vết SAT, lưu lượng, damper, reheat và bơm từ lệnh V13 đến thiết bị và công tơ simulator. Chốt bốn ca training Fairbanks, Phoenix, Denver và Singapore. Audit phân biệt sai lệch nghịch đảo SAT với sai số thiết bị và lệch thời điểm công tơ.
- Audit hoàn tất `4×36` bước, một worker, seed `42/17321`. Không có bão hòa tổng lưu lượng ở `727` lượt AHU đang chạy. Fairbanks có `136/1404` damper mở hết, `52/1311` lượt gia nhiệt chạm giới hạn nhiệt độ xả và MAE tải reheat yêu cầu so với cấp thực tế `8,18 W` trên VAV có yêu cầu sưởi. Phoenix và Singapore luôn ở SAT tối thiểu và áp suất sàn trong các cửa sổ đo. Denver có `15/115` lượt lệch SAT seed trên `0,05 K`, lớn nhất `0,388 K`. Đây là cơ sở mở vòng ngắn A. Dừng B vì thiếu cơ hội từ giới hạn chung. [Evidence audit](../eval/evidence/task150_hvac_device_audit.json).
- Bốn cặp A so với V13 khớp hash đầu kỳ và điểm audit ở nhánh đối chứng. Mỗi cặp chạy 36 bước thử và 72 bước với V13 tiếp quản theo lịch sử riêng của nhánh. A đổi cả `36/36` action thử tại Denver và `0/108` action thử ở ba ca còn lại. C/E/G và trạng thái nhiệt cuối kỳ của Fairbanks, Phoenix và Singapore khớp V13.
- Denver giảm loss `0,3478%` trong 36 bước. Tính cả chạy tiếp, loss giảm `0,10786%`. Thay đổi trung bình C/E/G trên 108 bước lần lượt là `−2,873e−7 / −1,986e−7 / −4,783e−8`. Nhánh A giữ thêm `0,14504 kWh` trong lưới nhiệt và thermal mass cuối kỳ. Sau phần phạt nhiệt cuối kỳ, loss Denver tăng `0,40797%`. Tỷ lệ tăng loss theo chẩn đoán này dùng giá cuối kỳ và làm lạnh làm hướng tải chính.
- Loss thực đo trung bình trên bốn cặp là `0,0259282816 → 0,0259281482`, giảm `0,0005146%`. Sau phần phạt nhiệt cuối kỳ, loss tăng `0,0019465%`. Giữ V13 với Kaggle Public `0.00941`. Chưa chạy 720/1152, Fast Dev hoặc validation. [Evidence vòng kín](../eval/evidence/task151_hvac_inverse_short.json).
- Audit mất `462,41 s`, tám nhánh vòng kín mất `991,24 s` tính chung prefix và continuation, RSS đỉnh `750,52 MiB`. Có `0` hành động lỗi và `0` fallback. Ở Phoenix, p95 thời gian policy trong cửa sổ tăng từ `74,92 ms` lên `239,49 ms` dù action khớp V13. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `39/39`. Cả hai checkpoint giữ nguyên SHA khi chạy resume.

## 23. Task 16 (Candidate-Independent Terminal Energy Valuation)

- Đối chứng `02b5445`. Tái hiện bằng unit test việc một hàng ứng viên nhân bản làm đổi định giá các hàng V13 cũ. Bản thử thay nhiệt độ hồi gió trung bình chung bằng trung bình riêng từng hàng, với giả định lưu lượng thông gió cuối kỳ bằng nhau giữa các zone trong AHU. Đo ảnh hưởng trên cùng trạng thái V13 trước khi cân nhắc thay đổi điều khiển.
- Bốn cửa sổ Denver/Atlanta mới có `0/15.235` hàng đổi phân loại free cooling và `0/144` bước đổi action shadow. Ca Fairbanks gần ngưỡng xếp cả `2.001/2.001` hàng vào free cooling ở cả hai cách tính. Trong sáu cửa sổ, tổng cộng `19.099` hàng qua định giá, `1.481` lượt xếp hạng và `216` bước action shadow. Chênh terminal credit tối đa bằng 0, các tập ứng viên sau pruning khớp và không có lượt đổi thứ hạng, bật/tắt hoặc action do thay định giá.
- Đối chiếu lại cửa sổ Task 15 với hash prefix, trạng thái đầu/cuối và C/E/G đã lưu. HVAC inverse đổi `20/36` action shadow so với V13. Trên cùng tập ứng viên HVAC inverse, thay định giá theo hàng đổi `0/36` action. Kết quả chỉ áp dụng cho các trạng thái của tuyến V13. Giữ V13 và kết thúc vòng Physics. [Evidence](../eval/evidence/task160_terminal_valuation_audit.json) · [Technical Report](../../reports/PHYSICS_TECHNICAL_REPORT.md).
- Audit mất `518,20 s` gồm prefix, RSS đỉnh `753,52 MiB`, `0` invalid action và `0` fallback. Hai bộ kiểm thử đạt `48/48` và `42/42`. Resume không chạy lại ca nào và giữ nguyên SHA-256. Chưa mở vòng kín, continuation, benchmark 720/1152, Fast Dev hoặc validation.

## 24. Task 17 (Independent Pure Physics Research — Research & Design Only)

- **Phạm vi:** Nghiên cứu độc lập từ nguyên lý nhiệt động lực học & điều khiển tối ưu thuần Physics (không ML/DL/RL), bắt đầu từ mốc `054e7e24ab6d8446e8ba12060622dad04c94ab86`. Không chỉnh sửa baseline, simulator, reward hay registry; không chạm `strict_final_ood`; chưa triển khai controller mới.
- **Kiểm toán vật lý định lượng trên `training_set` (chỉ để chẩn đoán giả thuyết):**
  - *Pháp y V13 (6 ca × 720 bước):* Phát hiện nút thắt cấu trúc lớn nhất nằm ngoài không gian tìm kiếm Always-ON của Tasks 8–16: ràng buộc sàn thông gió khi AHU ON (`d_min=0.10, P_min=200 Pa, r_max=0.70`) ép xả **`1.053,8 kWh`** (`19,67%` nhiệt hữu ích, `57,2%` zone-steps ở `d_min`) trên `b2/fairbanks_2`, **`85,7 kWh`** (`4,08%`) trên `b1/fairbanks_1`, và **`103,2 kWh`** (`137,6%` nhiệt hữu ích) trên `b1/denver_7`. Đồng thời sáng Thứ Hai `b2/fairbanks_2`, `room_26` nguội xuống `1,75°C` (`04:00`), vào preheat muộn lúc `05:00`, bão hòa thủy lực `100%` (`P≈710 Pa`), và tụt **`15,57°C` (`-5,28 K`) lúc `06:00`**, gây **`6,20%`** tổng điểm 720 bước là comfort loss cùng `18,29%` gas preheat ở occupancy bằng 0.
  - *Cận dưới MILP chu kỳ chính xác (HiGHS, 12 bước tuần hoàn):* Trên AHU 10 zone cân bằng (`5 perim / 5 core`), bật/tắt chu kỳ giảm chi phí **`-13,12%`** ở `-25°C`, **`-24,81%`** ở `-15°C`, **`-34,57%`** ở `-10°C`, **`-62,03%`** ở `0°C`, và tự động chọn `100% ON` (`0,00%`) ở `8p/2c -25°C` hoặc khí hậu nóng.
  - *Cận trên LP 72h trữ nhiệt ngày–đêm (hiệu chuẩn đúng `UA_ext/C_ext/C_mass/G_cp` của `FiniteDifferenceSolver` với parity tồn kho cuối kỳ):* Chứng minh trữ nhiệt ngày–đêm trên lõi có trần lý thuyết chỉ **`0,15%`** (`phoenix_5`), **`0,20%`** (`singapore_8`) và **`0,76%`** (`phoenix_6`) — bác bỏ H3 làm hướng chính.
- **Kết quả sàng lọc 6 giả thuyết (`D-31`):**
  - **Chọn 2 hướng bổ trợ nhau (`SHE-MPC`):** **H1** (*Switched Hybrid Economic MPC + Anti-Phase AHU ON/OFF Duty-Cycling*) và **H2** (*Exact 3R3C Forward-Reachability & Pontryagin Bang-Bang Preheat + Extended Free-Drift Pooled ID*).
  - **Loại / gộp 4 hướng:** H3 (trần LP `<0,76%`), H4 (Monolithic MILP quá chậm `0,5–15 s/step`), H5 (Standalone MHE `<0,2%`, chỉ giữ phần Pooled Free-Drift ID làm bộ hỗ trợ cho H2), H6 (Shoulder TDM, gộp vào H1).
- **Deliverables hoàn tất tại `ml_rl/docs/task17/`:** `PHYSICS_AUDIT.md`, `RESEARCH_HYPOTHESES.md`, `MATHEMATICAL_FORMULATION.md`, `IMPLEMENTATION_PLAN.md`, `EXPERIMENTAL_PROTOCOL.md`.
- **Trạng thái:** Đã hoàn tất chỉnh sửa bắt buộc ở Task 18.0 (`66ee6df`) và chuyển sang kiểm chứng thực nghiệm Task 18.

## 25. Task 18 (V22 SHE-MPC Implementation & Early-Stopping Ablation Verification)

- **Task 18.0 (`66ee6df`):** Lưu trữ tái lập script kiểm toán [`task17_audit_archive.py`](../eval/task17_audit_archive.py) và evidence [`task17_physics_audit_archive.json`](../eval/evidence/task17_physics_audit_archive.json) cho đủ 7 kịch bản V13 × 720 bước, 6 ca MILP đơn giản hóa (`HiGHS Status 7 Optimal`, `mip_gap <= 0,00199`, `residual <= 1,3e-7`), 6 ca LP 72h (`Status 7 Optimal`, `residual <= 2,93e-5`). Phân tách chính xác làm lạnh lõi hữu ích (`T_z >= 296,5 K`) với làm lạnh thừa (`T_z < 296,5 K`): `b1/denver_7` có `51,5 kWh` (`49,9%`) là làm lạnh hữu ích và `51,7 kWh` làm lạnh thừa; `b2/fairbanks_2` có `918,6 kWh` (`87,2%`) làm lạnh thừa và `135,2 kWh` hữu ích. Cập nhật đồng bộ cả 5 tài liệu Task 17 với tên ứng viên `V22 SHE-MPC`.
- **Gate P0 (`ml_rl/eval/task18_v22_she_mpc.py`, `ml_rl/tests/test_task18_v22_she_mpc.py`):** Khóa nguyên `v_13_physics.py` (`3eabc07c...`); `48/48` regression lịch sử + `7/7` unit tests mới PASS (parity `0,0` tuyệt đối khi tắt cả 4 cờ, sensitivity hậu-ON từng cột khác perturb đồng thời, bảo toàn năng lượng bồn boiler, định giá terminal bất đối xứng không triệt tiêu, coast abort 2 biên, H2 midnight wrap/holiday/start-of-step $T_w$/infeasible-start); `0` invalid actions, `0` fallbacks.
- **Task 18.1 — Short Screen `H1-only` (4 cửa sổ × `36 active + 72 continuation` không reset observer, [`task181_h1_short_screen.json`](../eval/evidence/task181_h1_short_screen.json)):**
  - Kết quả: **`0/4` ca cải thiện** — `b2_fb2_occ = 0,000%` (`1.295/1.296` chu kỳ bị loại bất khả thi), `b1_fb1_tue = 0,000%` (`576/576` bị loại), `b1_phx5_occ = 0,000%`, `b1_den7_occ = -3,920%` (cả official lẫn terminal-adjusted; `ahu_on` giảm `82,87% -> 78,01%`, tiết kiệm `Δ(E+G) = -9,73e-7` nhưng `8/14` lần abort gây `ΔC = +2,36e-5`, gấp `24×` phần tiết kiệm). Mean `-0,018%`, runtime `mean/p95/max = 67,75 / 124,20 / 236,81 ms` (`> 25 ms`), Peak RSS `747,24 MiB`.
  - Chẩn đoán vật lý tại `b2/fairbanks_2` (`step 336`, `10:00` ổn định): các phòng góc diện tích nhỏ có độ sụt 1 bước OFF chia độ nhạy 3R3C thực tế lên tới **`3,39–6,09 K > 3,0 K`** (rộng hơn toàn bộ dải tiện nghi `[294, 297 K]`), khiến ngay cả `M = 1` bất khả thi về mặt vật lý trên `8/9` AHU (đối lập với MILP đơn giản hóa gộp đồng nhất `50 m²`). **Dừng sớm H1 và loại Anti-Phase (Task 18.3).**
- **Task 18.2 — Short Screen `H2-only` (`she_pooled_id = 0`, 4 cửa sổ `23:00→06:00` + `3h` continuation `06:00→09:00` không reset observer):**
  - Lần chạy v1 ([`task182_h2_short_screen.json`](../eval/evidence/task182_h2_short_screen.json)): `b2_fb2_mon_pre = +6,449%`, `b1_fb1_tue_pre = -0,902%` (`-1,140%` adj), `b1_phx5_mon_pre = 0,000%`, lộ lỗi thiếu tempering trong rollout H2 làm Denver prewarm bồn `+14 K` (`-439%`).
  - Lần chạy v2 sau sửa tempering + boiler JIT + vectorize ([`task182_h2_short_screen_v2.json`](../eval/evidence/task182_h2_short_screen_v2.json)): `b1_den7_mon_pre = 0,000%` (`5,48 ms`), `b1_phx5_mon_pre = 0,000%` (`6,76 ms`), **`b2_fb2_mon_pre = +3,972%`** (cả official lẫn adjusted; `ΔC = -0,00442`, continuation `+23,72%`), nhưng **`b1_fb1_tue_pre = -2,316%`** (`ΔC = -0,000109` bị lấn át `10,7×` bởi preheat `Δ(E+G) = +0,001169`). Mean 4 cửa sổ chỉ **`+0,700%`** (`< 1,0%`, chỉ `1/4` ca cải thiện thuộc 1 khí hậu, runtime đêm `mean/p95/max = 98,37 / 196,42 / 408,52 ms`, Peak RSS `746,88 MiB`). **Dừng sớm H2 và loại Pooled ID (Task 18.3).**
- **Kết luận cuối Task 18:** Không mở Stage 1A/1B, `fast_dev` hay `validation_set`; không đóng gói `v_22_physics.py`, không sửa registry. **Giữ nguyên `v_13_physics.py` (`Kaggle Public 0.00941`)** làm bản nộp chính thức cuối cùng của nhánh Physics.
