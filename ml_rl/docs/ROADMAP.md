# Lộ trình phát triển ML/RL độc lập (`ml_rl/`)

Lộ trình nghiên cứu đã thống nhất cho nhánh `ML_RL` (tách biệt với nhánh Physics, hướng tới kết hợp Hybrid sau khi cả hai đạt hiệu quả độc lập).

---

## Tổng quan các giai đoạn

| Giai đoạn | Task | Mục tiêu chính | Trạng thái |
|---|---|---|---|
| **Giai đoạn 0** | Task 0.1 | Tổ chức lại `submissions/`, chuẩn hóa `registry.json` & sửa tương thích đường dẫn | **HOÀN THÀNH** (`8c73790`, `10b78cf`) |
| **Giai đoạn 0** | Task 0.2 | Hạ tầng thực nghiệm `ml_rl/`, phân chia 6 tầng dữ liệu, kiểm tra leakage, `ExperimentLogger`, khóa 4 frozen baselines & Fast Dev Benchmark (4×2016) | **HOÀN THÀNH** (`005962f`, `83ba719`, `e7b49d8`) |
| **Giai đoạn 0** | Task 0.3 | Scale-free Observation Representation (`25/12/22/20` + graph), `HybridActionCodec`, `SmartBuildingMLRLEnv` wrapper & tài liệu Feature/Action Contract | **HOÀN THÀNH** (`d897343`, `0cd8dc6`, `9ae8675`) |
| **Giai đoạn 1** | Task 0.4 | Offline Dataset Collection Pipeline (zero-pickle NPZ, atomic write, SHA-256, resume, leakage guard, controlled exploration, validator, streaming reader) & Pilot 5×288 | **HOÀN THÀNH** (`b4f05dc`) |
| **Giai đoạn 1** | **Task 1.1** | Official Expert Dataset Collection. Thu `train_bc_v9_7d` từ 20 kịch bản `training_set`, frozen `v_9`, 2.016 bước/episode; kiểm tra integrity, provenance và coverage, xuất evidence JSON. | **HOÀN THÀNH** (40.320 transitions, validator PASS) |
| **Giai đoạn 1** | Task 1.2 | Dataset Validation & Training Preparation. Grouped building split (`val=b4`, 4-fold LOBO), lazy `BCDataLoader`, class-weighted + active-masked Huber loss, streaming metrics & đặc tả `ml_bc_v1` (78.377 params). | **HOÀN THÀNH** (`4a4acb9`, `b954dab`) |
| **Giai đoạn 2** | **Task 2.1** | Train DeepSets Behavior Cloning (`ml_bc_v1`). Cài `torch==2.6.0+cpu`, sửa chuẩn hóa loss theo `valid_count`, huấn luyện `ml_bc_v1_train_seed42` (early stop ep 12, `best_epoch=4`, `val_loss=0.176197`), kiểm chứng smoke closed-loop. | **HOÀN THÀNH** (`b954dab`, `244ed89`) |
| **Giai đoạn 2** | **Task 2.2** | Export NumPy, Benchmark & First ML Submission. Xuất `ml_bc_v1.py` tự chứa (parity <= `2.86e-6`, 0 torch/ml_rl), switching diagnostics, Fast Dev 4×2016 (`0.090993`, dừng mở rộng `validation_set` do lỗi comfort `-6.9K..-7.9K`), Fairbanks analysis, đăng ký `registry.json` (`Experimental`, `NOT_READY_FOR_TRIAL_SUBMISSION`). | **HOÀN THÀNH** (114/114 tests PASS) |
| **Giai đoạn 3** | **Task 3.1** | Khắc phục lỗi closed-loop comfort của BC V1 (`ml_bc_v2`): chẩn đoán thay thế action group, cân bằng loss `5×/10×`, DAgger đồng bộ `v_9` (`pilot_4` + `round1` 15×1152 trên `{b1,b2,b5}`), đóng gói `ml_bc_v2.py` (Fast Dev `0.020209`, **-77.8%** vs V1, **3.75×** tốt hơn `pid_water`, PASS G1–G3, STRICT FAIL G4 → `NOT_READY_FOR_TRIAL_SUBMISSION`). | **HOÀN THÀNH** (119/119 tests PASS) |
| **Giai đoạn 3** | **Task 3.2** | Safe-Intervention DAgger Round 2 (preheat/boiler/hysteresis + raw Kelvin margins trên `{b1,b2,b5}`) + Causal Comfort-Aware Weighting (`ml_bc_v3.py`, Fast Dev **`0.012549`**, **-86.2%** vs V1, **-37.9%** vs V2, **6.04×** tốt hơn `pid_water`, `C=0.004207`, `occ_viol=63.57%`; PASS G1–G3, STRICT FAIL G4 tại `63.57% vs <55%` & `16` bước Atlanta `>5K` → `NOT_READY_FOR_TRIAL_SUBMISSION`). | **HOÀN THÀNH** (124/124 tests PASS) |
| **Giai đoạn 4** | **Task 4.1** *(Tiếp theo)* | Offline Reinforcement Learning (IQL / AWR khởi tạo từ `ml_bc_v3` trên tập expert + Safe DAgger Round 2) tối ưu return đa bước để xóa 16 bước lạnh Atlanta & đưa `occ_viol < 55%`, vượt trọn vẹn G4 + G5 (`validation_set` 10×2016) và kiểm chứng `dev_ood`. | **CHỜ PHÊ DUYỆT** |
| **Giai đoạn 4** | Task 4.2 | Thử Online RL hoặc DAgger khi kết quả và tài nguyên phù hợp. | Chưa bắt đầu |
| **Giai đoạn 5** | Task 5.1 | Final Evaluation. Kiểm chứng trên `dev_ood`, chạy benchmark đầy đủ và đánh giá `strict_final_ood` đúng một lần tại mốc cuối. | Chưa bắt đầu |

---

## Nguyên tắc mở rộng giữa các giai đoạn

1. Chia từng bước thành task nhỏ có tiêu chí nghiệm thu rõ ràng và dừng review sau mỗi task.
2. Mọi bước thu thập dữ liệu, benchmark và huấn luyện dài phải có **checkpoint + `--resume`** để chuyển giao mượt giữa các AI Coding Agent.
3. Không chuyển sang Offline RL / Online RL nếu chưa có Behavior Cloning baseline độc lập chạy ổn định closed-loop trên `fast_dev` (không NaN/Inf, không nổ comfort loss, giữ hành động hợp lệ trên mọi quy mô tòa nhà).
4. Chỉ mở khóa `strict_final_ood` đúng một lần tại mốc nghiệm thu cuối (Task 5.1), không bao giờ dùng để chọn model hay tinh chỉnh hyperparameter.
5. Submission ML đầu tiên có thể đóng gói ở Task 2.2. Task 1.1 dừng ở nghiệm thu dataset trước khi chuyển giai đoạn.
