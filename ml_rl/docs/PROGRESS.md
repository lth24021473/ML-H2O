# Tiến độ thực hiện (`ml_rl/` — Branch `ML_RL`)

Cập nhật lần cuối: `2026-12-10` | Branch: `ML_RL` | Trạng thái test tổng: **92/92 PASS** (`48 tools/` + `44 ml_rl/tests/`).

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
- **Phát hiện khoa học:** 24 giờ đầu của 4 dải pilot rơi vào cuối tuần/ngày lễ (`comfort_mode_step_rate = 0%`, `ahu_on_rate = 1.28%`) → tập huấn luyện BC chính thức bắt buộc dùng tối thiểu **7 ngày (`2.016` bước/episode)** và loss có **class-weighted BCE + active-masked continuous loss**.

---

## 4. Trạng thái hiện tại

- **Task hoàn thành gần nhất:** Task 0.4 (`b4f05dc`) + bổ sung hệ thống tài liệu bàn giao đa-agent.
- **Task tiếp theo đang chờ người dùng phê duyệt:** **Task 1.1 — Official 7-Day Expert Dataset Collection (`20×2016`) & Scale-Free Behavior Cloning Baseline (`ml_bc_v1`)**.
