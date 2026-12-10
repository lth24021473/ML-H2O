# Submissions Directory

Thư mục này lưu trữ toàn bộ các phiên bản policy cho cuộc thi **NeurIPS 2026 Smart Buildings Foundation Model Competition**, được phân loại theo **thuật toán thực sự triển khai** và quản lý tập trung qua [`registry.json`](registry.json).

## 1. Cấu trúc thư mục

```text
submissions/
├── __init__.py                        # Export unified registry & resolver API
├── registry.py                        # Loader/validator nghiêm ngặt (không fallback âm thầm)
├── registry.json                      # Nguồn quản lý duy nhất: path, metadata, SHA-256, benchmark, Best trackers
├── README.md
├── physics/
│   └── adaptive_empc/                 # 100% Physics-based Control (V1–V7 và V9)
│       ├── v_1.py .. v_7.py
│       └── v_9.py
├── hybrid/
│   └── physics_ml/                    # Hybrid Physics EMPC + Offline Supervised ML (V8 và V10)
│       ├── v_8.py                     # V8-ML: V7 + 3 model ML offline (OAT Ridge, Residual Ridge, Value MLP)
│       └── v_10.py                    # V10: V9 + trọng số ML của V8 (mặc định chỉ bật OAT Ridge ở nhánh tích lạnh)
├── machine_learning/
│   └── imitation_learning/            # Standalone Pure-ML Policies (không gọi Physics Controller)
│       ├── ml_bc_v1.py                # DeepSets BC V1 (78.377 params, thuần NumPy, Frozen ML Baseline, Fast Dev 0.090993)
│       ├── ml_bc_v2.py                # DeepSets BC V2 (78.377 params, 10x continuous loss-balanced, Frozen ML Baseline, Fast Dev 0.020209)
│       └── ml_bc_v3.py                # DeepSets BC V3 (78.377 params, Safe DAgger R2 + Comfort-Aware BC, Fast Dev 0.012549, Experimental)
└── experiments/
    ├── v8_mixing/                     # Bản lưu trữ lịch sử V8-mixing (thuần vật lý, sửa phép trộn gió hồi)
    │   └── v_8_mixing.py
    └── v9_thermal_storage/            # 7 biến thể thử nghiệm phát triển V9
        ├── v_9_bank.py
        ├── v_9_model.py
        ├── v_9_night.py
        ├── v_9_pulse.py
        ├── v_9_schedule.py
        ├── v_9_temper.py
        └── v_9_water.py
```

Nhánh `reinforcement_learning/` sẽ được tạo khi triển khai policy RL độc lập ở giai đoạn tiếp theo (không tạo thư mục rỗng trước).

## 2. Phân biệt rõ hai phiên bản V8

- **`v_8`** (`submissions/hybrid/physics_ml/v_8.py`, alias `v8_ml`): Bản **Hybrid Offline ML + Physics EMPC** (commit `167c0032`, SHA-256 `b14a28e5...`), xây trên nền `v_7`, **không** có bản vá trộn gió hồi theo lưu lượng từng ứng viên.
- **`v_8_mixing`** (`submissions/experiments/v8_mixing/v_8_mixing.py`, trạng thái `Archived`): Bản **Physics-only** sửa phép trộn gió hồi, được khôi phục nguyên bản từ git blob `2d604ed1...` (SHA-256 `cc236fd9...` khớp với `results/v8_mixing/manifest.json`) để giữ khả năng tái lập kiểm thử lịch sử (`tools/test_v8_mixing.py`).

## 3. Quy ước đặt tên phiên bản mới

- **Không đổi tên lịch sử `v_1` .. `v_10`.**
- Các policy ML/RL mới dùng tiền tố theo hướng nghiên cứu để tránh xung đột với nhánh Physics:
  - Machine Learning (Supervised / Imitation): `ml_<method>_v<N>.py` (ví dụ `ml_bc_v1.py`)
  - Reinforcement Learning: `rl_<method>_v<N>.py` (ví dụ `rl_iql_v1.py`, `rl_ppo_v1.py`)
  - Hybrid mới (sau khi hai nhánh đủ chín): `hyb_<method>_v<N>.py`

## 4. Cách tra cứu & chạy đánh giá

Toàn bộ evaluator (`smart_buildings/evaluate.py`), benchmark (`tools/benchmark_versions.py`) và test sử dụng chung `submissions/registry.py`:

```bash
# Đánh giá chính thức qua evaluate.py (tự động nhận diện mọi policy trong registry.json)
python -m smart_buildings.evaluate --policies v_9 --buildings building_train_8 --weathers atlanta_1 --steps 288

# Chạy benchmark ghép cặp (hỗ trợ cả ID lịch sử v_1..v_10 và alias v8_ml, v10_oat_bank...)
python tools/benchmark_versions.py --policies v_7 v_9 v_10 --scenarios building_train_8/atlanta_1 --steps 288 --workers 1 --output results/smoke_test
```

## 5. Quy tắc `best_trackers`

Các mốc `best_physics`, `best_ml`, `best_rl`, `best_hybrid`, `best_overall` trong `registry.json` chỉ được gán `policy_id` sau khi có kết quả benchmark đầy đủ **30 kịch bản × 8.640 bước** trên cùng quy chuẩn đánh giá. Không suy diễn điểm Kaggle từ kết quả mô phỏng local.
