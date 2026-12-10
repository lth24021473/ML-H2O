# `ml_rl/` — Independent ML/RL Research Track

Thư mục này chứa hạ tầng nghiên cứu độc lập cho hướng **Machine Learning & Reinforcement Learning** trong cuộc thi **NeurIPS 2026 Smart Buildings Foundation Model Competition** (tách biệt hoàn toàn với pipeline `ml/` cũ của V8/V10 và nhánh Physics).

## 1. Cấu trúc hiện tại (Task 0.2 – 2.2)

```text
ml_rl/
├── __init__.py
├── README.md
├── configs/
│   ├── bc_v1_training.yaml        # Cấu hình kiến trúc ml_bc_v1 (78.377 params) & huấn luyện PyTorch CPU
│   ├── collection_defaults.yaml   # Cấu hình thu thập offline dataset, ngưỡng RAM động, pilot/expert presets
│   ├── experiment_defaults.yaml   # Tham số chuẩn, seed, ngưỡng an toàn RAM
│   ├── splits.yaml                # Phân chia 6 tầng dữ liệu + kiểm soát chống rò rỉ
│   └── frozen_baselines.json      # Khóa mốc pid_water, v_7, v_9, v_10 (SHA-256 + commit)
├── data/
│   ├── __init__.py
│   ├── schema.py                  # EpisodeTrajectory (T+1 obs, T actions/outcomes), kiểm tra căn chỉnh
│   ├── storage.py                 # Lưu NPZ nén zero-pickle, atomic write, SHA-256 & manifest resume
│   ├── collector.py               # Thu thập 1-worker, teacher governance, controlled exploration
│   ├── validator.py               # Xác minh toàn vẹn, chống rò rỉ & thống kê phân phối dataset
│   └── dataset.py                 # Trình đọc streaming (không load hết vào RAM), padded & graph batching
├── docs/
│   ├── BC_V1_ARCHITECTURE_AND_TRAINING_SPEC.md  # Đặc tả DeepSets BC V1 (ml_bc_v1) & giao thức huấn luyện
│   ├── DECISIONS.md                    # Các quyết định kỹ thuật cốt lõi và lý do
│   ├── FEATURE_AND_ACTION_CONTRACT.md  # Đặc tả Feature Contract, Action Codec & Wrapper
│   ├── HANDOFF.md                      # Trạng thái bàn giao tức thì giữa các AI Coding Agent
│   ├── PROGRESS.md                     # Tiến độ, kết quả test, mốc baseline & commit SHA
│   └── ROADMAP.md                      # Lộ trình nghiên cứu ML/RL độc lập
├── envs/
│   ├── __init__.py
│   ├── action_codec.py            # Codec hành động hybrid theo thiết bị (metadata-driven)
│   ├── representation.py          # Biểu diễn observation nhân quả, scale-free, đồ thị zone (v3)
│   └── wrapper.py                 # Wrapper thống nhất cho BC, Offline RL & Online RL
├── training/
│   ├── __init__.py
│   ├── splits.py                  # Grouped building split (val=b4, LOBO) & training-only class weights
│   ├── dataloader.py              # Lazy BCDataLoader, chống target leakage, deterministic shuffle
│   ├── losses.py                  # Reference NumPy BC loss (valid-count normalized active/inactive Huber + BCE)
│   ├── losses_torch.py            # Differentiable PyTorch BC loss (parity < 1e-5 với NumPy reference)
│   ├── metrics.py                 # Streaming imitation metrics (bal-acc, F1, transition, active MAE, slices)
│   ├── model_bc_v1.py             # Scale-free Hierarchical DeepSets ml_bc_v1 (78.377 params, zero Physics)
│   ├── train_bc.py                # Reproducible PyTorch CPU trainer với atomic checkpoint & exact --resume
│   └── inference_torch.py         # Experimental PyTorch TransferPolicy adapter (causal history, zero Physics)
├── export/
│   ├── __init__.py
│   ├── numpy_bc_v1.py             # Pure-NumPy exporter & inference engine (float32, parity <= 2.86e-6)
│   └── build_submission.py        # Trình đóng gói single-file ml_bc_v1.py tự chứa (zlib+base64 weights)
├── experiments/
│   ├── __init__.py
│   └── logger.py                  # ExperimentLogger tái lập, không ghi đè, hỗ trợ resume
├── eval/
│   ├── __init__.py
│   ├── evidence/
│   │   ├── task02_fast_dev_baselines.json     # Bằng chứng tổng hợp Fast Dev 4x7d
│   │   ├── task04_pilot_dataset_evidence.json # Bằng chứng pilot collection 5x288
│   │   ├── task11_train_bc_v9_7d.json         # Evidence dataset Expert 20x2016
│   │   ├── task12_bc_training_prep.json       # Evidence split manifest, class weights & DataLoader RAM
│   │   ├── task21_ml_bc_v1_training.json      # Evidence huấn luyện ml_bc_v1 (pilot + official + smoke)
│   │   └── task22_ml_bc_v1_export_and_eval.json # Evidence export NumPy, switching, Fast Dev 4x2016 & Fairbanks
│   ├── splits.py                  # Trình nạp split, kiểm tra leakage & sinh procedural
│   └── benchmark.py               # Benchmark 1-worker theo dõi peak RAM, hỗ trợ resume
└── tests/
    ├── __init__.py
    ├── test_logger.py
    ├── test_splits_leakage.py
    ├── test_resume_benchmark.py
    ├── test_frozen_baselines.py
    ├── test_representation_and_codec.py
    ├── test_wrapper_integration.py
    ├── test_dataset_schema.py
    ├── test_dataset_storage.py
    ├── test_dataset_collector.py
    ├── test_dataset_leakage.py
    ├── test_dataset_integration.py
    ├── test_training_prep.py
    ├── test_bc_v1_training.py
    └── test_ml_bc_v1_export_and_submission.py
```

## 2. Quy chuẩn 6 tầng tập dữ liệu (`configs/splits.yaml`)

1. **`training_set`** (20 kịch bản công khai trên `b1, b2, b4, b5`; dải seed procedural `1000..1999` dành cho mở rộng): Dùng để thu thập dữ liệu offline và huấn luyện model.
2. **`fast_dev`** (4 kịch bản × 2.016 bước = 7 ngày trên `b7, b8`, phủ 4 khí hậu: lạnh, nóng khô, nóng ẩm, chuyển mùa): Sàng lọc nhanh. **Không bao giờ dùng làm final test hay so sánh trực tiếp với điểm 30 ngày.**
3. **`validation_set`** (10 kịch bản trên `b7, b8`, tách biệt 100% về tòa nhà và cửa sổ thời tiết so với `training_set`): Chọn mô hình và tinh chỉnh hyperparameter.
4. **`dev_ood`** (6 kịch bản tách rõ 3 trục: `building_generalization`, `weather_generalization`, `combined_generalization` với seed `5101..5102` + `minneapolis`): Chẩn đoán khả năng tổng quát hóa trong lúc phát triển.
5. **`strict_final_ood`** (8 kịch bản khóa cứng với seed `9502, 9504, 9505, 9506` đã xác minh hợp lệ diện tích sàn + dải thời tiết không trùng bất kỳ tập nào khác): **Tuyệt đối không dùng để train hay tune.** Chỉ chạy ở mốc nghiệm thu cuối.
6. **`full_official_training_benchmark`** (30 kịch bản × 8.640 bước khớp `smart_buildings/training_set.yaml`): Điểm benchmark đầy đủ so sánh với `score_leaderboard.py`.

Thiết bị **ASHP** (`AirSourceHeatPump`) được tách riêng vào `stress_tests.ashp_plant_shift` vì `scenario_generator.py` chính thức chỉ sinh `Boiler`.

## 3. Chạy nhanh

```bash
# Kiểm tra toàn bộ unit tests của ml_rl/
python -m unittest discover -s ml_rl/tests -p "test_*.py" -v

# Chạy Fast Development Benchmark (1 worker, hỗ trợ --resume)
python -m ml_rl.eval.benchmark \
    --experiment-id fast_dev_baselines_v1 \
    --split fast_dev \
    --policies pid_water v_7 v_9 v_10 \
    --steps 2016 \
    --workers 1 \
    --output-dir results/ml_rl_experiments/fast_dev_baselines_v1
```

## 4. Thu thập Expert Dataset chính thức

Preset `expert_7d` dùng frozen `v_9` trên đúng 20 kịch bản từ `training_set`. Mỗi episode chạy 2.016 bước, seed occupancy 17321 và seed ngẫu nhiên 42. Collector lưu từng episode, chạy một worker và xác minh checksum trước khi skip khi resume.

Dataset `train_bc_v9_7d` đã được xác minh đạt 40.320 transitions. Tệp tổng hợp [Task 1.1 evidence](eval/evidence/task11_train_bc_v9_7d.json) lưu checksum và thống kê; các episode NPZ nằm trong `results/ml_rl_datasets/train_bc_v9_7d/`.

```powershell
.\.venv\Scripts\python.exe -m ml_rl.data.collector --preset expert_7d --resume
.\.venv\Scripts\python.exe -m ml_rl.data.validator results/ml_rl_datasets/train_bc_v9_7d `
    --official-expert --output ml_rl/eval/evidence/task11_train_bc_v9_7d.json
```
