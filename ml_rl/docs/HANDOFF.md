# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 2.1 — Train DeepSets Behavior Cloning (`ml_bc_v1`)**. Đã sửa công thức chuẩn hóa loss theo `valid_count` (`b954dab`), cài `torch==2.6.0+cpu`, triển khai `model_bc_v1.py`, `losses_torch.py`, `train_bc.py`, `inference_torch.py`, chạy pilot 2 epoch & huấn luyện chính thức `ml_bc_v1_train_seed42` (early stop epoch 12, `best_epoch=4`, `best_val_loss=0.176197`, Peak RAM `444.07 MB`), kiểm chứng smoke closed-loop trên 2 tòa nhà chưa thấy, xuất evidence tại `ml_rl/eval/evidence/task21_ml_bc_v1_training.json`, tổng **108/108 tests PASS**. Dừng để người dùng review trước **Task 2.2**.
- **Tiến trình nền:** Không có.
- **Provenance Dataset, Split & Checkpoints:**
  - Dataset `train_bc_v9_7d` (`results/ml_rl_datasets/train_bc_v9_7d/`): 20/20 episodes, 40.320 transitions, contract v3 (`8b5d72b7...`), manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
  - Split manifest: `split_manifest_sha256 = 68051e574204f42a20fde8be033d04764107afa156cd4eab7487944a7f601552`, `train = {b1, b2, b5}` (30.240), `internal_val = {b4}` (10.080), `plant_pos_weight = 6.269231`, `ahu_pos_weight = 1.638151`.
  - Checkpoints `ml_bc_v1_train_seed42`: `best_val.pt` (`SHA-256: 5082bc998a656c363d0f3ef90c9cf4a5093e2e85faf390c6ff68e65993cab50e`, epoch 4), `last.pt` (`SHA-256: 87455f25e017d0d5d4e6f2a63023d0ee6cfb1fff0d3ec1833354b1b4766e1e19`, epoch 12).
- **Dữ liệu & Run local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_runs/ml_bc_v1_train_seed42/` — Official BC run (12 epochs, `best_val.pt`, `last.pt`, `metrics_history.jsonl`, `training_summary.json`).
  - `results/ml_rl_runs/ml_bc_v1_pilot_2ep/` — Pilot 2-epoch run.
  - `results/ml_rl_datasets/train_bc_v9_7d/` — 20/20 official expert episodes + `bc_split_manifest.json`.
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines (`ml_rl/eval/evidence/task02_fast_dev_baselines.json`).
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes (`ml_rl/eval/evidence/task04_pilot_dataset_evidence.json`).

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1, Task 1.2 & Task 2.1:** Đã hoàn thành và nghiệm thu.
2. **Task 2.2 — Export NumPy, Benchmark & First ML Submission *(Bước tiếp theo — chờ phê duyệt)*:**
   - Xuất `best_val.pt` sang trọng số thuần NumPy (~306 KB `.npz`) và kiểm chứng parity `< 1e-5` với PyTorch `DeepSetsBCV1`.
   - Khảo sát calibration ngưỡng discrete (baseline `0.5` vs ngưỡng tối ưu trên `internal_val` `b4` nếu có lợi — không đụng `strict_final_ood`) để cải thiện switching/comfort.
   - Chạy benchmark closed-loop 1-worker trên `fast_dev` (4×2016) và `validation_set` (10×2016 hoặc theo phê duyệt) so với frozen baselines (`pid_water`, `v_7`, `v_9`).
   - Đóng gói submission ML độc lập đầu tiên trong `submissions/machine_learning/imitation_learning/` và đăng ký vào `submissions/registry.json` (kèm kiểm tra guard occupancy Kaggle).

---

## 3. Hướng dẫn tiếp quản & Resume các tác vụ dài

### A. Kiểm tra môi trường khi mới tiếp quản (Windows PowerShell 5.1)
```powershell
git status -sb
git log -n 5 --oneline
Get-Process python* -ErrorAction SilentlyContinue | Select-Object Id, ProcessName, WorkingSet64, StartTime
```

### B. Resume Benchmark (nếu bị gián đoạn giữa chừng)
```powershell
.\.venv\Scripts\python.exe -m ml_rl.eval.benchmark `
    --experiment-id <EXPERIMENT_ID> `
    --split fast_dev `
    --policies <POLICY_IDS...> `
    --steps 2016 `
    --workers 1 `
    --output-dir results/ml_rl_experiments/<EXPERIMENT_ID> `
    --resume
```
- `ExperimentLogger` tự động bỏ qua mọi kịch bản đã hoàn thành có khớp `simulator_fingerprint`, `policy_source_sha256`, `policy_config_sha256`, `dataset_manifest_sha256`, `episode_steps` và seeds.

### C. Resume Offline Dataset Collection (nếu bị gián đoạn giữa chừng)
```powershell
.\.venv\Scripts\python.exe -m ml_rl.data.collector `
    --preset expert_7d `
    --resume
```
- `DatasetManifestStore` tự động xác minh SHA-256 từng file `.npz` trên đĩa và skip mọi episode đã hoàn tất; dừng an toàn nếu RAM trống thấp hơn ngưỡng động (`700 / 1100 / 2100 MB`).
- Sau khi hoàn tất collection, luôn chạy validator:
```powershell
.\.venv\Scripts\python.exe -m ml_rl.data.validator results/ml_rl_datasets/train_bc_v9_7d `
    --official-expert --output ml_rl/eval/evidence/task11_train_bc_v9_7d.json
```

### D. Yêu cầu checkpoint cho Training từ Task 2.1
Khi triển khai `ml_rl/training/`, lưu checkpoint sau mỗi epoch vào `results/ml_rl_runs/<RUN_ID>/checkpoints/` (`last.pt` + `best_val.pt` + `train_state.json` chứa epoch, step, optimizer state, RNG state, dataset manifest SHA-256, feature contract SHA-256) và hỗ trợ `--resume`.

---

## 4. Quy trình bàn giao khi sắp hết quota hoặc hoàn thành checkpoint

Trước khi kết thúc phiên (hoặc ngay khi hoàn tất một task/sub-task lớn):

1. Nếu đang chạy job nền dài (collection/benchmark/training): ghi rõ `PID`, lệnh đầy đủ, đường dẫn output/checkpoint và số bước đã xong vào Mục 1 của file này.
2. Cập nhật `ml_rl/docs/HANDOFF.md` và `ml_rl/docs/PROGRESS.md` (không ghi credentials hay bí mật).
3. Chạy kiểm thử liên quan, rà soát `git status -s` (đảm bảo không stage `.npz`, `results/`, `.pt`, cache).
4. Commit và push lên `origin/ML_RL` để agent tiếp theo chỉ cần `git pull` là nắm được trạng thái mới nhất.
