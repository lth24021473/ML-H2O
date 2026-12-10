# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 2.2 — NumPy Export, Closed-Loop Benchmark & First ML Submission**. Đã xuất `ml_bc_v1` sang thuần NumPy (`parity <= 2.86e-6`), đóng gói single-file tự chứa `submissions/machine_learning/imitation_learning/ml_bc_v1.py` (`32b69933...`, pass cách ly `python -I`), đăng ký `registry.json` (`Experimental`), chạy switching diagnostics (`b4`), Fast Dev 4×2016 (`0.090993`, 0 invalid actions) & Fairbanks failure analysis vs `v_9`. Do phát hiện lỗi comfort vòng kín nghiêm trọng (`-6.93K..-7.94K` quá lạnh), dừng 6 kịch bản `validation_set` còn lại và đánh nhãn **`NOT_READY_FOR_TRIAL_SUBMISSION`** (tuy *technically valid*). Evidence: `ml_rl/eval/evidence/task22_ml_bc_v1_export_and_eval.json`, tổng **114/114 tests PASS**. Dừng chờ review trước **Task 3.1**.
- **Tiến trình nền:** Không có.
- **Provenance Dataset, Split, Checkpoints & Submission:**
  - Dataset `train_bc_v9_7d` (`results/ml_rl_datasets/train_bc_v9_7d/`): 20/20 episodes, 40.320 transitions, contract v3 (`8b5d72b7...`), manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
  - Split manifest: `split_manifest_sha256 = 68051e574204f42a20fde8be033d04764107afa156cd4eab7487944a7f601552`, `train = {b1, b2, b5}` (30.240), `internal_val = {b4}` (10.080), `plant_pos_weight = 6.269231`, `ahu_pos_weight = 1.638151`.
  - Checkpoints `ml_bc_v1_train_seed42`: `best_val.pt` (`SHA-256: 5082bc998a656c363d0f3ef90c9cf4a5093e2e85faf390c6ff68e65993cab50e`, epoch 4), `last.pt` (`SHA-256: 87455f25e017d0d5d4e6f2a63023d0ee6cfb1fff0d3ec1833354b1b4766e1e19`, epoch 12).
  - Standalone Submission: `submissions/machine_learning/imitation_learning/ml_bc_v1.py` (`source_sha256 = 32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2`, `canonical_weights_sha256 = 021a945949bb74978c2a0a145b88bbb6c40d5ebfca6c371878495f7f5cd87883`).
- **Dữ liệu & Run local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_exports/ml_bc_v1/` — Exported `ml_bc_v1_weights.npz` + `export_metadata.json`.
  - `results/ml_rl_experiments/task22_ml_bc_v1_eval/` — Fast Dev 4×2016 results & Fairbanks trace vs `v_9`.
  - `results/ml_rl_runs/ml_bc_v1_train_seed42/` — Official BC run (12 epochs, `best_val.pt`, `last.pt`, `metrics_history.jsonl`, `training_summary.json`).
  - `results/ml_rl_runs/ml_bc_v1_pilot_2ep/` — Pilot 2-epoch run.
  - `results/ml_rl_datasets/train_bc_v9_7d/` — 20/20 official expert episodes + `bc_split_manifest.json`.
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines (`ml_rl/eval/evidence/task02_fast_dev_baselines.json`).
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes (`ml_rl/eval/evidence/task04_pilot_dataset_evidence.json`).

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1, Task 1.2, Task 2.1 & Task 2.2:** Đã hoàn thành và nghiệm thu.
2. **Task 3.1 — Khắc phục lỗi Closed-Loop Comfort (`ml_bc_v2`) *(Bước tiếp theo — chờ phê duyệt)*:**
   - Cân bằng lại tỷ lệ loss continuous vs discrete (hiện discrete loss ~0.17 lấn át continuous loss ~0.007 gấp ~25× khiến early stopping dừng sớm ở epoch 4).
   - Thu thập thêm dữ liệu phục hồi / DAgger có kiểm soát (từ trạng thái lệch của `ml_bc_v1` gắn nhãn chuyên gia `v_9` chỉ trên `training_set`, tuyệt đối không đụng `fast_dev`/`validation_set`/`strict_final_ood`) để loại bỏ covariate shift gây quá lạnh `-7K`.
   - Kiểm chứng ngưỡng discrete hiệu chỉnh trên `internal_val` (`b4`) và benchmark lại Fast Dev 4×2016 + `validation_set` 10×2016 để đạt `READY_FOR_TRIAL_SUBMISSION`.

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
