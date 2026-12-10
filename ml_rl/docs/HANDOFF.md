# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 1.2 — Dataset Validation & Training Preparation**. Đã hoàn thành `ml_rl/training/` (`splits.py`, `dataloader.py`, `losses.py`, `metrics.py`), đặc tả `ml_bc_v1` (78.377 tham số) tại `ml_rl/configs/bc_v1_training.yaml` và `ml_rl/docs/BC_V1_ARCHITECTURE_AND_TRAINING_SPEC.md`, evidence tại `ml_rl/eval/evidence/task12_bc_training_prep.json`, tổng **101/101 tests PASS**. Dừng để người dùng review trước **Task 2.1**.
- **Tiến trình nền:** Không có.
- **Provenance Dataset & Split:**
  - Dataset `train_bc_v9_7d` (`results/ml_rl_datasets/train_bc_v9_7d/`): 20/20 episodes, 40.320 transitions, contract v3 (`8b5d72b7...`), manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
  - Split manifest (`results/ml_rl_datasets/train_bc_v9_7d/bc_split_manifest.json` & `ml_rl/eval/evidence/task12_bc_training_prep.json`): `split_manifest_sha256 = 68051e574204f42a20fde8be033d04764107afa156cd4eab7487944a7f601552`, `train = {b1, b2, b5}` (30.240), `internal_val = {b4}` (10.080), `plant_pos_weight = 6.269231`, `ahu_pos_weight = 1.638151`.
- **Dữ liệu local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_datasets/train_bc_v9_7d/` — 20/20 official expert episodes + `bc_split_manifest.json`.
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines (`ml_rl/eval/evidence/task02_fast_dev_baselines.json`).
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes (`ml_rl/eval/evidence/task04_pilot_dataset_evidence.json`).

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1 & Task 1.2:** Đã hoàn thành và nghiệm thu.
2. **Task 2.1 — Train DeepSets Behavior Cloning (`ml_bc_v1`) *(Bước tiếp theo — chờ phê duyệt)*:**
   - Cài đặt **PyTorch CPU** vào `.venv` (cần người dùng phê duyệt cài đặt và cấp quyền mạng ngoài sandbox).
   - Triển khai `ml_rl/models/deepsets_bc.py` & `ml_rl/training/train_bc.py` bám đúng `ml_rl/configs/bc_v1_training.yaml` và đối chiếu loss PyTorch khớp `compute_bc_loss_numpy` tới `1e-5`.
   - Huấn luyện trên `train_bc_v9_7d` với checkpoint mỗi epoch (`last.pt`, `best_val.pt`, `train_state.json`) và hỗ trợ `--resume`.
3. **Task 2.2 — Export, Benchmark & First ML Submission:** Xuất trọng số thuần NumPy (~306 KB), benchmark closed-loop trên `fast_dev` (4×2016) & `validation_set`, đóng gói submission ML đầu tiên.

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
