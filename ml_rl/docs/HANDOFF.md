# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản:** `c47b4da9d4b0f448bb95db3ae2aec72a7f2d00d5`. Task 0.1–0.4 đã có evidence và được kiểm tra lại bằng regression suite.
- **Task hoàn thành gần nhất:** **Task 1.1 — Official Expert Dataset Collection**. `train_bc_v9_7d` hoàn tất **20/20 episode, 40.320 transitions**, validator chính thức PASS, 95/95 regression tests PASS. Dừng để người dùng review trước Task 1.2.
- **Tiến trình nền:** Collector thoát mã 0 lúc 03:00:10 ngày 2026-12-10 (UTC+7). PID worker `26324` đã kết thúc. Dữ liệu và log nằm ở `results/ml_rl_datasets/train_bc_v9_7d/`.
- **Provenance:** Contract v3, frozen V9, seed 17321/42, một worker, exploration tắt. Năm episode hợp lệ từ `9d1bf19` được xác minh SHA-256 và giữ lại khi resume dưới `7c3b7f3`. Telemetry làm lạnh đã sửa có mặt ở 15 episode cuối. Episode contract v2 lỗi occupancy nằm trong `results/ml_rl_datasets/diagnostics/train_bc_v9_7d_contract_v2/`, ngoài dataset chính thức.
- **Evidence:** `ml_rl/eval/evidence/task11_train_bc_v9_7d.json` ghi protocol, số liệu, hash từng NPZ và manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
- **Dữ liệu local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines (đã chốt evidence tại `ml_rl/eval/evidence/task02_fast_dev_baselines.json`).
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes × 288 bước (đã chốt evidence tại `ml_rl/eval/evidence/task04_pilot_dataset_evidence.json`).

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1 — Official Expert Dataset Collection:** 20 kịch bản `training_set` × 2.016 bước = 40.320 transitions từ frozen `v_9`, một worker, seed 17321/42, exploration tắt. Người dùng đã phê duyệt chạy dài, checkpoint và resume. Dừng sau nghiệm thu để review.
2. **Task 1.2 — Dataset Validation & Training Preparation:** Chuẩn bị dữ liệu, loader và giao thức huấn luyện, sau khi review Task 1.1.
3. **Task 2.1 — Train DeepSets Behavior Cloning:** Dùng PyTorch CPU khi tới giai đoạn huấn luyện. Task 1.1 không cài PyTorch và không huấn luyện.
4. **Task 2.2 — Export, Benchmark & First ML Submission:** Xuất và benchmark mô hình BC đầu tiên. GNN, Attention, Offline RL, Online RL và Final Evaluation nằm ở các giai đoạn sau.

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
