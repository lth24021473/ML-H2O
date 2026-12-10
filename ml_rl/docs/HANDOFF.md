# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 3.1 — Closed-Loop Recovery & Improved Behavior Cloning (`ml_bc_v2`)**. Đã khóa `ml_bc_v1` (`32b69933...`), chạy chẩn đoán thay thế action group (chứng minh >99% lỗi V1 từ continuous actions), ablation cân bằng loss `5×` vs `10×` + `composite_bc_v2`, xây dựng `V9ExpertTeacherAdapter` & `dagger_collector.py`, thu thập & kiểm chứng `dagger_v31_pilot` (4×864) và `dagger_v31_round1` (15×1152 = 17.280 recovery transitions trên `{b1, b2, b5}`), train đối chứng `dagger35`/`ws15` và tìm ra nguyên nhân gốc rễ làm lệch nhãn sưởi mùa lạnh (sập nhiệt bình nước boiler khi `beta_expert=0.0`). Chọn ứng viên toàn diện nhất (`ml_bc_v2_loss_10x_seed42`, ep 13, commit sạch `dcb2337`) đóng gói thành `submissions/machine_learning/imitation_learning/ml_bc_v2.py` (`source_sha256 = b1e14b6c...`, parity `3.81e-6`, `python -I` PASS, Fast Dev 4×2016 = **`0.02020933`**, **-77.8%** vs V1, **3.75×** tốt hơn `pid_water`, `C=0.012592`). Theo cổng khóa sẵn `D-15`: **PASS G1/G2/G3**, **STRICT FAIL G4** (`occ_viol=97.08%` vs `<55%`; `35` bước `>5.0K` trên `atlanta_8`) → dừng G5 (`NOT_RUN`), kết luận **`NOT_READY_FOR_TRIAL_SUBMISSION`**. Evidence: `ml_rl/eval/evidence/task31_ml_bc_v2_recovery_and_eval.json`. Dừng chờ review trước **Task 3.2**.
- **Tiến trình nền:** Không có.
- **Provenance Dataset, Split, Checkpoints & Submissions:**
  - Expert dataset `train_bc_v9_7d` (`results/ml_rl_datasets/train_bc_v9_7d/`): 20/20 episodes, 40.320 transitions, contract v3 (`8b5d72b7...`), manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
  - DAgger Round 1 dataset `dagger_v31_round1` (`results/ml_rl_datasets/dagger_v31_round1/`): 15/15 episodes trên `{b1, b2, b5}`, 17.280 transitions, validator PASS, manifest SHA-256 `46bf6cdce523fef3b23f118e7ac47d38e8d180a840f1920604b482e65e95bece`.
  - Split manifest: `split_manifest_sha256 = 68051e574204f42a20fde8be033d04764107afa156cd4eab7487944a7f601552`, `train = {b1, b2, b5}` (30.240), `internal_val = {b4}` (10.080), `plant_pos_weight = 6.269231`, `ahu_pos_weight = 1.638151`.
  - Frozen ML V1 (`submissions/machine_learning/imitation_learning/ml_bc_v1.py`): `source_sha256 = 32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2`, `canonical_weights_sha256 = 021a945949bb74978c2a0a145b88bbb6c40d5ebfca6c371878495f7f5cd87883`, Fast Dev `0.09099338`.
  - Official ML V2 (`submissions/machine_learning/imitation_learning/ml_bc_v2.py`): `source_sha256 = b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482`, `canonical_weights_sha256 = 5c753453c404b130219dd084ffc7254a8cea6d38147015bc87ae1836ae99fbb7`, source checkpoint `results/ml_rl_runs/ml_bc_v2_loss_10x_seed42/checkpoints/best_val.pt` (`SHA-256: 92a0d611...`, ep 13, commit `dcb2337`), Fast Dev `0.02020933`.
- **Dữ liệu & Run local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_exports/ml_bc_v2/` — Official V2 NPZ + `export_metadata.json`.
  - `results/ml_rl_runs/ml_bc_v2_loss_{5x,10x}_seed42/`, `ml_bc_v2_train_seed42/`, `ml_bc_v2_ws15_seed42/` — 4 controlled Task 3.1 training runs + Fast Dev JSONs.
  - `results/ml_rl_datasets/dagger_v31_pilot/` (4×864) và `results/ml_rl_datasets/dagger_v31_round1/` (15×1152).
  - `results/ml_rl_exports/ml_bc_v1/`, `results/ml_rl_experiments/task22_ml_bc_v1_eval/`, `results/ml_rl_runs/ml_bc_v1_train_seed42/`.
  - `results/ml_rl_datasets/train_bc_v9_7d/` — 20/20 official expert episodes.
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines.
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes.

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1, Task 1.2, Task 2.1, Task 2.2 & Task 3.1:** Đã hoàn thành và nghiệm thu.
2. **Task 3.2 — Safe-Intervention DAgger Round 2 & Comfort-Aware Offline RL (`ml_bc_v3` / `rl_iql_v1`) *(Bước tiếp theo — chờ phê duyệt)*:**
   - Thu thập DAgger an toàn với **`beta_expert = 0.25–0.35` và `intervention_margin_k = 3.0 K`** (đã có sẵn tham số trong `dagger_collector.py`) để giữ nhiệt bình nước boiler trong miền vận hành hợp lệ của `v_9`, tận dụng hiệu ứng tiệm cận V9 đã chứng minh ở khí hậu nóng (`phoenix = 0.0099`, `singapore = 0.0054, occ_viol = 37.7%`) mà không làm hỏng khí hậu lạnh.
   - Bổ sung comfort-margin weighting hoặc Offline RL (IQL / Advantage-Weighted BC) trên cùng dữ liệu expert + safe DAgger (chỉ `{b1, b2, b5}`) để kéo `mean_occ_comfort_violation_rate < 55%` và xóa hoàn toàn `35` bước lệch `> 5.0 K` trên `atlanta_8`, qua đó vượt trọn vẹn **G4 và G5 (`validation_set` 10×2016)**.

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
