# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL` (đồng bộ `origin/ML_RL`, working tree sạch sau commit bàn giao này)
- **Mốc mã nguồn đã nghiệm thu:** Task 0.4 hoàn tất tại `b4f05dcf7ef2a75ed87f52f264932f758c36b86c` (**92/92 tests PASS**)
- **Task đang chạy dở:** **KHÔNG CÓ** (đã hoàn thành sạch Task 0.4, không có file sửa dở, không có tiến trình Python/benchmark/collection chạy nền)
- **Tiến trình nền đang chạy:** Không có.
- **Dữ liệu local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_experiments/task02_fast_dev_baselines/` — 16/16 Fast Dev baselines (đã chốt evidence tại `ml_rl/eval/evidence/task02_fast_dev_baselines.json`).
  - `results/ml_rl_datasets/pilot_train_v04/` — 5/5 pilot episodes × 288 bước (đã chốt evidence tại `ml_rl/eval/evidence/task04_pilot_dataset_evidence.json`).

---

## 2. Quyết định đang chờ người dùng (Open Blockers / Decisions)

Trước khi bắt đầu **Task 1.1**, cần người dùng xác nhận 2 điểm:

1. **Môi trường PyTorch & phần cứng huấn luyện:**
   - Máy hiện tại chưa cài `torch` và chỉ có `Intel(R) Iris(R) Xe Graphics` (không có CUDA GPU).
   - Chọn: (a) cài `torch` CPU trong `.venv` cục bộ để train mô hình BC gọn nhẹ (~50K–200K tham số), **hoặc** (b) sinh dataset + script train tự chứa để chạy trên GPU ngoài (Kaggle/Colab) rồi đưa weights về đánh giá local.
2. **Phạm vi Task 1.1:**
   - Phê duyệt chạy thu thập tập Expert BC `train_bc_v9_7d` (`20` kịch bản `training_set` × `2.016` bước = `40.320` transitions bằng `v_9`, ước tính ~80–95 phút, ~90 MB đĩa, hỗ trợ `--resume`) và xây dựng mô hình `ml_bc_v1`.

*(Không tự ý cài PyTorch, không chạy collection dài 80–95 phút, và không bắt đầu training khi người dùng chưa phê duyệt.)*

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
    --preset pilot `
    --dataset-id <DATASET_ID> `
    --steps <STEPS> `
    --workers 1 `
    --output-dir results/ml_rl_datasets/<DATASET_ID> `
    --resume
```
- `DatasetManifestStore` tự động xác minh SHA-256 từng file `.npz` trên đĩa và skip mọi episode đã hoàn tất; dừng an toàn nếu RAM trống thấp hơn ngưỡng động (`700 / 1100 / 2100 MB`).
- Sau khi hoàn tất collection, luôn chạy validator:
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from ml_rl.data.validator import validate_and_summarize_dataset; r = validate_and_summarize_dataset(Path('results/ml_rl_datasets/<DATASET_ID>')); print('PASSED:', r['passed'], 'transitions:', r['total_transitions'])"
```

### D. Yêu cầu checkpoint cho Training (áp dụng từ Task 1.1 trở đi)
Khi triển khai `ml_rl/training/` ở Task 1.1, bắt buộc lưu checkpoint sau mỗi epoch vào `results/ml_rl_runs/<RUN_ID>/checkpoints/` (`last.pt` + `best_val.pt` + `train_state.json` chứa epoch, step, optimizer state, RNG state, dataset manifest SHA-256, feature contract SHA-256) và hỗ trợ cờ `--resume` để agent khác tiếp quản không mất tiến độ.

---

## 4. Quy trình bàn giao khi sắp hết quota hoặc hoàn thành checkpoint

Trước khi kết thúc phiên (hoặc ngay khi hoàn tất một task/sub-task lớn):

1. Nếu đang chạy job nền dài (collection/benchmark/training): ghi rõ `PID`, lệnh đầy đủ, đường dẫn output/checkpoint và số bước đã xong vào Mục 1 của file này.
2. Cập nhật `ml_rl/docs/HANDOFF.md` và `ml_rl/docs/PROGRESS.md` (không ghi credentials hay bí mật).
3. Chạy kiểm thử liên quan, rà soát `git status -s` (đảm bảo không stage `.npz`, `results/`, `.pt`, cache).
4. Commit và push lên `origin/ML_RL` để agent tiếp theo chỉ cần `git pull` là nắm được trạng thái mới nhất.
