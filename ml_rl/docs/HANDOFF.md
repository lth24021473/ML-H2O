# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 3.2 — Safe-Intervention DAgger Round 2, Comfort-Aware BC (`ml_bc_v3`) & Bổ sung Kiểm toán/Sửa lỗi Đóng gói Kaggle.**
  - Kết quả huấn luyện & Fast Dev 4×2016 (`f5cf837`): `ml_bc_v3` (`ml_bc_v3_comfort`, ep 3) đạt **`0.01254945`** (**-86.2%** vs V1, **-37.9%** vs V2, **6.04×** tốt hơn `pid_water`, `C=0.004207`). Theo cổng nghiên cứu nội bộ `D-15`: PASS G1/G2/G3 + `C<0.025`, nhưng STRICT FAIL G4 (`occ_viol=63.57%` vs `<55%`; `16` bước `>5.0K` trên `atlanta_8`) → G5 `NOT_RUN`.
  - **Kiểm toán Kaggle Error của `ml_bc_v2` & Sửa đóng gói cho `ml_bc_v3.py` (không đổi 1 bit trọng số):**
    - Nguyên nhân gốc rễ #1 (100% gây Kaggle Error): cả `ml_bc_v1/v2/v3` thiếu hoàn toàn khối `if __name__ == "__main__":` chạy `SmartBuildingsInferenceServer(SubmissionPolicy).run(...)` mà 18/18 bản Physics/Hybrid (`v_1..v_10`, gồm `v_9` đạt **`0.00944`** Kaggle LB) đều có.
    - 6 lỗi tương thích thứ cấp (đều PASS trên `v_9` nhưng CRASH trên `ml_bc_v2`): `action_spec` dạng JSON dict (`AttributeError`), thứ tự key AHU không tăng dần khi `K>=10` (`ActionCodecError`), `occupancy_normalization_constant=None` (`TypeError`), thiếu sensor tùy chọn (`RepresentationError`), `NaN` đơn lẻ trong `obs`, và `from __future__ import annotations`/`@dataclass` khi dán vào cell notebook.
    - Đã nâng cấp `ml_rl/export/build_submission.py` và đóng gói lại `submissions/machine_learning/imitation_learning/ml_bc_v3.py` với **nguyên vẹn trọng số** (`canonical_weights_sha256 = 9e400779...`, parity 24 bước với PyTorch = `1.49e-07`, `12/12` edge cases + mock `SmartBuildingsInferenceServer` trong `python -I` PASS, `125/125` regression tests PASS). Giữ nguyên byte-for-byte `ml_bc_v1.py` và `ml_bc_v2.py`.
- **Tiến trình nền:** Không có.
- **Provenance Dataset, Split, Checkpoints & Submissions:**
  - Expert dataset `train_bc_v9_7d` (`results/ml_rl_datasets/train_bc_v9_7d/`): 20/20 episodes, 40.320 transitions, contract v3 (`8b5d72b7...`), manifest SHA-256 `28133a72235cdc3a9f9c79b7e9e1f1c880a12e9d2c21790addbd0c8f889ca788`.
  - Safe DAgger Round 2 dataset `dagger_v32_round2` (`results/ml_rl_datasets/dagger_v32_round2/`): 15/15 episodes trên `{b1, b2, b5}`, 17.280 transitions, validator PASS, manifest SHA-256 `9b2e0cc72e635931101d62b2b2a288842960d178b58134dc3645e1f880d02d15`.
  - Round 1 dataset (archived locally, không xóa): `results/ml_rl_datasets/dagger_v31_round1/` (15/15 episodes, `46bf6cdc...`).
  - Split manifest: `split_manifest_sha256 = 68051e574204f42a20fde8be033d04764107afa156cd4eab7487944a7f601552`, `train = {b1, b2, b5}` (30.240), `internal_val = {b4}` (10.080), `plant_pos_weight = 6.269231`, `ahu_pos_weight = 1.638151`.
  - Frozen ML V1 (`submissions/machine_learning/imitation_learning/ml_bc_v1.py`): `source_sha256 = 32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2`, Fast Dev `0.09099338`.
  - Frozen ML V2 (`submissions/machine_learning/imitation_learning/ml_bc_v2.py`): `source_sha256 = b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482`, Fast Dev `0.02020933`.
  - Official ML V3 (`submissions/machine_learning/imitation_learning/ml_bc_v3.py`): `source_sha256 = 128f87d646d5cb79a48fbcdec482d0b9ffb8b6219a1d8edeac2963771e15d934` (repackaged for Kaggle, `weights_modified=false`), `canonical_weights_sha256 = 9e400779d65aad73b8f6a8f408279b5dc7237523c3736f22c6fa26ad726f72e5`, source checkpoint `results/ml_rl_runs/ml_bc_v3_comfort_seed42/checkpoints/best_val.pt` (`SHA-256: 41d95668...`, ep 3, commit `09cc2a5`), Fast Dev `0.01254945`.
- **Dữ liệu & Run local hiện có trong `results/` (`.gitignore`d, không đẩy lên Git):**
  - `results/ml_rl_exports/ml_bc_v3/`, `ml_bc_v3_dagger/`, `ml_bc_v3_comfort/`.
  - `results/ml_rl_runs/ml_bc_v3_dagger_seed42/`, `ml_bc_v3_comfort_seed42/`.
  - `results/ml_rl_datasets/dagger_v32_pilot/` (4×864) và `results/ml_rl_datasets/dagger_v32_round2/` (15×1152).
  - Các artifacts Task 0.2–3.1 (`train_bc_v9_7d/`, `dagger_v31_round1/`, `ml_bc_v1_train_seed42/`, `ml_bc_v2_loss_10x_seed42/`, v.v.).

---

## 2. Phạm vi đã phê duyệt và bước sau

1. **Task 1.1 – Task 3.2:** Đã hoàn thành và nghiệm thu.
2. **Task 4.1 — Offline Reinforcement Learning (`rl_iql_v1` / `rl_awr_v1`) *(Bước tiếp theo — chờ phê duyệt)*:**
   - Khởi tạo actor từ `ml_bc_v3` (`41d95668...`) trên cùng nguồn dữ liệu offline hợp lệ `train_bc_v9_7d` + `dagger_v32_round2` (có thể bổ sung dữ liệu đa-teacher `v_7`/`pid_water` từ `{b1, b2, b5}` để tạo độ phủ reward/advantage giàu hơn cho Critic `Q(s,a)`/`V(s)`).
   - Mục tiêu: tối ưu hóa multi-step thermal return thực của simulator để xóa `16` bước lệch lạnh buổi sáng trên `atlanta_8`, hạ sai số tĩnh `0.33K` trên `fairbanks_8`, kéo `mean_occ_comfort_violation_rate < 55%` → vượt trọn vẹn **G4 và G5 (`validation_set` 10×2016)** và kiểm chứng `dev_ood` (`READY_FOR_TRIAL_SUBMISSION`).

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
