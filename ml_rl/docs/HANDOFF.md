# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-11`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 6 — EMPC Model/Search Audit & Experimental Physics V12 (`v_12_physics.py`) trên nền `v_11_physics.py`.**
  - **Kiểm toán định lượng Audits #1–#3 trên `training_set` (`b1`, 5 khí hậu, 720 bước):**
    - **Audit #1 (EMPC vs Simulator thực):** Sai số dự đoán 1 bước của 3R3C rất thấp (`0.0277–0.0602 K` MAE), điện năng chính xác `< 1.8%` (sau khi tính bơm `150 W`), gas chính xác `-1.20%` trên Fairbanks nhưng định giá cao hơn thực tế trên khí hậu chuyển mùa khi bồn nước đã tích sẵn `340 K` (`denver_7 +38.8%`).
    - **Audit #2 (Bỏ pruning top-16):** `0.000%` trên Fairbanks/Phoenix/Singapore và làm xấu điểm `+1.339%` Denver / `+1.667%` Atlanta → **chứng minh pruning top-16 không bỏ sót nghiệm tốt hơn**.
    - **Audit #3 (Lưới `(T_cmd, P_static)` dày hơn + không pruning):** cải thiện tối đa `-0.005%` trên khí hậu nóng nhưng làm xấu `+1.69%..+1.91%` khí hậu chuyển mùa → **lưới ứng viên không phải nút thắt**.
  - **Ablation cấu trúc trên `training_set`:** Loại bỏ `S1` (zero-leak `q_bias`, `+0.110%`), `S2` (envelope-damped `val_bank`, `+0.012%`; ghép `S4+S2` kém hơn `S4` đơn lẻ), `S3` (giảm giá gas dư bình `0.05×`, `+0.381%`), và `V12A` (directional `_err_pos_ema`, `+0.297%` Phoenix). Ứng viên thắng trên `training_set` là **`V12_S4_PROTECTED`** (loại bỏ double-buffering `goal_off` + hạ `err_floor`/`margin_min` có bảo vệ lạnh sâu `oat_k < band_lo - 6 K`: `-0.411%` trung bình 5 khí hậu `b1`).
  - **Đóng gói & Out-of-sample Fast Dev 4×2016 (`submissions/physics/adaptive_empc/v_12_physics.py`, `source_sha256 = fe00bb7d...`, `ml_rl/eval/evidence/task60_v12_physics_fast_dev.json`):** **`0.00789341`** (**`+0.0581%` KÉM HƠN `v_9_plus = 0.00788883`** và **`+0.1125%` KÉM HƠN `v_11_physics = 0.00788454`**; `C = 0.00009473` tăng trên các tòa nhà nhỏ chưa thấy `b8` 30 zone / `b7` 36 zone do độ dốc phạt comfort $\lambda_c = 0.12/V$ lớn gấp tới $2,8\times$ so với tòa nhà lớn, lấn át phần tiết kiệm `E+G` hơn $2\times$). **`0` invalid actions**, `13.63 ms/step`, `0.0` parity khi tắt cờ `v12_single_buffer_nv=0`, pass `python -I` mock `SmartBuildingsInferenceServer`.
  - **Khuyến nghị nộp Kaggle:** Giữ nguyên **`submissions/physics/adaptive_empc/v_11_physics.py`** (`0.00788454`, `-0.0543%` vs `v_9_plus`, `6.07 ms/step`, 0 siêu tham số) làm ứng viên Physics ưu tiên; lưu `v_12_physics.py` ở trạng thái `Experimental` (`NOT_RECOMMENDED_OVER_V11`) làm bằng chứng ablation cho Technical Report.
  - **Tóm tắt Task 5 trước đó (`80c359c`, `v_11_physics.py`, `source_sha256 = 94bf2f9e...`):** Sửa lỗi ghép chéo đa AHU `cold_def -> ahu_cold` trong `force_cold` + gỡ cắt `oat_k >= 263 K` của `pre_tau_gate`, đạt `-0.674%` (`b1/fairbanks_1`), `-0.546%` (9-AHU `b2/fairbanks_2`), Fast Dev 4×2016 **`0.00788454`** (`C: -1.12%`, `E: -0.030%`, `G: -0.057%`).
- **Task 7 đang thực hiện:** Codex đã nhận bàn giao tại `7f84879`. Sàng lọc trên `training_set` với V11 làm đối chứng. Chạy một worker, các seed `42/17321`, lưu từng episode và chạy lại với `--resume` nếu gián đoạn. Kịch bản vòng ngắn gồm `building_train_1/denver_7`, `building_train_2/fairbanks_2`, `building_train_2/phoenix_6` và `building_train_4/singapore_3`. Kết quả đối chứng lưu tại `results/ml_rl_experiments/task70_v11_training_short/`.
- **Fast Dev:** Chỉ chạy một cấu hình đã chốt từ `training_set`. Tập `validation_set` và `strict_final_ood` nằm ngoài quá trình chọn cấu hình.
- **Ablation V13:** `v_13_physics` đang ở trạng thái `Experimental`, bốn cờ mặc định tắt. Mỗi vòng ngắn dùng đúng một cờ của `V13_TUNE` gồm `economic_off_rollout`, `causal_internal_gains`, `storage_aware_gas` hoặc `symmetric_conduction_rls`. Thí nghiệm lưu theo tiền tố `task71_v13_` trong `results/ml_rl_experiments/`. Khi resume phải dùng đúng tên job, danh sách kịch bản và cờ đã lưu trong manifest.
- **Vòng dài training:** `causal_internal_gains` thắng đối chứng ở cả Denver (`-0,463%`) và Singapore (`-0,184%`) sau 720 bước. Dùng `task72_v11_training_long` và `task72_v13_gains_long` để đối chiếu 1.152 bước trên cùng hai kịch bản. Chờ queue ablation kết thúc trước khi chạy vòng dài để bảo đảm chỉ một simulator. Kết quả ngắn đã lưu ở `ml_rl/eval/evidence/task70_v13_training_screen.json`.
- **Kết quả sàng lọc:** Cả 12 episode 720 bước đã hoàn tất. Kết quả trong `task70_v13_training_screen.json` đã khóa số liệu và SHA của từng cấu hình. Ba hướng OFF rollout, nhiệt dư bồn và RLS đối xứng đều bị loại theo tiêu chí D-22. Vòng 1.152 bước đã được xếp sau vòng ngắn với một worker.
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

1. **Task 1.1 – Task 6:** Đã hoàn thành và nghiệm thu. Toàn bộ ứng viên Physics (`v_9`, `v_9_plus`, `v_11_physics`, `v_12_physics [Experimental]`), Pure ML (`ml_bc_v1..v3`) và Hybrid (`hybrid_v9_plus_res_v1`) đã khóa đầy đủ kèm evidence JSON.
2. **Bước tiếp theo cho Kaggle Competition & Technical Report:**
   - Nộp Kaggle ưu tiên **`submissions/physics/adaptive_empc/v_11_physics.py`** (0 siêu tham số, nhanh `6.07 ms/step`, mạnh trên tòa nhà nhiều AHU `-0.55%..-0.67%` và thắng `v_9_plus` cả C/E/G trên Fast Dev) và có thể đối chiếu thêm `submissions/hybrid/physics_rl/hybrid_v9_plus_res_v1.py`. **Không** dùng `v_12_physics.py` thay thế `v_11_physics.py`.
   - Tổng hợp toàn bộ bảng số liệu thực nghiệm (Pure ML, Hybrid, Physics V11 & EMPC Audit/V12) và công thức toán học vào Technical Report.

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
