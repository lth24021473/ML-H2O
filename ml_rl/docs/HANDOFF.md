# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-10`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Checkpoint tiếp quản từ Codex:** `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0` (Task 1.1 hoàn tất, đã xác minh validator PASS & occupancy parity).
- **Task hoàn thành gần nhất:** **Task 4 — Hybrid Physics (`v_9_plus` 0.00943 LB) + Clean Causal OAT Forecaster + Bounded Contextual Residual RL (`hybrid_v9_plus_res_v1`).**
  - **Frozen Physics Baseline mới (`v_9_plus`):** Lưu nguyên bản byte-for-byte tại `submissions/physics/adaptive_empc/v_9_plus.py` (`LF_SHA256 = 94a65972f6ef41bf7ab7f174759902358be896033b859da0e61440e132c7eecb`, Kaggle Public LB = `0.00943`). Fast Dev 4×2016 (`ml_rl/eval/evidence/task40_v9_plus_fast_dev_baseline.json`): **`0.00788883`** (`-0.56%` vs `v_9 = 0.00793339`; `C = 0.00008057 [1.02%]`, `E = 0.00389173 [49.33%]`, `G = 0.00391653 [49.65%]`, `3R3C innov = 0.0063–0.0079K`).
  - **Hybrid Residual RL (`hybrid_v9_plus_res_v1`):** Bọc nguyên bản `v_9_plus` + (1) Clean Causal 7-Horizon OAT Ridge Forecaster (chỉ train trên `{b1, b2, b5}` của `train_bc_v9_7d`, giảm `-10.3%` đến `-38.9%` OAT MAE trên `b4` chưa thấy, `oat_alpha=0.50`) + (2) 4 tham số residual có chặn học trực tiếp từ reward thực simulator trên `{b1/fairbanks_1, b1/phoenix_5, b1/singapore_8}` (Coordinate-Wise Contextual Residual RL, không chạm `b4`/`b7`/`b8`/`OOD`). Đảm bảo `0.0` bit-for-bit identity khi residual = 0 và đồng bộ 100% lịch sử 3R3C/hành động.
  - **Out-of-sample Fast Dev 4×2016 (`submissions/hybrid/physics_rl/hybrid_v9_plus_res_v1.py`, `source_sha256 = 86dbfcae...`, `ml_rl/eval/evidence/task40_hybrid_v9_plus_res_v1_eval.json`):** **`0.00788368`** (**`-0.0652%`** vs `v_9_plus = 0.00788883`, **`-0.6266%`** vs `v_9`), cải thiện đồng thời cả 3 thành phần (`C: 0.00008057→0.00007947`, `E: 0.00389173→0.00388988`, `G: 0.00391653→0.00391432`; `atlanta_8: -0.3432%`, `fairbanks_8: -0.0453%`, `phoenix_4: 0.0000%`, `singapore_6: +0.0259%`), **`0` invalid actions**, `19.94 ms/step`, đóng gói 1 file thuần NumPy + `SmartBuildingsInferenceServer` entrypoint đã pass `python -I` mock server & **129/129 tests PASS**.
  - **Đánh giá trung thực về mục tiêu `0.0090x`:** `v_9_plus` đã vận hành sát sàn vật lý của simulator (`200 Pa`, `70% recirc`, `10% min damper`, `285 K SAT`, `C=1.02%`); không thể đạt `-4.5%` bằng bounded setpoint/residual modulation thuần mà không làm bùng phạt comfort. `hybrid_v9_plus_res_v1.py` sẵn sàng nộp thử Kaggle để kiểm chứng cải thiện nhẹ `0.00943 → ~0.00942` và cung cấp bằng chứng thực nghiệm đầy đủ cho Technical Report.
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

1. **Task 1.1 – Task 4:** Đã hoàn thành và nghiệm thu (**129/129 PASS**). Không còn tác vụ huấn luyện BC hay RL độc lập.
2. **Bước tiếp theo cho Kaggle Competition & Technical Report (chờ người dùng quyết định):**
   - Nộp thử `submissions/hybrid/physics_rl/hybrid_v9_plus_res_v1.py` lên Kaggle để đo Public LB thực tế so với `v_9_plus` (`0.00943`) và `ml_bc_v3.py` (pure ML baseline).
   - Tổng hợp bảng số liệu thực nghiệm đã khóa (`ml_rl/eval/evidence/*.json`) vào Technical Report.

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
