# HANDOFF — Bàn giao công việc giữa các AI Coding Agents

> **Mục đích:** Điểm dừng/tiếp quản tức thì khi chuyển đổi giữa Antigravity, Codex hoặc phiên làm việc mới khi hết quota. Agent tiếp theo đọc file này trước tiên.

---

## 1. Trạng thái hiện tại (Snapshot)

- **Ngày cập nhật:** `2026-12-12`
- **Repository:** `https://github.com/lth24021473/ML-H2O` (thư mục cục bộ: `D:\SmartBuildings\ML-H2O`)
- **Branch:** `ML_RL`, remote `origin/ML_RL`.
- **Kaggle Public Leaderboard đã được người dùng xác nhận.** Physics V13 (`0.00941`) là ứng viên có điểm Public tốt nhất hiện tại của dự án. Physics V11 đạt `0.00942`, V9 Plus và Hybrid Residual V1 cùng đạt `0.00943`, Pure ML BC V3 đạt `0.74668`. Chưa có kết quả Private Leaderboard. [Evidence Kaggle](../eval/evidence/kaggle_public_leaderboard_2026-12-12.json).
- **Task 18 (V22 SHE-MPC Implementation & Early-Stopping Ablations) HOÀN TẤT — GIỮ NGUYÊN PHYSICS V13 (`0.00941` Kaggle Public).** Không tạo `v_22_physics.py`, không sửa `v_13_physics.py` (`3eabc07c...`), `submissions/registry.json`, simulator hay reward; không mở Stage 1A/1B, Fast Dev, validation hay `strict_final_ood`.
  - **Task 18.0 (`66ee6df`):** Lưu trữ tái lập toàn bộ kiểm toán Task 17 (`ml_rl/eval/task17_audit_archive.py`, [`task17_physics_audit_archive.json`](../eval/evidence/task17_physics_audit_archive.json)) và cập nhật đủ 5 tài liệu tại `ml_rl/docs/task17/` (phân tách rõ mô hình MILP/LP đơn giản hóa vs simulator thật, tách làm lạnh lõi hữu ích vs làm lạnh thừa trên 7 kịch bản, làm rõ V13 đã có `OFF` candidate + `switch_pen` + `partload_duty`).
  - **Gate P0:** Đạt `48/48` regression lịch sử + `7/7` unit tests `test_task18_v22_she_mpc.py` (parity `0.0` tuyệt đối khi tắt hết cờ, sensitivity hậu-ON từng cột, bảo toàn năng lượng bồn boiler, định giá terminal bất đối xứng không triệt tiêu, hủy coast 2 biên, H2 qua nửa đêm/holiday/start-of-step $T_w$/infeasible-start); `0` invalid actions, `0` fallbacks.
  - **Task 18.1 (`H1-only`, [`task181_h1_short_screen.json`](../eval/evidence/task181_h1_short_screen.json)) — DỪNG SỚM:** `0/4` cửa sổ cải thiện (`b2_fb2_occ = 0,000%`, `b1_fb1_tue = 0,000%`, `b1_phx5_occ = 0,000%`, `b1_den7_occ = -3,920%`; mean `-0,018%`, `mean/p95/max = 67,75 / 124,20 / 236,81 ms`, Peak RSS `747,24 MiB`). Nguyên nhân vật lý đã chứng minh: (i) trên tòa nhà lạnh dị thể thật (`b2/fairbanks_2`, `-19°C`), các phòng góc nhỏ cần xung `3,39–6,09 K > 3,0 K` (vượt toàn bộ dải `[294, 297 K]`) để chịu dù chỉ 1 bước OFF (`1.295/1.296` chu kỳ bị loại trên `b2`, `576/576` trên `b1`); (ii) ở chuyển mùa (`b1/denver_7`), trễ cảm biến + đối lưu ngẫu nhiên gây `8/14` lần abort khiến $\Delta C = +2,36\times 10^{-5}$ lớn gấp `24×` phần tiết kiệm $\Delta(E+G) = -9,73\times 10^{-7}$. **Loại luôn Anti-Phase (Task 18.3).**
  - **Task 18.2 (`H2-only`, `she_pooled_id=0`, [`task182_h2_short_screen.json`](../eval/evidence/task182_h2_short_screen.json) & [`task182_h2_short_screen_v2.json`](../eval/evidence/task182_h2_short_screen_v2.json)) — DỪNG SỚM:** Sau khi sửa lỗi thiếu tempering và prewarm bồn mù (khắc phục lỗi `-439%` trên Denver về `0,000%` và Phoenix `0,000%`), `v2` đạt **`+3,972%`** (cả official lẫn terminal-adjusted) trên `b2_fb2_mon_pre` (`ΔC = -0,00442`, continuation `+23,72%`), nhưng **hồi quy `-2,316%`** trên `b1_fb1_tue_pre` (`ΔC = -0,000109` bị lấn át `10,7×` bởi gas/điện preheat tăng `+0,001169`), kéo mean 4 cửa sổ chỉ còn **`+0,700%`** (`< 1,0%`, chỉ `1/4` ca thắng trong 1 khí hậu, `mean/p95/max = 98,37 / 196,42 / 408,52 ms`, Peak RSS `746,88 MiB`). Do trần danh mục 6 kịch bản `< 0,8%` và chỉ tác động trên 1 khí hậu, dừng sớm trước Stage 1A và **loại luôn Pooled ID (Task 18.3)**. Chi tiết tại **D-32** và [Technical Report](../../reports/PHYSICS_TECHNICAL_REPORT.md).
  - Không có tiến trình Python nào đang chạy. Checkpoints cục bộ lưu tại `results/ml_rl_experiments/task18_short_{h1,h2,h2_v2}/checkpoint.json`.
- **Task 16 hoàn tất.** Tái hiện được lỗi phụ thuộc tập ứng viên trong unit test. Trên sáu cửa sổ training có `0/19.099` hàng đổi phân loại free cooling, `0/1.481` lượt đổi thứ hạng hoặc bật/tắt và `0/216` bước đổi action shadow do định giá terminal. Dừng ở audit, chưa mở vòng kín hoặc đóng gói V21. [Evidence](../eval/evidence/task160_terminal_valuation_audit.json) · [Technical Report](../../reports/PHYSICS_TECHNICAL_REPORT.md).
- Job Task 16 dùng `.venv\Scripts\python.exe -m ml_rl.eval.task16_audit --with-task15`, một worker, seed `42/17321`. Checkpoint đã hoàn tất ở `results/ml_rl_experiments/task16_audit/checkpoint_with_task15.json`. Chạy với `--resume` giữ nguyên checksum. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `42/42`. Công thức và phạm vi đo ở D-30.
- **Task 15 hoàn tất, giữ Physics V13.** Nghịch đảo A thay đổi action ở Denver. Qua bốn cặp 36 bước và 72 bước chạy tiếp, loss trung bình giảm `0,00051%` trước định giá nhiệt cuối kỳ và tăng `0,00195%` sau khi định giá. B chưa triển khai vì có `0/727` lượt AHU đang chạy chạm trần tổng lưu lượng. Dừng trước 720/1152, Fast Dev và validation. [Audit](../eval/evidence/task150_hvac_device_audit.json) · [Vòng kín](../eval/evidence/task151_hvac_inverse_short.json).
- Hai job đã hoàn tất và qua kiểm tra resume không đổi checksum. Audit dùng `.venv\Scripts\python.exe -m ml_rl.eval.task15_audit` với checkpoint `results/ml_rl_experiments/task15_audit/checkpoint.json`. Vòng kín A dùng `ml_rl.eval.task15_screen` với checkpoint `results/ml_rl_experiments/task15_inverse_short/checkpoint.json`. D-29 lưu phương trình và điều kiện đánh giá. Kiểm thử lịch sử `48/48`, liên quan `39/39`.
- **Task 14 hoàn tất, giữ Physics V13.** A làm tăng MAE trung bình ở 1/6/12/36 bước tại cả ba khí hậu. B giảm MAE 36 bước tại Denver `43,19%`, đồng thời tăng ở Fairbanks `4,86%` và Phoenix `21,52%`. Dừng ở đánh giá dự báo, chưa mở vòng kín 720 bước, Fast Dev hoặc validation. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `33/33`. [Evidence observer](../eval/evidence/task140_observer_replay.json).
- Replay Task 14 khởi đầu từ `24169fd` và đã hoàn tất ba ca với sáu cửa sổ bằng `.venv\Scripts\python.exe -m ml_rl.eval.task14_replay`. Dùng một worker, seed `42/17321`. Checkpoint cục bộ ở `results/ml_rl_experiments/task14_replay/checkpoint.json`. Cờ `--resume` kiểm tra SHA và bỏ qua cả ba ca đã lưu khi giao thức khớp. Mô hình, điều kiện so sánh và giới hạn kết luận nằm ở D-28.
- **Task 13 hoàn tất, giữ Physics V13.** Sáu cửa sổ dự báo cho thấy A giảm MAE 36 bước chủ yếu ở một cửa sổ Fairbanks. Mức giảm tại Phoenix là `0,000706 K`, còn Denver giữ nguyên. B chỉ chấp nhận một cập nhật nhỏ `G_am` và làm sai số 1 bước tăng ở cửa sổ đó. Dừng trước vòng kín 720 bước. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `27/27`. [Evidence nhận dạng và phân rã forcing](../eval/evidence/task130_identification_replay.json).
- Phát lại Task 13 bằng `.venv\Scripts\python.exe -m ml_rl.eval.task13_replay`, một worker, seed `42/17321`. Job đã hoàn tất ở `results/ml_rl_experiments/task13_replay/checkpoint.json`. `--resume` kiểm tra checksum nguồn và protocol rồi bỏ qua ca hoàn tất. Công thức và giới hạn tại D-27.
- **Task 12 hoàn tất, giữ Physics V13.** A cân bằng nhiệt đến sai số số học nhưng MAE 36 bước tăng ở cả ba ca. B giảm MAE ở Fairbanks và Phoenix, tăng ở Denver. Khi thay đổi thật trong vòng kín, B giảm loss trung bình `0,01836%` trên ba cửa sổ 36 bước, dưới ngưỡng 1%. Dừng ở vòng ngắn. Kiểm thử lịch sử `48/48` và kiểm thử liên quan `22/22` đạt. [Evidence dự báo](../eval/evidence/task120_open_loop.json) · [Evidence vòng kín](../eval/evidence/task122_wall_control.json).
- Phát lại kiểm toán bằng `.venv\Scripts\python.exe -m ml_rl.eval.task12_open_loop`. Hàm `ml_rl.eval.task12_wall_trial.build_wall_trial_source()` sinh `results/task12_wall_policy.py` từ V13. Vòng kín dùng `.venv\Scripts\python.exe -m ml_rl.eval.task12_matched_control wall results/task12_wall_policy.py`. Hai job đã hoàn tất, hỗ trợ `--resume`. Một worker, seed `42/17321`. Công thức và giới hạn nằm ở D-26.
- **Task 10 đã hoàn tất và giữ Physics V13.** Oracle đổi 72/72 hành động trong bốn ca training Fairbanks/Phoenix. Loss trung bình trên simulator giảm 3,912% trong 18 bước can thiệp và giảm 0,261% khi tính cả 72 bước chạy tiếp. Ngưỡng mở NMPC online là 1%. Mã chạy nằm ở commit `ddc269d`, công thức và giới hạn ở D-25. Vòng oracle đã dừng và phiên bản nộp tiếp tục là V13. [Checkpoint và evidence](../eval/evidence/task100_oracle_screen.json).
- Oracle có thể phát lại bằng `.venv\Scripts\python.exe -m ml_rl.eval.task10_runner`. Job đã hoàn tất ở `results/ml_rl_experiments/task10_local_oracle/checkpoint.json`. `--resume` dùng lại các cặp đã hoàn tất nếu SHA nguồn, simulator và cấu hình khớp. Một worker, ngưỡng RAM 250 MiB. Kiểm thử lịch sử `48/48`, kiểm thử liên quan `19/19` đạt.
- Task 9 bắt đầu tại `3e0a0fc`. Kiểm toán đối chứng V13 hoàn tất 4×720 bước trên Fairbanks và Phoenix ở `building_train_1` và `building_train_2`, seed `42/17321`, một worker. [Evidence](../eval/evidence/task90_v13_energy_headroom.json). Dữ liệu công tơ và trạng thái simulator chỉ vào observer của benchmark. Policy nhận observation như cũ.
- **Task 9 hoàn tất. Giữ V13 làm ứng viên Kaggle.** Planner chuyển tải lạnh cập nhật mỗi 30 phút, dùng chân trời 3 giờ và để V13 quyết định mỗi 5 phút. Hai ca Phoenix 720 bước đều hòa V13 về C/E/G và nhiệt tích trữ ròng cuối kỳ. Trong 240 lượt lập kế hoạch, không có đề xuất đổi mục tiêu. Điểm trung bình `0,0106622892` ở cả hai cấu hình, mức cải thiện 0% so với yêu cầu 1%. Dừng sau sàng lọc, chưa dùng Fast Dev hoặc validation và chưa đóng gói V15. [Evidence sàng lọc](../eval/evidence/task91_v15_hot_screen.json).
- Job `task91_v15_hot_screen` đã hoàn tất, mỗi episode đã lưu checkpoint. Bản thử cục bộ ở `results/task9_hot_planner.py` và `results/task9_run_hot.py`. Bộ kiểm thử lịch sử `48/48` và kiểm thử liên quan `18/18` đạt. Cấu hình planner và mã nguồn V13 có checksum trong evidence. Hướng lập lịch boiler đã loại ở bước kiểm toán theo D-24.
- **Task 8 đã hoàn tất.** V13 vẫn là file người dùng đã chấp nhận để submit Kaggle. Sau 13 episode sàng lọc, bản thử V14 chỉ dùng OAT đã khóa trước Fast Dev. Fast Dev giảm `0,00097%`, còn validation ngoài Fast Dev tăng `0,01873%`. Fairbanks 7 xấu hơn `0,04306%`, Singapore 7 bằng điểm. Bản thử lưu ở `results/task8_trial_archive/` và registry giữ V13. Tất cả job đã kết thúc.
- Kết quả Task 8 tại `ml_rl/eval/evidence/task81_v14_training_screen.json` và `ml_rl/eval/evidence/task84_v14_oat_confirmation.json`. Mỗi lần chạy theo một worker, seed `42/17321`, checkpoint theo episode. Bộ lọc `--validation-scenarios` chỉ nhận các ca `validation_set` ngoài `fast_dev`. Kiểm thử lịch sử `48/48`, kiểm thử liên quan sau khi lưu bản thử `15/15`, kiểm thử tổng hợp bản thử `6/6`.
- Codex nhận bàn giao Task 7 tại `7f84879f2c85d1e58beb61b12639a11e1a0dfbcf`. Checkpoint Task 1.1 là `9ed5cea70c606396e3bdd38ef90b9d3b8ebb27a0`.
- **Đã hoàn thành Task 7.** Gói [`v_13_physics.py`](../../submissions/physics/adaptive_empc/v_13_physics.py) dùng cấu hình `causal_internal_gains=1` đã kiểm chứng. Fast Dev 4×2.016 ghép cặp đạt `0,0078625683` so với `0,0078845441` của V11, giảm `0,279%` và thắng ở cả bốn ca.
- V13 có 8.064 hành động hợp lệ và 0 fallback trên Fast Dev. Inference trung bình `13,48 ms/step`, peak RSS `458,12 MiB`, tổng thời gian các episode V13 `841,1 s`. Đối chứng chạy cùng runner có thời gian `910,5 s`. Evidence đầy đủ tại `ml_rl/eval/evidence/task73_v13_fast_dev.json`.
- Task 6 trên nền V11 đã lưu V12 ở trạng thái `Experimental`. Các số dưới đây là kết quả của Task 6.
  - **Kiểm toán định lượng Audits #1–#3 trên `training_set` (`b1`, 5 khí hậu, 720 bước):**
    - **Audit #1 (EMPC vs Simulator thực):** Sai số dự đoán 1 bước của 3R3C rất thấp (`0.0277–0.0602 K` MAE), điện năng chính xác `< 1.8%` (sau khi tính bơm `150 W`), gas chính xác `-1.20%` trên Fairbanks nhưng định giá cao hơn thực tế trên khí hậu chuyển mùa khi bồn nước đã tích sẵn `340 K` (`denver_7 +38.8%`).
    - **Audit #2 (Bỏ pruning top-16):** `0.000%` trên Fairbanks/Phoenix/Singapore và làm xấu điểm `+1.339%` Denver / `+1.667%` Atlanta → **chứng minh pruning top-16 không bỏ sót nghiệm tốt hơn**.
    - **Audit #3 (Lưới `(T_cmd, P_static)` dày hơn + không pruning):** cải thiện tối đa `-0.005%` trên khí hậu nóng nhưng làm xấu `+1.69%..+1.91%` khí hậu chuyển mùa → **lưới ứng viên không phải nút thắt**.
  - **Ablation cấu trúc trên `training_set`:** Loại bỏ `S1` (zero-leak `q_bias`, `+0.110%`), `S2` (envelope-damped `val_bank`, `+0.012%`; ghép `S4+S2` kém hơn `S4` đơn lẻ), `S3` (giảm giá gas dư bình `0.05×`, `+0.381%`), và `V12A` (directional `_err_pos_ema`, `+0.297%` Phoenix). Ứng viên thắng trên `training_set` là **`V12_S4_PROTECTED`** (loại bỏ double-buffering `goal_off` + hạ `err_floor`/`margin_min` có bảo vệ lạnh sâu `oat_k < band_lo - 6 K`: `-0.411%` trung bình 5 khí hậu `b1`).
  - **Đóng gói & Out-of-sample Fast Dev 4×2016 (`submissions/physics/adaptive_empc/v_12_physics.py`, `source_sha256 = fe00bb7d...`, `ml_rl/eval/evidence/task60_v12_physics_fast_dev.json`):** **`0.00789341`** (**`+0.0581%` KÉM HƠN `v_9_plus = 0.00788883`** và **`+0.1125%` KÉM HƠN `v_11_physics = 0.00788454`**; `C = 0.00009473` tăng trên các tòa nhà nhỏ chưa thấy `b8` 30 zone / `b7` 36 zone do độ dốc phạt comfort $\lambda_c = 0.12/V$ lớn gấp tới $2,8\times$ so với tòa nhà lớn, lấn át phần tiết kiệm `E+G` hơn $2\times$). **`0` invalid actions**, `13.63 ms/step`, `0.0` parity khi tắt cờ `v12_single_buffer_nv=0`, pass `python -I` mock `SmartBuildingsInferenceServer`.
  - Task 6 ưu tiên V11 với `0.00788454` và lưu V12 với `NOT_RECOMMENDED_OVER_V11` làm bằng chứng ablation cho Technical Report.
  - **Tóm tắt Task 5 trước đó (`80c359c`, `v_11_physics.py`, `source_sha256 = 94bf2f9e...`):** Sửa lỗi ghép chéo đa AHU `cold_def -> ahu_cold` trong `force_cold` + gỡ cắt `oat_k >= 263 K` của `pre_tau_gate`, đạt `-0.674%` (`b1/fairbanks_1`), `-0.546%` (9-AHU `b2/fairbanks_2`), Fast Dev 4×2016 **`0.00788454`** (`C: -1.12%`, `E: -0.030%`, `G: -0.057%`).
- Codex nhận Task 7 tại `7f84879` và hoàn thành 12 episode sàng lọc 720 bước trên `training_set` với V11 làm đối chứng. Các lần chạy ablation độc lập dùng `V13_TUNE` và lưu theo tiền tố `task71_v13_` trong `results/ml_rl_experiments/`. Evidence `ml_rl/eval/evidence/task70_v13_training_screen.json` liên kết SHA nguồn, cấu hình, split và simulator của từng lần chạy.
- Vòng ghép cặp 1.152 bước hoàn tất dưới `task72_v11_training_long` và `task72_v13_gains_long`. Cờ `causal_internal_gains` giảm trung bình `0,085%` qua hai ca. Denver xấu hơn `0,847%` và Singapore tốt hơn `0,222%`. Ba hướng OFF rollout, nhiệt dư bồn và RLS đối xứng đã bị loại tại vòng ngắn.
- Fast Dev đã hoàn tất dưới `task73_v13_fast_dev_confirmatory` với một worker và seed `42/17321`. Các ablation và Fast Dev dùng nguồn ở `b28c7ff` với các override trong evidence. SHA nguồn gói nộp khác SHA nguồn chạy đó do bật mặc định cờ tải nhiệt, và SHA cấu hình hiệu lực trùng khớp.
- Hai bộ regression đạt `48/48` và `97/97`. Kiểm thử lại gói nộp và registry đạt `20/20`, gồm entrypoint `python -I` với mock Kaggle. Các job Task 7 đã kết thúc. Tập `validation_set`, `strict_final_ood` và benchmark 30×8.640 nằm ngoài đợt đánh giá.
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

1. **Task 18 đã kết thúc sạch theo đúng quy tắc dừng sớm:** cả H1 (`Switched AHU Duty-Cycling`) lẫn H2 (`Capacity-Constrained Reachability Preheat`) đều không đạt cổng đa khí hậu & cổng cải thiện trung bình $\ge 1,0\%$ (kể cả sau terminal adjustment) tại Short Screen; các thành phần tùy chọn Task 18.3 (Anti-Phase, Pooled ID) không đủ căn cứ mở. Không đóng gói `v_22_physics.py`, không chạm `fast_dev`/`validation_set`/`strict_final_ood`.
2. **Ứng viên cuối cùng được giữ lại cho Kaggle là `submissions/physics/adaptive_empc/v_13_physics.py`** (`source_sha256 = 3eabc07c...`, **`Kaggle Public 0.00941`**, Fast Dev `0.00786257`). Toàn bộ bằng chứng nằm ở `D-31`, `D-32`, `ml_rl/eval/evidence/task17_*.json`, `ml_rl/eval/evidence/task18*.json` và `reports/PHYSICS_TECHNICAL_REPORT.md`.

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
