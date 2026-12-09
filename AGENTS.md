# AGENTS.md — Quy tắc làm việc cho AI Coding Agents (Nhánh `ML_RL`)

Tài liệu này là hợp đồng vận hành chuẩn giúp nhiều AI Coding Agent (Antigravity, Codex, v.v.) tiếp quản công việc liền mạch trên nhánh `ML_RL` mà không mất ngữ cảnh, không vi phạm luật thi và không chạy lại từ đầu các tiến trình dài.

---

## 1. Khởi động phiên mới (BẮT BUỘC đọc theo thứ tự)

Trước khi sửa bất kỳ file nào hoặc chạy lệnh nặng, agent tiếp quản **phải** thực hiện:

1. Đọc tài liệu bàn giao:
   - `ml_rl/docs/HANDOFF.md` (trạng thái hiện tại, tiến trình đang chạy, checkpoint, blocker, bước tiếp theo).
   - `ml_rl/docs/PROGRESS.md` (các task đã xong, commit SHA, kết quả test gần nhất).
   - `ml_rl/docs/DECISIONS.md` (các quyết định kỹ thuật đã chốt để không lặp lại lỗi cũ).
   - `ml_rl/docs/ROADMAP.md` (lộ trình tổng thể) và `ml_rl/docs/FEATURE_AND_ACTION_CONTRACT.md` (khi làm việc với model/data).
2. Kiểm tra Git & tiến trình đang chạy (Windows PowerShell 5.1):
   ```powershell
   git status -sb
   git branch --show-current
   git rev-parse HEAD
   git rev-parse origin/ML_RL
   git log -n 5 --oneline
   Get-Process python* -ErrorAction SilentlyContinue | Select-Object Id, ProcessName, WorkingSet64, StartTime
   ```
3. Xác nhận đang ở đúng nhánh `ML_RL`, remote `origin = https://github.com/lth24021473/ML-H2O`, và không có process Python nặng nào đang chạy dở trước khi khởi chạy tác vụ mới.

---

## 2. Phạm vi dự án & Quy định phân nhánh

- **Cuộc thi:** NeurIPS 2026 Smart Buildings Foundation Model Competition.
- **Nhánh làm việc duy nhất của hướng ML/RL:** `ML_RL`.
- **Phân chia nhóm độc lập:**
  - Hướng **ML/RL** (`ml_rl/`): phát triển độc lập tại nhánh `ML_RL`.
  - Hướng **Physics** (thành viên khác): phát triển độc lập ở nhánh riêng. **Tuyệt đối không chỉnh sửa nhánh Physics hay nhánh `main`.**
  - Chỉ sử dụng các frozen baseline đã khóa trong `ml_rl/configs/frozen_baselines.json` (`pid_water`, `v_7`, `v_9`, `v_10`); không phụ thuộc mã mới của thành viên Physics.

---

## 3. Ràng buộc khoa học & Luật thi (KHÔNG ĐƯỢC VI PHẠM)

1. **Không sửa lõi simulator, hàm thưởng hay metric chấm điểm:**
   - Giữ nguyên `smart_buildings/smart_control/`, `score_leaderboard.py`, `baseline_returns.json`, và nội dung byte-for-byte của 18 policy lịch sử trong `submissions/`.
2. **Không Data Leakage & Khóa cứng `strict_final_ood`:**
   - Tập `strict_final_ood` (`ml_rl/configs/splits.yaml`) bị **KHÓA CỨNG**. Tuyệt đối không dùng để phát triển feature, thu thập dữ liệu, huấn luyện hay tuning.
   - Chỉ thu thập dữ liệu huấn luyện từ `training_set` (và tòa nhà procedural đã đăng ký trong dải seed `1000..1999`, đã qua `check_zone_floor_areas()` và kiểm tra không chồng lấn thời tiết holdout).
   - **Cấm dùng `v_8`, `v_10`, `ml/artifacts/*`** làm teacher hoặc dữ liệu cho ML/RL (OAT Ridge cũ đã fit trên dải thời tiết chồng lấn `dev_ood`/`strict_final_ood`). Chỉ dùng pure-physics frozen teachers: `v_9`, `v_7`, `pid_water`.
3. **Tính nhân quả & Zero-shot Generalization:**
   - Không dùng building ID, weather ID, thông tin tương lai hay trạng thái nội tại simulator.
   - Không hardcode kích thước observation/action; mọi model/codec phải hỗ trợ số lượng AHU $K$ và Zone $V$ biến thiên.
   - Thời gian (`hod`, `dow`) phải lấy trực tiếp từ vector `obs` của simulator để tránh lệch UTC/local time.
4. **Trung thực thực nghiệm:**
   - Không tạo kết quả benchmark giả, không xóa test hay nới assertion để ép PASS, không báo cáo `NOT RUN`/`SKIP` là `PASS`.
   - Không so sánh trực tiếp điểm screening 7 ngày (`fast_dev`, 2.016 bước) với điểm chính thức 30 ngày (8.640 bước) hoặc Kaggle LB.
   - Không gắn nhãn `Best` trong `submissions/registry.json` nếu chưa có benchmark 30×8.640 đầy đủ và đồng nhất.

---

## 4. Ràng buộc phần cứng & Thực thi an toàn

- **Máy cục bộ hiện tại:** Windows, 16 logical CPU cores, **15.69 GB RAM** (RAM trống thực tế thường dao động `0.5–3.5 GB`), **Intel(R) Iris(R) Xe Graphics** (iGPU, **không có GPU NVIDIA/CUDA rời**), ổ `D:` ~94 GB trống.
- **Môi trường Python:** `.\.venv\Scripts\python.exe` (chưa cài PyTorch trừ khi người dùng phê duyệt rõ).
- **Quy tắc bắt buộc khi chạy lệnh:**
  - Luôn chạy **`workers = 1`**, không khởi chạy 2 tiến trình Python simulator song song.
  - Luôn giải phóng môi trường (`env.close()` + `gc.collect()`) sau mỗi episode.
  - Benchmark, thu thập dataset và training dài **bắt buộc hỗ trợ checkpoint và `--resume`** với ngưỡng dừng an toàn theo RAM khả dụng.
  - Không chạy full benchmark `30×8640` hay training dài khi chưa có sự phê duyệt của người dùng.

---

## 5. Quy định Git & Bảo mật

- **Chỉ commit và push lên `origin/ML_RL`** sau khi review `git diff` và pass toàn bộ test liên quan.
- **Không** tự ý `merge`, `rebase`, `reset --hard`, hoặc `push --force`.
- **Không** commit dataset `.npz`, thư mục `results/`, cache, model checkpoint dung lượng lớn, credentials, API keys hay thông tin nhạy cảm. Chỉ commit mã nguồn, cấu hình, tests, tài liệu và file evidence JSON nhỏ có checksum (`ml_rl/eval/evidence/*.json`).
- **Quy ước cập nhật tài liệu bàn giao:** Sau mỗi task hoàn thành, trước khi chạy job dài, hoặc khi sắp hết quota/tạm dừng, **bắt buộc cập nhật** `ml_rl/docs/PROGRESS.md`, `ml_rl/docs/HANDOFF.md` (và `ROADMAP.md`/`DECISIONS.md` nếu có thay đổi lộ trình hoặc quyết định kiến trúc) rồi commit + push lên `origin/ML_RL`.

---

## 6. Lệnh kiểm thử chuẩn

```powershell
# Regression suite lịch sử (48 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tools -p "test_*.py" -v

# Toàn bộ unit & integration tests của ml_rl/ (44 tests)
.\.venv\Scripts\python.exe -m unittest discover -s ml_rl/tests -p "test_*.py" -v
```
