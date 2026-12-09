# Lộ trình phát triển ML/RL độc lập (`ml_rl/`)

Lộ trình nghiên cứu đã thống nhất cho nhánh `ML_RL` (tách biệt với nhánh Physics, hướng tới kết hợp Hybrid sau khi cả hai đạt hiệu quả độc lập).

---

## Tổng quan các giai đoạn

| Giai đoạn | Task | Mục tiêu chính | Trạng thái |
|---|---|---|---|
| **Giai đoạn 0** | Task 0.1 | Tổ chức lại `submissions/`, chuẩn hóa `registry.json` & sửa tương thích đường dẫn | **HOÀN THÀNH** (`8c73790`, `10b78cf`) |
| **Giai đoạn 0** | Task 0.2 | Hạ tầng thực nghiệm `ml_rl/`, phân chia 6 tầng dữ liệu, kiểm tra leakage, `ExperimentLogger`, khóa 4 frozen baselines & Fast Dev Benchmark (4×2016) | **HOÀN THÀNH** (`005962f`, `83ba719`, `e7b49d8`) |
| **Giai đoạn 0** | Task 0.3 | Scale-free Observation Representation (`25/12/22/20` + graph), `HybridActionCodec`, `SmartBuildingMLRLEnv` wrapper & tài liệu Feature/Action Contract | **HOÀN THÀNH** (`d897343`, `0cd8dc6`, `9ae8675`) |
| **Giai đoạn 1** | Task 0.4 | Offline Dataset Collection Pipeline (zero-pickle NPZ, atomic write, SHA-256, resume, leakage guard, controlled exploration, validator, streaming reader) & Pilot 5×288 | **HOÀN THÀNH** (`b4f05dc`) |
| **Giai đoạn 1–2** | **Task 1.1** *(Tiếp theo)* | Thu thập Expert BC Dataset 7 ngày (`20×2016` = 40.320 transitions từ `training_set` bằng `v_9`) & xây dựng mô hình **Scale-Free Behavior Cloning Baseline (`ml_bc_v1`)** | **CHỜ PHÊ DUYỆT** |
| **Giai đoạn 3** | Task 1.2 | Cải tiến kiến trúc (Hierarchical Set/GNN/Attention + temporal context), cải tiến loss (class-balanced discrete + active-masked continuous + comfort-aware weighting), đánh giá closed-loop trên `fast_dev` & `validation_set` | Chưa bắt đầu |
| **Giai đoạn 4** | Task 2.1 | Mở rộng dữ liệu đa dạng (`30 ngày` + `v_7`/`pid_water` + controlled exploration dataset) & huấn luyện **Offline RL (IQL / CQL / AWR)** khởi tạo từ BC | Chưa bắt đầu |
| **Giai đoạn 4–5** | Task 2.2 | DAgger / Online RL tinh chỉnh (nếu tài nguyên GPU/RAM và kết quả Offline RL chứng minh mang lại cải thiện thực chất) | Chưa bắt đầu |
| **Giai đoạn 5** | Task 3.1 | Đánh giá `dev_ood` (3 trục `building`/`weather`/`combined`), Ablation Study, và đánh giá 1 lần duy nhất trên `strict_final_ood` tại mốc chốt | Chưa bắt đầu |
| **Giai đoạn 6** | Task 3.2 | Tối ưu inference (thuần NumPy hoặc PyTorch gọn nhẹ), kiểm tra runtime 8.640 bước, đóng gói submission đăng ký `submissions/machine_learning/` hoặc `submissions/reinforcement_learning/` & chuẩn bị tích hợp Hybrid | Chưa bắt đầu |

---

## Nguyên tắc mở rộng giữa các giai đoạn

1. Chia từng bước thành task nhỏ có tiêu chí nghiệm thu rõ ràng và dừng review sau mỗi task.
2. Mọi bước thu thập dữ liệu, benchmark và huấn luyện dài phải có **checkpoint + `--resume`** để chuyển giao mượt giữa các AI Coding Agent.
3. Không chuyển sang Offline RL / Online RL nếu chưa có Behavior Cloning baseline độc lập chạy ổn định closed-loop trên `fast_dev` (không NaN/Inf, không nổ comfort loss, giữ hành động hợp lệ trên mọi quy mô tòa nhà).
4. Chỉ mở khóa `strict_final_ood` đúng một lần tại mốc nghiệm thu cuối (Task 3.1), không bao giờ dùng để chọn model hay tinh chỉnh hyperparameter.
