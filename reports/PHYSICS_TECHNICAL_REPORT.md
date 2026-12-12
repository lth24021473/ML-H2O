# Technical Report · Kết thúc vòng phát triển Physics

Physics V13 là bản được giữ lại với Kaggle Public `0.00941` đã xác nhận. Điểm Private Leaderboard chưa có. Task 16 kiểm tra xem việc định giá nhiệt tích trữ theo cả tập ứng viên có làm lệch quyết định của V13 trong các tình huống vận hành đã quan sát hay không. [Kết quả Kaggle đã xác nhận](../ml_rl/eval/evidence/kaggle_public_leaderboard_2026-12-12.json)

## Phép thử

V13 dùng nhiệt độ gió hồi trung bình trên toàn bộ tập ứng viên để xác định có thể làm mát bằng gió ngoài hay không. Bản thử tính trung bình theo từng ứng viên với giả định lưu lượng thông gió cuối chân trời bằng nhau giữa các zone của cùng AHU. Cách này giữ nguyên mô hình nhiệt, horizon, trọng số, ngưỡng, phép lọc ứng viên và hệ số định giá của V13. Đổi một hàng không còn có thể làm đổi hệ số của hàng khác.

Đặt $B_{c,m}$ là phần tồn kho lạnh có thể sử dụng của ứng viên $m$ quy về công suất tương đương một bước. Phần thay đổi objective do bản thử là

$$
\Delta J_m = -B_{c,m}(c_{c,m}-c_{c,\mathrm{shared}}).
$$

$B_{c,m}$ tính bằng W vì nhiệt dung được chia cho $\Delta t=300~\mathrm s$. Nhân $B_{c,m}$ với $\Delta t$ cho J. Hệ số $c_c$ đổi W sang điểm trong objective nhiều bước. Phần air và thermal mass được tính riêng, trong đó mức nhiệt hữu ích của mass phụ thuộc thời gian còn lại và hằng số thời gian trao đổi. Chi phí quạt vẫn có khi dùng gió ngoài để làm mát. Bản thử giữ cách định giá V13 để cô lập ảnh hưởng của tập ứng viên. [Phương trình và phạm vi](../ml_rl/docs/DECISIONS.md)

## Kết quả

Unit test tạo hai ứng viên có nhiệt độ hồi gần 294 K và 298 K với OAT 263 K. Khi nhân bản hàng nóng, V13 đổi hệ số làm mát của những hàng cũ. Bản thử giữ đúng objective từng hàng khi tính riêng, thêm bản sao, bỏ hàng hoặc đổi thứ tự.

| Cửa sổ training | Lượt định giá cuối kỳ | Hàng đổi phân loại | Bước đổi action do định giá |
|---|---:|---:|---:|
| Bốn ca mới Denver và Atlanta | 1.016 | 0/15.235 | 0/144 |
| Fairbanks gần ngưỡng | 324 | 0/2.001 | 0/36 |
| Denver Task 15, giữ HVAC inverse trong cả hai nhánh | 141 | 0/1.863 | 0/36 |

Tập ứng viên sau pruning, độ lớn terminal credit, thứ hạng và chọn bật/tắt đều khớp trong từng cặp. Ở ca Denver cũ, bật HVAC inverse đổi 20/36 action thử trên lịch sử V13. Đổi riêng cách tính terminal trong cùng HVAC inverse đổi 0/36. Replay tái tạo đúng hash đầu/cuối và C/E/G của nhánh V13 ở Task 15. Đường chạy inverse thực tế của Task 15 có lịch sử khác sau khi phát lệnh mới, nên phép đo này chỉ định lượng độ nhạy ở trạng thái V13. [Kết quả kiểm toán và checksum](../ml_rl/eval/evidence/task160_terminal_valuation_audit.json) · [Vòng kín Task 15](../ml_rl/eval/evidence/task151_hvac_inverse_short.json)

Task 16 dừng ở audit vì chưa quan sát được tác động lên action. Các giá trị C/E/G được lưu là của tuyến V13 gửi lệnh vào simulator. Loss vòng kín, năng lượng thiết bị và diễn biến tồn kho dưới bộ điều khiển sửa đổi chưa được đo. Không mở 720/1152, Fast Dev hoặc validation, không đóng gói V21. Kiểm thử lịch sử đạt 48/48 và kiểm thử liên quan đạt 42/42. Resume giữ nguyên SHA-256 của checkpoint hoàn tất. [Bàn giao](../ml_rl/docs/HANDOFF.md)

---

## Vòng nghiên cứu độc lập Physics thuần túy & Kiểm chứng `V22 SHE-MPC` (Tasks 17–18)

Sau Task 16, một vòng nghiên cứu độc lập từ nguyên lý nhiệt động lực học đã khảo sát 6 giả thuyết mới ngoài không gian cải tiến cục bộ của V13, lưu trữ tái lập kiểm toán 7 kịch bản `training_set` × 720 bước cùng các mô hình LP/MILP đơn giản hóa tại [`task17_physics_audit_archive.json`](../ml_rl/eval/evidence/task17_physics_audit_archive.json), loại 4 giả thuyết có trần quá thấp hoặc không khả thi thời gian thực (trữ nhiệt ngày–đêm trên lõi có trần LP 72h lý tưởng chỉ `0,18%–1,10%`; MILP toàn tòa nhà `0,5–15 s/step`; MHE/occupancy độc lập `<0,2%`; shoulder TDM gộp vào H1), và đưa 2 giả thuyết mạnh nhất vào triển khai cô lập (`V22 SHE-MPC`, khóa nguyên `v_13_physics.py`, Gate P0 `48/48 + 7/7` tests PASS, parity `0,0` khi tắt hết cờ, `0` invalid/fallback).

| Nhánh kiểm chứng (Short Screen ghép cặp, có continuation không reset observer) | Official Mean % | Terminal-Adj Mean % | Từng cửa sổ (`official %`) | Runtime thực đo (`mean / p95 / max ms`) | Peak RSS (`MiB`) | Kết luận |
|---|---:|---:|---|---:|---:|---|
| **H1-only** (`Switched AHU Duty-Cycling`, 4 ca × `36+72`b) · [Evidence](../ml_rl/eval/evidence/task181_h1_short_screen.json) | `-0,018%` | `-0,018%` | `b2_fb2`: `0,00%`; `b1_fb1`: `0,00%`; `b1_phx5`: `0,00%`; `b1_den7`: **`-3,92%`** | `67,75 / 124,20 / 236,81` | `747,24` | **Dừng sớm (Bác bỏ)** |
| **H2-only v2** (`Reachability Preheat`, `pooled_id=0`, 4 ca × `84+36`b) · [Evidence](../ml_rl/eval/evidence/task182_h2_short_screen_v2.json) | `+0,700%` | `+0,700%` | `b2_fb2`: **`+3,97%`**; `b1_fb1`: **`-2,32%`**; `b1_den7`: `0,00%`; `b1_phx5`: `0,00%` | `98,37 / 196,42 / 408,52` | `746,88` | **Dừng sớm (Không đạt cổng)** |

**Hai kết luận vật lý then chốt cho báo cáo kỹ thuật:**
1. **Bác bỏ H1 (Switched AHU Duty-Cycling) trên tòa nhà dị thể thực:** Mô hình MILP 2 nhóm đơn giản hóa (`50 m²`, cố định $P=200\text{ Pa}$) dự báo tiết kiệm `13%–62%`, nhưng trên simulator dị thể thật (`b2/fairbanks_2`, `-19°C`), các phòng góc nhỏ có tỷ số $U_{\text{ext}}/(C_a/\Delta t)$ cao khiến biên độ xung cần thiết để chịu dù chỉ 1 bước OFF là $\Delta T_{\text{pulse}} = \Delta T_{\text{drop}}/s_{jj} \in [3{,}39,\; 6{,}09]\text{ K} > 3{,}0\text{ K}$ (vượt toàn bộ dải tiện nghi `[294, 297 K]`, làm loại `1.295/1.296` chu kỳ trên `b2` và `576/576` trên `b1`). Ở chuyển mùa khả thi (`b1/denver_7`), trễ cảm biến và đối lưu ngẫu nhiên gây `8/14` lần hủy coast sớm, khiến tăng comfort loss $\Delta C = +2{,}36\times 10^{-5}$ lấn át `24×` phần tiết kiệm $\Delta(E+G) = -9{,}73\times 10^{-7}$.
2. **Giới hạn kinh tế của H2 (Capacity-Constrained Reachability Preheat):** H2 khắc phục thực sự sự cố bão hòa coil sáng Thứ Hai cực đoan trên tòa nhà vỏ nhẹ (`b2_fb2_mon_pre`: `+3,97%` ở v2 / `+6,45%` ở v1, continuation `+23,72%`), nhưng trên sáng lạnh vừa (`b1_fb1_tue_pre`), việc xóa sai số comfort rất nhỏ (`ΔC = -0,000109`) tiêu tốn `10,7×` năng lượng preheat tăng thêm (`Δ(E+G) = +0,001169`, hồi quy `-2,32%`). Do không đạt cổng cải thiện trung bình $\ge 1{,}0\%$ và $\ge 2$ khí hậu, cả hai thành phần tùy chọn Task 18.3 (Anti-Phase, Pooled ID) bị loại, không mở holdout và không đóng gói `v_22_physics.py`. **Physics V13 (`0.00941` Kaggle Public) được xác nhận là bản giữ lại cuối cùng.** [Quyết định D-32](../ml_rl/docs/DECISIONS.md)
