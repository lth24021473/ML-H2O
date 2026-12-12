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
