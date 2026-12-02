# Giả thuyết cần kiểm tra

Ưu tiên hiện tại dùng kết quả ghép cặp với B0 và các chẩn đoán development. Dùng số đo mới nhất để chọn hướng trước mỗi vòng.

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Thêm hysteresis vào lựa chọn điểm vận hành AHU, chỉ áp dụng khi các điểm gần bằng chi phí và vẫn giữ đủ biên comfort. | Atlanta có 21 lần đổi trạng thái trong vòng 15 phút kể từ lần đổi trước của cùng AHU. Đếm lần đổi theo tải ổn định, áp suất, nhiệt độ cấp và biên comfort trên các ca khác. | Giảm đổi action liên tiếp và năng lượng khi gần biên chuyển trạng thái. | Phép đo chẩn đoán và một biến thể trên development. |
| 2 | Tăng độ tin cậy cần thiết để nhả vùng comfort trong thermal occupancy sensing. | Đọc số lượt gán vùng, cú nhảy residual và các ca comfort suy giảm trùng thời điểm giải phóng vùng. Dùng số đo tổng hợp được cấp phép. | Hạn chế gán nhầm ở ca tải thay đổi nhanh. | Chẩn đoán và một biến thể ngưỡng. Dùng tắt cơ chế làm ablation nếu cần kiểm tra nguyên nhân. |

## Hướng đã thử

**Khởi động sưởi theo tốc độ hồi nhiệt từng vùng.** Vòng 1 bác ứng viên sau 20 cặp development. Local proxy tăng 0,03088%. Nhánh thích nghi kích hoạt ở 2/4 ca Fairbanks. Trong ca Fairbanks thoái lui nhiều nhất, phạt năng lượng và carbon trước giờ làm giảm nhẹ, đồng thời phạt tiện nghi đầu giờ tăng. Chỉ thử lại khi có số đo sai số dự báo giờ đạt tiện nghi theo vùng trong các buổi sáng lạnh và bằng chứng rằng thay đổi thời điểm sưởi có hiệu lực trên nhiều ca hơn. [Kết quả vòng 1](rounds/round-001-zone-recovery/report.md)

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).
