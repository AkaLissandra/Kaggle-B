# Giả thuyết cần kiểm tra

Ưu tiên hiện tại dùng kết quả ghép cặp với B0 và các chẩn đoán development. Dùng số đo mới nhất để chọn hướng trước mỗi vòng.

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Tăng độ tin cậy cần thiết để nhả vùng comfort trong thermal occupancy sensing. | B0 nhả vùng ở cả 20 ca development, ghi 141.809 lượt vùng-bước đã nhả. Kiểm tra số lượt gán vùng, cú nhảy residual và các ca comfort suy giảm trùng thời điểm nhả vùng bằng số đo tổng hợp được cấp phép. | Hạn chế gán nhầm ở ca tải thay đổi nhanh. | Chẩn đoán và một biến thể ngưỡng. Dùng tắt cơ chế làm ablation nếu cần kiểm tra nguyên nhân. |

## Hướng đã thử

**Hysteresis cho điểm vận hành AHU.** Vòng 2 bác ứng viên sau 20 cặp development. Local proxy tăng 0,01683%. Có 14.539 lượt giữ điểm khi AHU bật và 0 lượt giữ khi tắt. Ca Atlanta có chuỗi lệnh đối chiếu ghi số lần đổi bật/tắt trong vòng 15 phút tăng 21 → 24. Chỉ thử lại khi có số đo trên nhiều ca cho thấy những lần bật/tắt ngắn ở tải ổn định đóng góp đáng kể vào chi phí và xác định được những bước có thể giữ lệnh cũ mà vẫn đạt tiện nghi. [Báo cáo](rounds/round-002-ahu-hysteresis/report.md) · [Chẩn đoán](rounds/round-002-ahu-hysteresis/validation.json)

**Khởi động sưởi theo tốc độ hồi nhiệt từng vùng.** Vòng 1 bác ứng viên sau 20 cặp development. Local proxy tăng 0,03088%. Nhánh thích nghi kích hoạt ở 2/4 ca Fairbanks. Trong ca Fairbanks thoái lui nhiều nhất, phạt năng lượng và carbon trước giờ làm giảm nhẹ, đồng thời phạt tiện nghi đầu giờ tăng. Chỉ thử lại khi có số đo sai số dự báo giờ đạt tiện nghi theo vùng trong các buổi sáng lạnh và bằng chứng rằng thay đổi thời điểm sưởi có hiệu lực trên nhiều ca hơn. [Kết quả vòng 1](rounds/round-001-zone-recovery/report.md)

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).
