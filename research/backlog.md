# Giả thuyết cần kiểm tra

Ưu tiên hiện tại dùng kết quả ghép cặp với B0 và các chẩn đoán development. Dùng số đo mới nhất để chọn hướng trước mỗi vòng.

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Kiểm tra khi nào việc nhả vùng theo tín hiệu nhiệt làm tăng phạt tiện nghi đủ lớn để bù chi phí HVAC của việc giữ mục tiêu comfort. | Bắt đầu từ ca thắng `building_train_2/denver_8` và ca thoái lui `building_train_1/fairbanks_1`. Dùng số đo tổng hợp được cấp phép theo cửa sổ quanh lúc nhả vùng để đối chiếu độ lệch tín hiệu nhiệt, phạt tiện nghi, năng lượng và phát thải. Tìm mẫu lặp lại trên các ca development khác trước khi chọn điều kiện thử. | Xác định điều kiện quan sát được có thể giữ mục tiêu comfort một cách chọn lọc. | Chẩn đoán development trước. Chỉ thử biến thể nếu thấy hiệu ứng lặp lại trên nhiều ca. |

## Hướng đã thử

**Ước tính nhiệt độ nước nóng khi thiếu cảm biến.** Vòng 4 bác ứng viên sau 20 cặp development với 6 worker. Cả 20 ca hòa và local proxy chênh 0%. Metadata lúc chạy cung cấp số đo trực tiếp ở cả 172.800 bước development, nên nhánh ước tính không kích hoạt. Chỉ thử lại trên một tập hợp lệ có ca thực sự thiếu cảm biến, sau khi kiểm tra các trường observation tại interface lúc chạy và xác nhận nhánh ước tính được sử dụng trong smoke. [Báo cáo](rounds/round-004-water-temperature-observer/report.md) · [Chẩn đoán](rounds/round-004-water-temperature-observer/validation.json)

**Siết ngưỡng gán lượt rời đi theo vùng.** Vòng 3 bác ngưỡng cố định 0,25 người sau 20 cặp development. Local proxy tăng 0,06976% và ứng viên thua 19/20 ca. Số lượt vùng-bước nhả comfort giảm 15,59%. Phạt tiện nghi giảm khi cộng trên 20 ca, với phần giảm tập trung ở một ca Denver, trong khi chi phí năng lượng và phát thải tăng. Chỉ thử lại biến thể ngưỡng khi có bằng chứng về điều kiện quan sát được giúp nhận ra các ca có lợi trên nhiều tòa nhà. [Báo cáo](rounds/round-003-occupancy-confidence/report.md) · [Chẩn đoán](rounds/round-003-occupancy-confidence/validation.json)

**Hysteresis cho điểm vận hành AHU.** Vòng 2 bác ứng viên sau 20 cặp development. Local proxy tăng 0,01683%. Có 14.539 lượt giữ điểm khi AHU bật và 0 lượt giữ khi tắt. Ca Atlanta có chuỗi lệnh đối chiếu ghi số lần đổi bật/tắt trong vòng 15 phút tăng 21 → 24. Chỉ thử lại khi có số đo trên nhiều ca cho thấy những lần bật/tắt ngắn ở tải ổn định đóng góp đáng kể vào chi phí và xác định được những bước có thể giữ lệnh cũ mà vẫn đạt tiện nghi. [Báo cáo](rounds/round-002-ahu-hysteresis/report.md) · [Chẩn đoán](rounds/round-002-ahu-hysteresis/validation.json)

**Khởi động sưởi theo tốc độ hồi nhiệt từng vùng.** Vòng 1 bác ứng viên sau 20 cặp development. Local proxy tăng 0,03088%. Nhánh thích nghi kích hoạt ở 2/4 ca Fairbanks. Trong ca Fairbanks thoái lui nhiều nhất, phạt năng lượng và carbon trước giờ làm giảm nhẹ, đồng thời phạt tiện nghi đầu giờ tăng. Chỉ thử lại khi có số đo sai số dự báo giờ đạt tiện nghi theo vùng trong các buổi sáng lạnh và bằng chứng rằng thay đổi thời điểm sưởi có hiệu lực trên nhiều ca hơn. [Kết quả vòng 1](rounds/round-001-zone-recovery/report.md)

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).
