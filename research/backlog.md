# Giả thuyết cần kiểm tra

## Sau thermal v3 — 09/12/2026

Gate idle/heating chưa chuyển tốt sang hai ca mới của building 5; vấn đề mới nằm ở dự báo idle, dù nhánh gia nhiệt vẫn có tín hiệu cải thiện. Không sửa gate hoặc ngưỡng của v3 từ chính cohort vừa mở. Lượt tiếp theo cần giả thuyết và tập kiểm tra riêng để xử lý khả năng chuyển giữa building; chưa chạy thêm control hoặc train mới. Số liệu chỉ lưu tại [báo cáo v3](training/thermal-v3/README.md).

## Cập nhật thermal-v2 local — 07/12/2026

Đã hoàn tất thí nghiệm mở rộng cohort: 1.023.500 mẫu từ 15 ca, fit 30.000 mẫu với seed 42. MLP giảm MAE validation 11.20% so với vật lý ở trung bình 5 ca và thắng 5/5, đồng thời giảm 53.39% so với MLP v1 trên cùng cohort. Ridge v2 kém vật lý 4.82%. MLP chưa qua gate theo mode: air_cooling tại Denver/Fairbanks tăng MAE 7.12%/12.99%; hai ca không có coil_heating vẫn chưa đo. Giữ B0 và chưa tích hợp predictor. [Kết quả đầy đủ](training/thermal-v2/README.md)

Ưu tiên kế tiếp là design riêng để kiểm tra tính ổn định theo chế độ hoặc giới hạn correction bằng feature có sẵn. Không sửa gate hoặc hyperparameter của v2 sau khi xem validation; không mở test dự phòng khi chưa khóa được predictor đạt các kiểm tra. Hướng tree-residual có nhánh riêng được đặt trước, chưa train. Các ghi chú v1 bên dưới giữ lại để đối chiếu lịch sử.

Ưu tiên hiện tại dùng kết quả ghép cặp với B0 và các chẩn đoán development. Dùng số đo mới nhất để chọn hướng trước mỗi vòng.

## Ưu tiên học máy từ 07/12/2026

Pilot [thermal-v1](training/thermal-v1/REPORT.md) đã train Ridge và MLP trên 30.000 mẫu từ hai ca của building 1. Ridge giảm MAE validation 2,19%, chưa đạt ngưỡng 5%; MLP giảm MAE train 47,43% nhưng tăng MAE validation 20,28%. Không thay B0 hoặc `best_local`.

Ưu tiên tiếp theo là mở rộng dữ liệu train sang nhiều building/khí hậu, kiểm tra phân phối feature và lỗi theo chế độ HVAC, rồi chốt design mới trước khi thay model hoặc hyperparameter. Dùng validation theo building và giữ tập test sinh mới ngoài việc lựa chọn. MLP chạm giới hạn 60 epoch với cảnh báo chưa hội tụ; chưa đủ bằng chứng để kết luận tăng epoch sẽ cải thiện chuyển giao. Chỉ tích hợp predictor vào dispatch sau khi có bằng chứng dự báo vững hơn. Các ý tưởng điều khiển bên dưới vẫn là backlog đối chứng, chưa bị xóa.

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Kiểm tra khi nào việc nhả vùng theo tín hiệu nhiệt làm tăng phạt tiện nghi đủ lớn để bù chi phí HVAC của việc giữ mục tiêu comfort. | Bắt đầu từ ca thắng `building_train_2/denver_8` và ca thoái lui `building_train_1/fairbanks_1`. Dùng số đo tổng hợp được cấp phép theo cửa sổ quanh lúc nhả vùng để đối chiếu độ lệch tín hiệu nhiệt, phạt tiện nghi, năng lượng và phát thải. Tìm mẫu lặp lại trên các ca development khác trước khi chọn điều kiện thử. | Xác định điều kiện quan sát được có thể giữ mục tiêu comfort một cách chọn lọc. | Chẩn đoán development trước. Chỉ thử biến thể nếu thấy hiệu ứng lặp lại trên nhiều ca. |

## Hướng đã thử

**Dự báo gió hồi theo phương án và bổ sung điểm economizer, áp suất.** Proxy development giảm 0,10388% so với B0 trên sáu ca, thắng 5/6 nhưng dưới ngưỡng 1%. Mức giảm xuất hiện ở cả các ca sưởi và làm lạnh. Nếu thử lại, đo riêng điện quạt, điện làm lạnh và nhiệt sưởi lại trên vài cửa sổ có tải hỗn hợp để xác định phần đóng góp của từng thay đổi. Dùng số đo đó để quyết định có đáng mở rộng tìm kiếm điểm vận hành hay nên ưu tiên hướng khác. [Kết quả](rounds/round-009-flow-matched-dispatch/decision.json) · [Chẩn đoán](rounds/round-009-flow-matched-dispatch/validation.json)

**Đổi giới hạn thời gian sưởi đón giờ làm.** Vòng 7 rút giới hạn từ 3 xuống 2,5 giờ. Hai ca Fairbanks cho kết quả trái chiều, proxy trung bình giảm 0,04566%. Vòng 8 cho phép nới giới hạn lên 3,5 giờ nếu bộ điều khiển thích nghi yêu cầu. Fairbanks-1 giảm 0,05076%, Atlanta hòa. Cần đo trên nhiều ca lạnh trước khi đề xuất đổi B0. [Vòng 7](rounds/round-007-morning-preheat/validation.json) · [Vòng 8](rounds/round-008-guarded-hvac/validation.json)

**Điều chỉnh nhiệt độ nước theo tải khi trời ôn hòa.** Vòng 8 dùng ngưỡng nhiệt ngoài trời lọc 286,15 K và giới hạn tải bơm. Atlanta cải thiện 0,28045%, Fairbanks hòa vì không kích hoạt. Cần kiểm tra nhiều cửa sổ ôn hòa, đặc biệt các ca có sưởi buổi sáng, trước khi dùng cho đối chứng. [Vòng 8](rounds/round-008-guarded-hvac/validation.json)

**Hạ nhiệt nước có điều kiện sau giờ phục hồi.** Vòng 6 giới hạn setpoint ở 315 K khi thời tiết ôn hòa và tải bơm dự báo thấp. Trên hai ca Atlanta và Denver đã dùng chẩn đoán, proxy trung bình tăng 0,00384%. Chỉ thử lại khi phân tích được phần điện bơm và nhiệt nạp bồn theo cửa sổ có tải nhẹ. [Vòng 6](rounds/round-006-water-hold/validation.json)

**Tính điện bơm trong dispatch và điều chỉnh nhiệt độ nước theo tải.** Vòng 5 đo 6 ca thuộc 5 trạm thời tiết. Proxy tăng 0,00062% khi thêm chi phí bơm và tăng 0,02803% khi thêm cả nhiệt độ nước động. Nhiệt độ động thắng ở Atlanta nhưng thoái lui nhiều nhất ở Denver, trong đó phần lớn mức giảm reward theo giờ tập trung lúc 05:00–05:59. Vòng 6 kiểm tra quy tắc giới hạn hạ nhiệt nước trong tải nhẹ, sau giai đoạn phục hồi đầu giờ. [Vòng 5](rounds/round-005-manual-hydronics/validation.json) · [Design vòng 6](rounds/round-006-water-hold/design.json)

**Ước tính nhiệt độ nước nóng khi thiếu cảm biến.** Vòng 4 bác ứng viên sau 20 cặp development với 6 worker. Cả 20 ca hòa và local proxy chênh 0%. Metadata lúc chạy cung cấp số đo trực tiếp ở cả 172.800 bước development, nên nhánh ước tính không kích hoạt. Chỉ thử lại trên một tập hợp lệ có ca thực sự thiếu cảm biến, sau khi kiểm tra các trường observation tại interface lúc chạy và xác nhận nhánh ước tính được sử dụng trong smoke. [Báo cáo](rounds/round-004-water-temperature-observer/report.md) · [Chẩn đoán](rounds/round-004-water-temperature-observer/validation.json)

**Siết ngưỡng gán lượt rời đi theo vùng.** Vòng 3 bác ngưỡng cố định 0,25 người sau 20 cặp development. Local proxy tăng 0,06976% và ứng viên thua 19/20 ca. Số lượt vùng-bước nhả comfort giảm 15,59%. Phạt tiện nghi giảm khi cộng trên 20 ca, với phần giảm tập trung ở một ca Denver, trong khi chi phí năng lượng và phát thải tăng. Chỉ thử lại biến thể ngưỡng khi có bằng chứng về điều kiện quan sát được giúp nhận ra các ca có lợi trên nhiều tòa nhà. [Báo cáo](rounds/round-003-occupancy-confidence/report.md) · [Chẩn đoán](rounds/round-003-occupancy-confidence/validation.json)

**Hysteresis cho điểm vận hành AHU.** Vòng 2 bác ứng viên sau 20 cặp development. Local proxy tăng 0,01683%. Có 14.539 lượt giữ điểm khi AHU bật và 0 lượt giữ khi tắt. Ca Atlanta có chuỗi lệnh đối chiếu ghi số lần đổi bật/tắt trong vòng 15 phút tăng 21 → 24. Chỉ thử lại khi có số đo trên nhiều ca cho thấy những lần bật/tắt ngắn ở tải ổn định đóng góp đáng kể vào chi phí và xác định được những bước có thể giữ lệnh cũ mà vẫn đạt tiện nghi. [Báo cáo](rounds/round-002-ahu-hysteresis/report.md) · [Chẩn đoán](rounds/round-002-ahu-hysteresis/validation.json)

**Khởi động sưởi theo tốc độ hồi nhiệt từng vùng.** Vòng 1 bác ứng viên sau 20 cặp development. Local proxy tăng 0,03088%. Nhánh thích nghi kích hoạt ở 2/4 ca Fairbanks. Trong ca Fairbanks thoái lui nhiều nhất, phạt năng lượng và carbon trước giờ làm giảm nhẹ, đồng thời phạt tiện nghi đầu giờ tăng. Chỉ thử lại khi có số đo sai số dự báo giờ đạt tiện nghi theo vùng trong các buổi sáng lạnh và bằng chứng rằng thay đổi thời điểm sưởi có hiệu lực trên nhiều ca hơn. [Kết quả vòng 1](rounds/round-001-zone-recovery/report.md)

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).
