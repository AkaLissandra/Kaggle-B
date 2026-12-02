# Giả thuyết cần kiểm tra

Thứ tự ban đầu dựa trên cấu trúc của `HeatBalanceDispatchPolicy`. Dùng số liệu development của B0 để chọn hướng trước mỗi vòng. Nếu số đo bác bỏ căn cứ của một hướng, ghi bằng chứng và đổi ưu tiên.

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Điều chỉnh thời gian preconditioning từ tốc độ hồi nhiệt gần đây của từng vùng. | Cả bốn ca Fairbanks thuộc development có 87,9–99,7% comfort regret trong khung 06:00–08:59. Ca `building_train_1/fairbanks_1` có local proxy 0.042412085, cao nhất trong development. Energy và carbon chiếm 98,3–99,9% độ lớn reward ở bốn ca. Khi thử biến thể, đo chi phí trước giờ làm, comfort đầu giờ và sai số dự báo khi nhiệt độ ngoài thay đổi. | Giảm thời gian hồi nhiệt và chi phí nhiệt, giữ comfort đầu giờ. | Một biến thể, so sánh với B0 trên đủ 20 ca development trước khi mở confirmation. |
| 2 | Thêm hysteresis vào lựa chọn điểm vận hành AHU, chỉ áp dụng khi các điểm gần bằng chi phí và vẫn giữ đủ biên comfort. | Atlanta có 21 lần đổi trạng thái trong vòng 15 phút kể từ lần đổi trước của cùng AHU. Đếm lần đổi theo tải ổn định, áp suất, nhiệt độ cấp và biên comfort trên các ca khác. | Giảm đổi action liên tiếp và năng lượng khi gần biên chuyển trạng thái. | Phép đo chẩn đoán và một biến thể trên development. |
| 3 | Tăng độ tin cậy cần thiết để nhả vùng comfort trong thermal occupancy sensing. | Đọc số lượt gán vùng, cú nhảy residual và các ca comfort suy giảm trùng thời điểm giải phóng vùng. Dùng số đo tổng hợp được cấp phép. | Hạn chế gán nhầm ở ca tải thay đổi nhanh. | Chẩn đoán và một biến thể ngưỡng. Dùng tắt cơ chế làm ablation nếu cần kiểm tra nguyên nhân. |

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).
