# Vòng 014 · Nhận diện vùng trống khi V1 vẫn giữ dải tiện nghi

**Đã train trên Codex Cloud. Cả hai ca holdout trượt ngưỡng precision 95%.** Quyết định `inconclusive` ở kiểm tra dự báo. [Quyết định](decision.json) · [Số liệu holdout](screen.json)

Mô hình logistic dùng 8 đặc trưng từ dữ liệu có sẵn trước khi gửi action. Fit trên 13.797 lượt vùng-bước của building 4 và 5, gồm 8.069 lượt vùng trống và 5.728 lượt còn người. Trình mô phỏng chạy 1.440 bước mỗi scenario trên hai worker CPU. Fit mất 0,018 giây. Toàn bộ 5.760 action trên hai ca train và hai ca holdout qua kiểm tra giao diện. [Thiết kế](design.json) · [Trọng số và provenance](model.json) · [Tái lập](../../training/cloud-vacancy/README.md)

| Holdout | Lượt đủ điều kiện | Mô hình chọn | Thực sự trống trong nhóm chọn | Còn người trong nhóm chọn | Precision | Recall | Tỷ lệ vùng trống trong toàn bộ lượt đủ điều kiện |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| building_train_1/fairbanks_1 | 5.278 | 4.741 | 2.612 | 2.129 | 55,09% | 89,21% | 55,48% |
| building_train_2/denver_8 | 14.959 | 5.687 | 3.562 | 2.125 | 62,63% | 42,91% | 55,49% |

Ngưỡng xác suất của mô hình là 0,95. Cả hai ca đạt số lượt chọn tối thiểu và ngưỡng recall, song precision thấp hơn 95%. Ở Fairbanks-1, precision 55,09% gần tỷ lệ vùng trống 55,48% trong toàn bộ lượt đủ điều kiện. Ở Denver-8, precision 62,63% cao hơn tỷ lệ vùng trống 55,49%, với 2.125 lượt sai trong nhóm chọn. Đây là số liệu theo lượt vùng-bước trên quỹ đạo V1, gồm nhiều lượt liên tiếp của một vùng. [Kết quả](screen.json)

Vòng dừng trước smoke điều khiển. Development 0/2 cặp và confirmation 0/10 cặp. Do chưa có episode ghép cặp đủ 8.640 bước, chưa có local proxy hoặc public score cho policy mới. B0 là mốc local. V1 là mốc phát triển của policy và có public score 0.00952 do nhóm báo. [Mốc V1](../round-009-flow-matched-dispatch/public-score.json)

Đã kiểm tra hệ số nhúng cho đúng các quyết định phân loại trên 13.797 lượt train. Cả 22 test hiện có của repo đều qua. [Policy thử nghiệm](../../policies/cloud_vacancy.py)

## Đề xuất tiếp theo

Đo lợi ích theo reward của việc giữ hoặc nới dải nhiệt trong 30–60 phút bằng hai lượt mô phỏng xuất phát từ cùng một trạng thái V1. Bắt đầu với các cửa sổ cuối giờ làm ở Denver-8 và Fairbanks-1 và thêm cửa sổ ở tòa nhà development khác. So sánh tổng phạt tiện nghi, năng lượng và carbon, gồm tiện nghi các vùng lân cận. Chỉ fit mô hình chọn hành động nếu chênh lệch reward lặp lại và có thể nhận ra từ tín hiệu trước action. Sau đó đo đối chứng đủ 8.640 bước với B0 và V1 trên cùng tập ca.
