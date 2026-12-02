# Vòng round-001-zone-recovery

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Cặp hợp lệ | Trạng thái |
| --- | ---: | --- |
| smoke | 2/2 | complete |
| development | 20/20 | complete |
| confirmation | 0/10 | Chưa mở |

## development · 20 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006535844 | — | 20704.1 |
| `zone-recovery` | 0.006537862 | +0.000002018 | 21686.7 |

Ứng viên dùng tốc độ hồi nhiệt từng vùng quan sát được trong các buổi sáng lạnh để ước tính thời điểm bắt đầu sưởi. SHA-256 đã đóng băng từ smoke là `b35edfe80fd2baa94b8583d87694f06d55a7012c3bb8e5576ee78d9bbb70c6a0`. Hai cặp smoke chạy đủ 288 bước và qua kiểm tra action. Bài kiểm tra với nhiệt độ giả lập xác nhận các nhánh học tốc độ, bắt đầu, trì hoãn và giữ trạng thái đến giờ mở cửa. Bộ kiểm thử repo qua 22/22. [Design](design.json) · [Manifest](manifest.json) · [Chẩn đoán](validation.json)

Hai policy qua kiểm tra action và reward hữu hạn trong cả 8.640 bước ở mỗi ca development. Khâu development dùng bốn worker, chạy 20 ca ứng viên trong 5.610,0 giây và tái sử dụng 20 ca B0 khớp fingerprint. Scorer gốc đối chiếu đủ 20 ca của cả hai policy và hiển thị 0.00654 cho mỗi bên sau khi làm tròn. [Kết quả từng ca](results/development) · [Quyết định](decision.json)

Ứng viên thắng 1 ca, hòa 14 và thua 5. Mức thoái lui trung bình là 0,03088% so với ngưỡng cải thiện tối thiểu 1%. Nhóm thoái lui nhiều nhất là `building_train_5` (+0,08537%, giới hạn 5%). Ca thoái lui nhiều nhất là `building_train_1/fairbanks_1` (+0.000025267, giới hạn 0.001). [Quyết định](decision.json)

## Chẩn đoán Fairbanks

Bảng dùng tổng phạt có trọng số theo giờ mô phỏng. Mỗi cột ghi B0 rồi đến ứng viên.

| Scenario | Phạt năng lượng và carbon 03:00–05:59 | Phạt tiện nghi 06:00–08:59 | Δ local proxy |
| --- | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 86,2250 → 86,1660 | 5,4321 → 5,5028 | +0.000025267 |
| `building_train_2/fairbanks_2` | 36,0835 → 36,0879 | 0,371981 → 0,371986 | −0.000000700 |
| `building_train_4/fairbanks_4` | 1,7707 → 1,7707 | 0,012300 → 0,012300 | 0 |
| `building_train_5/fairbanks_5` | 0,3704 → 0,3704 | 0,007888 → 0,007888 | 0 |

Nhánh thích nghi kích hoạt ở 6/20 ca, gồm hai ca Fairbanks đầu bảng. Toàn tập có 1.137 lần cập nhật tốc độ, 6.686 bước-vùng sưởi thích nghi và 46 bước-vùng trì hoãn trong lúc lịch B0 đã mở. Dữ liệu theo giờ cho thấy chi phí và tiện nghi thay đổi ra sao. Phép đo chưa ghi riêng sai số dự báo giờ đạt tiện nghi theo từng vùng. [Chẩn đoán](validation.json)

B0 tiếp tục là `best_local`. Vòng kết thúc trước confirmation và trước bước xuất notebook. Bản `control.ipynb` phiên bản 1 đã chạy trên Kaggle với public score 0.00953 do nhóm báo. Submission ref vẫn chưa có trong hồ sơ. [Hồ sơ B0](../../baseline.json)
