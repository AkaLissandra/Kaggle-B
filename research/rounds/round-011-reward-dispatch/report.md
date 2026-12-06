# Vòng round-011-reward-dispatch

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 4/4 | complete |

## development · 6 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.013426497 | — | 7694.7 |
| `reward-dispatch` | 0.013963101 | +0.000536604 | 8082.2 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Phân tích development

Đã đo 6 cặp, 8,640 bước cho mỗi policy và mỗi ca. Ứng viên thắng 2, hòa 0 và thua 4. Chênh lệch local proxy là +0.000536604268 (+3.9966% so với B0). Mức thoái lui lớn nhất theo nhóm là 5.9926%.

| Scenario | B0 | Ứng viên | Δ proxy | Δ tiện nghi | Δ năng lượng | Δ carbon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| building_train_1/atlanta_2 | 0.002696989 | 0.002687744 | -0.3428% | +0.04753 | -0.41557 | -0.12638 |
| building_train_1/fairbanks_1 | 0.042412085 | 0.045363154 | +6.9581% | +61.41453 | -26.55236 | -30.20503 |
| building_train_1/phoenix_5 | 0.014112973 | 0.014158085 | +0.3196% | +2.23138 | -3.84031 | -0.90503 |
| building_train_2/fairbanks_2 | 0.010240593 | 0.010444778 | +1.9939% | +5.43492 | -3.79150 | -3.69247 |
| building_train_4/denver_2 | 0.004636482 | 0.004671519 | +0.7557% | +0.03829 | +0.12510 | +1.27363 |
| building_train_4/singapore_3 | 0.006459862 | 0.006453329 | -0.1011% | +0.00255 | -0.23823 | -0.05163 |

Các cột thành phần là chênh lệch tổng phạt chuẩn hóa của episode. Giá trị âm là mức giảm phạt.

Fairbanks-1 có mức thoái lui +0.002951069 theo proxy và +61.41453 phạt tiện nghi chuẩn hóa. Reward cộng dồn từ 06:00 đến 10:59 của ca này giảm 19.16296 điểm, khoảng 75% mức giảm reward cả ca. Trọng số tiện nghi quy đổi của ứng viên ở đoạn tuyến tính là khoảng 11.2–12.9 kW gas/K/vùng trên ba tòa nhà development. B0 dùng 30 kW/K/vùng.

| Thành phần | Tổng B0 | Tổng ứng viên | Δ |
| --- | ---: | ---: | ---: |
| Phạt tiện nghi | 11.458315 | 80.627510 | +69.169195 |
| Chi phí năng lượng | 1477.259480 | 1442.546612 | -34.712868 |
| Carbon | 1968.513653 | 1934.806760 | -33.706893 |

Tổng runtime episode là 7694.7 giây cho B0 và 8082.2 giây cho ứng viên. Lần resume development ghi 5946.0 giây thời gian thực. Khoảng trước khi phát hiện lần ngắt có trần bảo thủ 1495 giây. Hai episode B0 đủ bước được dùng lại, và một worker bổ sung xử lý tuần tự hai ca ứng viên bằng run key của manifest.

Mọi action trong smoke và development qua kiểm tra kích thước, dtype, miền giá trị và độ hữu hạn. Không có bước dùng action dự phòng do lỗi. Đối chiếu scorer starter kit control verified 6/6 · reward-dispatch verified 6/6. PID đóng gói đạt proxy tham chiếu 0.088647127 trên cùng 6 ca.

Ứng viên sử dụng mục tiêu tiện nghi của B0, phân đều trọng số theo vùng và dùng giá gas trung vị từ bảng công khai. Hàm chi phí xấp xỉ bỏ qua điện bơm, tổn thất và tích nhiệt bồn. Hệ số điện/carbon được kiểm tra ở 192 tổ hợp và cả 22 unit test đều qua.

[Chi tiết theo ca, giờ và occupancy](validation.json) · [Thiết kế](design.json) · [Lệnh tái lập và SHA-256](reproduce.md)

Confirmation vẫn ở 0/10. Chưa có public score Kaggle cho ứng viên.
