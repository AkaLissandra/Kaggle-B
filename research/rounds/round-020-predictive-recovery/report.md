# Vòng round-020-predictive-recovery

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.014996537 | — | 2614.0 |
| `mpc` | 0.015054343 | +0.000057806 | 2626.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Đối chiếu với V1

MPC chọn lịch hồi nhiệt theo từng AHU, dự báo tới hai giờ và dùng V1 thực thi lệnh. Trên bốn ca development đủ 8.640 bước, MPC đạt 0.015054343, B0 đạt 0.014996537 và V1 đạt 0.014979411. MPC thắng Denver-2 và Atlanta-2, thua Fairbanks-1 và Fairbanks-2. Proxy trung bình tăng 0,385% so với B0 và 0,500% so với V1. Tại Fairbanks-1, thành phần năng lượng giảm từ 517,50 xuống 512,22 so với V1 nhưng độ lớn phạt tiện nghi tăng từ 10,09 lên 22,11. Mức tăng phạt tiện nghi làm mất phần tiết kiệm theo trọng số của scorer. Vòng dừng ở development, ứng viên không đạt tiêu chí xuất notebook.

Trên một tuần của building_train_5/fairbanks_5, sai số tuyệt đối trung bình theo vùng ở 30, 60 và 120 phút lần lượt là 0,051, 0,094 và 0,171 K. Dự báo giữ nguyên số đo có sai số tương ứng 0,088, 0,130 và 0,268 K. Mốc 120 phút chỉ có 158 lượt vùng và các dự báo trong cùng buổi sáng có tương quan. Sai số được đo trên quỹ đạo có lập kế hoạch lại. [Đối chiếu V1](v1-comparison.json) · [Sai số dự báo](forecast-check.json)
