# Vòng round-032-responsive-pressure-trim

Quyết định `inconclusive`. Đã xuất notebook thử nghiệm. Mức cải thiện so với Responsive chưa đạt ngưỡng mở confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.012928132 | — | 2223.8 |
| `pressure-trim` | 0.012713269 | -0.000214863 | 2058.4 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Hạ áp sau khi chọn lệnh

Responsive giữ toàn bộ 680 điểm lưới và các điểm economizer. Sau khi Responsive chọn lưu lượng, R032 giảm áp quạt khi có thể mở van rộng hơn để giữ lưu lượng đó. Áp suất tối thiểu là 200 Pa theo simulator. Điểm đặt nhiệt độ gió, hồi lưu và lệnh sưởi của cùng phương án được giữ nguyên. [Design](design.json) · [Policy](../../policies/responsive_pressure_trim.py)

Trên bốn cặp sàng lọc 1.440 bước, R032 thắng cả bốn và giảm proxy trung bình 0,0537%. Phép đo đủ tháng tái sử dụng tám đối chứng B0 và Responsive có cùng fingerprint. Cả 12 lượt đo làm đủ 8.640 bước, qua hợp đồng action, có 0 action dự phòng do lỗi và được scorer starter kit đối chiếu. [Số liệu sàng lọc](screen.json) · [Đối chiếu đủ tháng](development-comparison.json)

| Kịch bản | Proxy Responsive gốc | Giảm proxy R032 | Lượt hạ áp |
| --- | ---: | ---: | ---: |
| Atlanta-2 | 0.002600527 | 0,0374% | 315 |
| Denver-2 | 0.004476064 | 0,0414% | 482 |
| Fairbanks-1 | 0.041964720 | 0,0613% | 2.708 |
| Phoenix-1 | 0.001840624 | 0,0169% | 252 |

Proxy trung bình theo đúng số đo là **0.012713269330** cho R032, **0.012720483639** cho Responsive và **0.012928132266** cho B0. Mức giảm đạt **0,0567%** và **1,6620%** tương ứng, với bốn ca thắng trước cả hai đối chứng. So với Responsive, tổng chi phí năng lượng chuẩn hóa giảm khoảng 1,019 và phát thải giảm khoảng 0,231. Độ lớn phạt tiện nghi tăng tổng cộng khoảng 0,00119. [Đối chiếu và các thành phần reward](development-comparison.json)

R032 đã vượt B0 và được xuất thành notebook offline. Mức giảm so với Responsive nhỏ hơn ngưỡng 0,5% đã đăng ký để mở confirmation. Notebook mang nhãn thử nghiệm. Điểm public và runtime gateway Kaggle chưa được đo. [Notebook R032](kaggle-b-r032-pressure-trim-experimental.ipynb)
