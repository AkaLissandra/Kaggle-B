# Vòng round-037-responsive-vacancy-pressure

Quyết định `inconclusive`. Vượt B0 ở development. Kém Responsive gốc nên dừng trước confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.014996537 | — | 2614.0 |
| `vacancy-pressure` | 0.014751131 | -0.000245406 | 2174.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Ghép phát hiện vùng trống với hạ áp quạt

R037 ghép nguyên quy tắc nhận diện thời điểm rời đi ở R036 với hạ áp sau dispatch ở R032. Lưới cơ sở vẫn đủ 680 điểm. Sàng lọc 1.440 bước giảm proxy 0,2516% và thắng cả bốn ca so với Responsive, với 3.618 lượt vùng-bước hạ sàn sưởi và 1.262 lượt hạ áp. [Thiết kế](design.json) · [Sàng lọc](screen.json)

| Ca đủ 8.640 bước | Giảm proxy so với Responsive | Chênh độ lớn phạt tiện nghi |
| --- | ---: | ---: |
| Atlanta-2 | 0,15657% | +0,00067 |
| Denver-2 | −1,18944% | +0,79447 |
| Fairbanks-1 | −0,20619% | +2,19654 |
| Fairbanks-2 | 0,01037% | +0,64089 |

Proxy chung là **0.014996537** cho B0, **0.014717462** cho Responsive và **0.014751131** cho R037. R037 giảm **1,6364%** so với B0, nhưng tăng **0,2288%** so với Responsive. Trên ba ca đủ tháng chung với R032, R037 kém R032 **0,3351%**. Cả 12 lượt có 8.640 bước hợp lệ, 0 action dự phòng do lỗi và khớp scorer starter kit. [Đối chiếu đủ tháng](development-comparison.json)

Ở cả bốn ca, chi phí năng lượng và phát thải giảm. Phạt tiện nghi tăng nhiều nhất tại Fairbanks-1 và tăng đủ lớn để mất lợi ích năng lượng ở Denver-2. Phép kiểm tra nhãn vùng trống ở R036 chỉ dựa trên đoạn 1.440 bước đầu. Kết quả đủ tháng là cơ sở chọn policy. [Kiểm tra nhãn R036](../round-036-responsive-partial-departures/audit.json)

R037 đủ điều kiện xuất bản thử theo B0. Confirmation và Kaggle chưa chạy. [Notebook R037](kaggle-b-r037-vacancy-pressure-experimental.ipynb)
