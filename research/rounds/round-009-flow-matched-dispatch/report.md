# Vòng round-009-flow-matched-dispatch

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 4/4 | complete |

## development · 6 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.013426497 | — | 5359.0 |
| `flow-matched-dispatch` | 0.013412550 | -0.000013948 | 7814.4 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Chi tiết action, thành phần reward và mức sử dụng các điểm vận hành bổ sung nằm trong [validation.json](validation.json).

Ứng viên giảm local proxy 0,10388% và thắng 5 trong 6 ca. Mức cải thiện dưới ngưỡng 1% đã chốt trong [design](design.json). Confirmation vẫn ở 0/10, và ứng viên chưa có public score Kaggle.
