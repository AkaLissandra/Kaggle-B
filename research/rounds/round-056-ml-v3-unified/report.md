# Vòng round-056-ml-v3-unified

Quyết định `accepted`. Đạt tiêu chí ở cả development và confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 20/20 | complete |
| development | 8/8 | complete |
| smoke | 4/4 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.015964632 | — | 2878.9 |
| `ml-v3-unified` | 0.015364054 | -0.000600578 | 4372.6 |

## confirmation · 10 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006986554 | — | 5083.6 |
| `ml-v3-unified` | 0.006706217 | -0.000280337 | 5437.9 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.
