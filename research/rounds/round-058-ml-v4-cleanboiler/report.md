# Vòng round-058-ml-v4-cleanboiler

Quyết định `accepted`. Đạt tiêu chí ở cả development và confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 30/30 | complete |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.015364054 | — | 4372.6 |
| `b0` | 0.015964632 | — | 2878.9 |
| `ml-v4-cleanboiler` | 0.015344015 | -0.000020039 | 4737.3 |

## confirmation · 10 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006706217 | — | 5437.9 |
| `b0` | 0.006986554 | — | 5083.6 |
| `ml-v4-cleanboiler` | 0.006677764 | -0.000028453 | 6076.1 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.
