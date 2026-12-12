# Vòng round-059-ml-v5-final

Quyết định `accepted`. Đạt tiêu chí ở cả development và confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 30/30 | complete |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.015344015 | — | 4737.3 |
| `b0` | 0.015964632 | — | 2878.9 |
| `ml-v5-final` | 0.015338812 | -0.000005203 | 5323.8 |

## confirmation · 10 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006677764 | — | 6076.1 |
| `b0` | 0.006986554 | — | 5083.6 |
| `ml-v5-final` | 0.006671986 | -0.000005778 | 4852.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.
