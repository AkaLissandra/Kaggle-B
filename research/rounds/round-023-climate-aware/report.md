# Vòng round-023-climate-aware

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 15/15 | complete |
| smoke | 6/6 | complete |

## development · 5 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.012390624 | — | 3229.8 |
| `climate-aware` | 0.012362061 | -0.000028563 | 3418.9 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Trên năm ca đủ tháng, local proxy đạt 0.012362061, giảm 0,231% so với B0 và 0,071% so với V1. So với V1, ứng viên thắng ba ca và hòa hai ca Fairbanks. Kết quả dưới ngưỡng mở confirmation. Notebook offline đã xuất và kiểm tra hash policy. [So với V1](v1-comparison.json) · [Notebook](kaggle-b-r023-climate-aware-experimental.ipynb)
