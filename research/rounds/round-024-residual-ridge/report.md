# Vòng round-024-residual-ridge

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
| `residual-ridge` | 0.012371604 | -0.000019021 | 3158.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Trên năm ca đủ tháng, ứng viên giảm proxy 0,154% so với B0. Chênh lệch cải thiện so với V1 là -0.0060% với 2 thắng, 0 hòa và 3 thua. Notebook offline đạt điều kiện xuất theo đối chứng B0. [So với V1](v1-comparison.json) · [Notebook](kaggle-b-r024-residual-ridge-experimental.ipynb)
