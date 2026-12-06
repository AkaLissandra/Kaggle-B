# Vòng round-006-water-hold

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 4/4 | complete |
| smoke | 4/4 | complete |

## development · 2 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.003666735 | — | 1605.5 |
| `low-load-water-hold` | 0.003666876 | +0.000000141 | 2863.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).
