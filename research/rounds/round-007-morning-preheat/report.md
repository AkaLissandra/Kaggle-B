# Vòng round-007-morning-preheat

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 4/4 | complete |
| smoke | 4/4 | complete |

## development · 2 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.026326339 | — | 1900.3 |
| `shorter-morning-preheat` | 0.026314318 | -0.000012021 | 2475.2 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).
