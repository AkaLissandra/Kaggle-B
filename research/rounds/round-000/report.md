# Vòng round-000

Quyết định `baseline_measured`. Đã đo đủ 30 scenario đóng gói.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| full | 30/30 | complete |
| pilot | 1/1 | complete |
| smoke | 2/2 | complete |

## pilot · 1 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.002696989 | — | 557.7 |

## full · 30 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006686080 | — | 25787.6 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).
