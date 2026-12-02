# Vòng round-000

Quyết định `partial`. Chưa đủ số đo đã chốt.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| full | 3/30 | partial |
| pilot | 1/1 | complete |
| smoke | 2/2 | complete |

Lệnh tiếp tục theo thứ tự

```powershell
& $Python -m research_lab resume round-000 full
& $Python -m research_lab decide round-000
```

## pilot · 1 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.002696989 | — | 557.7 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).
