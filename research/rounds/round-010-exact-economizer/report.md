# Vòng round-010-exact-economizer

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
| `exact-economizer` | 0.013412632 | -0.000013865 | 11629.2 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Ứng viên giảm proxy **0,10326%** so với B0, dưới ngưỡng mở confirmation **1%**. So với V1 trên cùng sáu ca đủ 8.640 bước, proxy tăng **0,00062%**, từ **0.013412549653** lên **0.013412632476**. Ứng viên thắng 2 ca, hòa 3 và thua 1. Denver có mức tăng lớn nhất **0.000000768951** (0,01661%). [So sánh với V1](validation.json)

Phương án mới được chọn ở 32 trong 117.358 lượt AHU bật. Singapore hòa V1, với 0 lượt chọn phương án mới. Ứng viên chưa có public score. Điểm V1 **0.00952** do nhóm ghi nhận và chưa có submission ref. [Chẩn đoán](validation.json) · [Hồ sơ điểm V1](../round-009-flow-matched-dispatch/public-score.json)
