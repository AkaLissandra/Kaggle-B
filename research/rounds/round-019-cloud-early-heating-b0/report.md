# Vòng round-019-cloud-early-heating-b0

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 4/4 | complete |

## development · 6 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.011402164 | — | 3840.3 |
| `early-heating` | 0.011365840 | -0.000036324 | 3944.7 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).

## Kết quả ghép cặp

Vòng này đo đúng mã đã đóng băng của vòng 018 trên sáu ca thuộc năm khí hậu, với B0 làm đối chứng. Tái dùng sáu episode khớp fingerprint và mô phỏng thêm sáu episode trong cùng môi trường CPython 3.12 trên Linux. Cả hai policy đều có 51.840 action hợp lệ và 0 bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ cả sáu ca cho mỗi policy. [Thiết kế](design.json) · [Manifest](manifest.json) · [Kiểm chứng](validation.json)

| Ca | B0 | Sưởi sớm | Thay đổi theo hướng cải thiện |
| --- | ---: | ---: | ---: |
| Fairbanks-1 | 0.042412085 | 0.042299185 | +0,2662% |
| Fairbanks-2 | 0.010240593 | 0.010183944 | +0,5532% |
| Denver-2 | 0.004636481 | 0.004629053 | +0,1602% |
| Phoenix-1 | 0.001966974 | 0.001934711 | +1,6403% |
| Atlanta-2 | 0.002696989 | 0.002687938 | +0,3356% |
| Singapore-3 | 0.006459862 | 0.006460210 | −0,0054% |
| Trung bình | 0.011402164 | 0.011365840 | +0,3186% |

Tổng thành phần năng lượng và carbon chuẩn hóa giảm lần lượt 4,3163 và 5,1073. Độ lớn phạt tiện nghi tăng 0,0028. Kết quả so toàn bộ ứng viên với B0, bao gồm cả thay đổi kế thừa từ V1 và vòng 016. Riêng tại Phoenix-1, việc so với policy vòng 016 ở vòng 018 cho kết quả gần như hòa. [Quyết định và thành phần reward](decision.json) · [Báo cáo vòng 018](../round-018-cloud-early-heating/report.md)

Mức cải thiện 0,3186% dưới ngưỡng 1% để mở confirmation. B0 vẫn là `best_local`. Theo yêu cầu xuất mọi ứng viên vượt B0 trên tập development đã chốt, đã xuất [notebook offline](kaggle-b-r019-early-heating-experimental.ipynb) từ policy SHA-256 `1572f1fadfc4143e17406bc8ea5546ff7b4f6b0265a93464fc1ff7685a020a23`. Bản xuất trùng byte với [notebook vòng 018](../round-018-cloud-early-heating/heating-lookahead.ipynb). Ứng viên còn chờ kiểm tra gateway và điểm Kaggle. V1 vẫn là mốc Kaggle tốt nhất nhóm báo với 0.00952, hạng 274. [Hồ sơ điểm V1](../round-009-flow-matched-dispatch/public-score.json)
