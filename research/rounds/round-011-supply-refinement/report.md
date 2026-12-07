# Vòng round-011-supply-refinement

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
| `supply-refinement` | 0.013412550 | -0.000013948 | 15388.9 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Hai cặp smoke có 288 bước mỗi episode. Sáu cặp development có 8.640 bước mỗi episode, action hợp lệ và reward hữu hạn ở mọi bước, với 0 lượt dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ sáu ca cho B0, V1 và ứng viên. Stage development chạy sáu worker trong 3.274,4 giây và tái sử dụng sáu kết quả B0. [Design](design.json) · [Manifest](manifest.json)

Proxy giảm 0,10388% so với B0, với 5 thắng, 0 hòa và 1 thua. Singapore-3 tăng 0,00539% so với B0. So với V1, ứng viên hòa 5 ca và giảm 5,77 × 10⁻¹² ở Fairbanks-2. Mức giảm tuyệt đối trung bình so với V1 là 9,61 × 10⁻¹³. [Quyết định](decision.json) · [Đối chiếu V1](validation.json)

Ứng viên xét 36.829 lượt làm lạnh cơ học ở điểm lưới thường. Trong ba lượt được chọn, policy tăng gió ngoài và giữ nhiệt độ gió cấp. Tất cả xảy ra ở Fairbanks-2. Kết quả áp dụng cho phép tinh chỉnh với lưu lượng và áp suất cố định. [Chẩn đoán](validation.json)

B0 vẫn là `best_local`. Confirmation chưa mở và ứng viên chưa có public score. Public score V1 0.00952 có nguồn `team_reported` và chưa có submission ref. [Hồ sơ điểm V1](../round-009-flow-matched-dispatch/public-score.json)
