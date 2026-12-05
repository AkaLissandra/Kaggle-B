# Vòng round-004-water-temperature-observer

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 40/40 | complete |
| smoke | 4/4 | complete |

## development · 20 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006535844 | — | 20704.1 |
| `water-temperature-observer` | 0.006535844 | +0.000000000 | 35030.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Ứng viên hòa cả 20 cặp development. Mỗi policy hoàn tất 8.640 bước trên mỗi ca và có 0 bước dùng action dự phòng do lỗi policy. Scorer starter kit xác nhận cả hai policy. Lần chạy development dùng 6 worker, chạy mới 20 ca trong 6.270,8 giây và tái sử dụng 20 phép đo B0 khớp fingerprint. [Manifest](manifest.json)

Cảm biến nước cấp xuất hiện trong metadata lúc chạy. Ứng viên dùng số đo trực tiếp ở mọi bước smoke và development, nên bộ ước tính chưa được đo trong điều kiện thiếu cảm biến. [Chẩn đoán](validation.json)

Ứng viên chưa có public score. Mốc B0 **0.00953** vẫn là điểm do nhóm báo và chưa có submission ref để xác minh. [Hồ sơ B0](../../baseline.json)
