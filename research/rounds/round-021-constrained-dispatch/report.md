# Vòng round-021-constrained-dispatch

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.014996537 | — | 2614.0 |
| `constrained-dispatch` | 0.015258912 | +0.000262375 | 2601.8 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Kiểm chứng bộ tối ưu

Ứng viên kế thừa bộ ước lượng nhiệt, lịch mục tiêu và mã hóa action của B0. Bộ tối ưu mới liệt kê các điểm thay đổi của ràng buộc nhiệt khi gió cấp được cố định, cập nhật nhiệt độ gió hồi theo lưu lượng và tinh chỉnh áp suất, nhiệt độ gió cấp, tỷ lệ hồi lưu qua hai lượt tìm kiếm lân cận. Ràng buộc nhiệt có dung sai 0,01 K. Khi thiết bị không đủ công suất, bộ tối ưu giảm tổng độ lệch dự báo trước khi so chi phí. [Mã policy](../../policies/constrained_dispatch.py) · [Thiết kế](design.json)

Kiểm tra cấp vùng đối chiếu 320 trường hợp tổng hợp với lưới 1.001 mức lưu lượng. Trong 245 trường hợp có nghiệm đạt dải nhiệt, phương án được chọn có chi phí mô hình bằng hoặc thấp hơn nghiệm tốt nhất trên lưới. Cả hai ca smoke và bốn ca development không có bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ bốn episode cho cả ba policy. [Manifest](manifest.json) · [Quyết định](decision.json)

Local proxy của ứng viên đạt **0.015258912**, cao hơn B0 **1,750%** và V1 **1,866%**. Ứng viên thua cả bốn cặp, mỗi ca đủ 8.640 bước. Tổng phạt tiện nghi giảm nhẹ so với V1, từ 10,824 xuống 10,381. Chi phí năng lượng tăng từ 754,131 lên 778,763 và phát thải tăng từ 1.801,840 lên 1.826,835. Denver-2 kém V1 6,191% dù tổng lượt AHU bật chỉ tăng một lượt. Số lượt bật tổng hợp chưa cho biết số lần đổi trạng thái. Vòng dừng ở development. [Đối chiếu V1](v1-comparison.json)
