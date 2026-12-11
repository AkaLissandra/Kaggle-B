# Vòng round-031-responsive-pressure-reset

Quyết định `inconclusive`. Dừng ở sàng lọc vì không đạt ngưỡng cải thiện.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Chọn phương án với áp suất quạt đã hiệu chỉnh

Giữ 680 điểm lưới và các điểm economizer. Trên mỗi phương án, tính lại áp suất thấp nhất giữ được lưu lượng khí theo các van còn hành trình. Dùng mức áp suất mới để định giá điện quạt trước khi chọn phương án. Đã kiểm tra bằng 100 trạng thái mô phỏng rằng lệnh áp suất và van gió tạo ra đúng lưu lượng mà ứng viên lựa chọn. [Design](design.json) · [Policy](../../policies/responsive_pressure_reset.py)

| Ca ghép với Responsive gốc | Giảm proxy trong 1.440 bước | Lượt hạ áp |
| --- | ---: | ---: |
| Atlanta-2 | 0,1238% | 147 |
| Denver-2 | 0,0151% | 67 |
| Fairbanks-1 | −0,1885% | 884 |
| Phoenix-1 | 0,0419% | 155 |

Cả tám lượt đủ bước, qua hợp đồng action và có 0 action dự phòng do lỗi. Mức tiết kiệm dự báo của mỗi lần hạ áp được tính so với áp suất danh nghĩa của cùng phương án. Sau khi thay cách xếp hạng, phương án thực thi có thể khác Responsive. Mặc dù phạt tiện nghi giảm nhẹ ở Fairbanks-1, proxy tổng tăng. Không ca nào đạt mức giảm 0,15%, nên chưa mở development. [Số liệu và thành phần reward](screen.json)

Tái lập sàng lọc từ gốc repo sau khi chạy smoke bằng Python của môi trường dự án.

```bash
PYTHONPATH="$PWD" python research/rounds/round-031-responsive-pressure-reset/run_screen.py
```
