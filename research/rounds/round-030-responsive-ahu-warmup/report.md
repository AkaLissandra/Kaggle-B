# Vòng round-030-responsive-ahu-warmup

Quyết định `inconclusive`. Dừng ở sàng lọc vì mức cải thiện dưới ngưỡng đăng ký.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/5 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Hồi nhiệt theo từng AHU

Ở những buổi sáng rất lạnh, ứng viên lấy vùng thiếu nhiệt nhất của từng AHU để tính giờ bật. Quy tắc giữ cách hồi nhiệt của Responsive khi còn tối đa một giờ, khi nhóm vùng cần làm mát hoặc khi nhóm vùng đã đến lúc bắt đầu theo thời gian dẫn cục bộ cộng 15 phút dự phòng. Bộ điều phối giữ 680 điểm lưới. [Design](design.json) · [Policy](../../policies/responsive_ahu_warmup.py)

| Ca ghép với Responsive gốc | Giảm proxy trong 1.440 bước | Lượt AHU hoãn bật |
| --- | ---: | ---: |
| Fairbanks-1 | 0,0642% | 2 |
| Fairbanks-2 | 0,1389% | 49 |
| Fairbanks-4 | 0,0000% | 0 |
| Denver-2 | 0,0000% | 0 |

Cả tám lượt sàng lọc đủ bước, qua hợp đồng action và có 0 action dự phòng do lỗi. Phạt tiện nghi giảm ở Fairbanks-2 và giữ nguyên ở các ca còn lại. Fairbanks-4 và Denver-2 không có bước nào vào chế độ rất lạnh trong đoạn đo. Không ca nào đạt mức giảm 0,15%, so với tiêu chí hai ca. Hai ca có can thiệp chưa chạy đủ tháng. [Số liệu](screen.json)

Tái lập sàng lọc từ gốc repo sau khi chạy smoke bằng Python của môi trường dự án.

```bash
PYTHONPATH="$PWD" python research/rounds/round-030-responsive-ahu-warmup/run_screen.py
```
