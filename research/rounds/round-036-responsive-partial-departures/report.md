# Vòng round-036-responsive-partial-departures

Quyết định `inconclusive`. Đạt kiểm tra nhãn. Mức giảm proxy nằm ngay dưới ngưỡng mở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Gán thêm lượt rời đi có tín hiệu nhiệt rõ

R036 giữ các lượt gán vùng của Responsive. Khi Responsive bỏ cả sự kiện, R036 chỉ gán phần có sai số nhiệt gần số nguyên người và khớp giới hạn tổng. Quy tắc giữ tín dụng bổ sung tách riêng, vô hiệu hóa khi mâu thuẫn với sức chứa hoặc có người vào lại. Mỗi vùng được phát hiện thêm hạ mục tiêu sưởi 1 K. Lưới 680 điểm và mục tiêu làm mát giữ nguyên. [Thiết kế](design.json) · [Policy](../../policies/responsive_partial_departures.py)

Trên bốn quỹ đạo kiểm tra, action trùng từng bước với Responsive. Hai ca Fairbanks có 72 lượt bật cờ vùng trống mới và 1.441 lượt vùng-bước sát hoặc dưới biên sưởi. Nhãn scorer ghi nhận 0 lượt còn người trong 1.441 lượt đó. Ở Denver-2, 57 lượt bị gán nhầm trong 731 lượt gắn cờ, tất cả nằm ngoài dải sát biên 0,6 K. [Đối chiếu nhãn](audit.json)

| Ca | Giảm proxy trên 1.440 bước | Số lượt vùng-bước dùng hạ sàn |
| --- | ---: | ---: |
| Fairbanks-1 | 0,21654% | 901 |
| Fairbanks-2 | 0,20269% | 1.870 |
| Atlanta-2 | 0,00000% | 118 |
| Denver-2 | 0,00000% | 731 |

Cả bốn cặp đủ bước, action hợp lệ và 0 lượt dự phòng do lỗi. Proxy trung bình giảm **0,197209%** so với Responsive. Vòng này dừng ở sàng lọc theo ngưỡng **0,2%**, với hai ca thắng và hai ca hòa. [Đo điều khiển vòng kín](screen.json)

Tái lập hai phép đo từ gốc repo bằng Python dự án sau khi chạy smoke.

```bash
PYTHONPATH="$PWD" python research/rounds/round-036-responsive-partial-departures/run_audit.py
PYTHONPATH="$PWD" python research/rounds/round-036-responsive-partial-departures/run_screen.py
```
