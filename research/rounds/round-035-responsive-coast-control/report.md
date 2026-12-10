# Vòng round-035-responsive-coast-control

Quyết định `inconclusive`. Dừng ở sàng lọc vì can thiệp ít và mức cải thiện dưới ngưỡng.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Tích nhiệt để giảm lượt bật quạt kế tiếp

R035 chỉ tăng nhiệt coil của lệnh Responsive đang chạy khi dự báo hai bước cho thấy có thể tắt AHU ở bước kế tiếp, giữ dải tiện nghi và giảm chi phí. Quạt vẫn do Responsive quyết định lại từ số đo mới ở bước tiếp theo. Cả hai lượt tính dùng lưới cơ sở 680 điểm. [Thiết kế](design.json) · [Policy](../../policies/responsive_coast_control.py)

| Ca | Lượt chấp nhận tích nhiệt | Thay đổi lượt bật AHU | Giảm proxy |
| --- | ---: | ---: | ---: |
| Atlanta-2 | 3 | −4 | 0,010434% |
| Denver-2 | 1 | 0 | −0,000478% |
| Fairbanks-1 | 0 | 0 | 0,000000% |
| Phoenix-1 | 5 | −4 | 0,005869% |

Cả bốn cặp đều đủ 1.440 bước và không có action dự phòng do lỗi. Proxy trung bình giảm 0,000338%. Số lượt tích nhiệt dưới ngưỡng 40 và mức giảm dưới ngưỡng 0,1%, nên không mở development. [Số liệu](screen.json)

Tái lập sàng lọc từ gốc repo bằng Python dự án sau khi chạy smoke.

```bash
PYTHONPATH="$PWD" python research/rounds/round-035-responsive-coast-control/run_screen.py
```
