# Vòng round-034-responsive-measured-actuation

Quyết định `inconclusive`. Dừng ở sàng lọc vì không đạt mức giảm proxy đăng ký.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Tái dựng lượng nhiệt đã cấp từ cảm biến

R034 lấy lưu lượng đo ở AHU, phân bổ theo vị trí van gió và lưu lượng danh định từng vùng. R034 tính nhiệt độ gió trộn từ nhiệt độ vùng lúc lệnh trước bắt đầu, dùng số đo van sưởi, áp bơm, nhiệt độ nước và giới hạn xả khí để tính nhiệt coil. Bản ghi được dùng để bù trễ và cập nhật bộ ước lượng ở bước sau. Các tín hiệu thiếu hay nằm ngoài phạm vi giữ bản ghi cũ. Lưới 680 điểm và lịch điều khiển được giữ. [Thiết kế](design.json) · [Policy](../../policies/responsive_measured_actuation.py)

| Ca | Lượt AHU dùng số đo | Chênh công suất tuyệt đối trung bình theo vùng | Giảm proxy so với Responsive |
| --- | ---: | ---: | ---: |
| Atlanta-2 | 2.469 | 0,069 W | −0,003181% |
| Denver-2 | 3.849 | 0,312 W | 0,007537% |
| Fairbanks-1 | 2.196 | 1,546 W | −0,000978% |
| Phoenix-1 | 5.029 | 0,171 W | 0,000625% |

Toàn bộ bốn cặp đủ 1.440 bước, action hợp lệ và không có bước dự phòng do lỗi. Mức chênh công suất được đo tại cùng trạng thái theo bản ghi cũ và bản ghi tái dựng. Chênh proxy là kết quả của hai quỹ đạo riêng. Proxy trung bình tăng 0,000275%. Kết quả cho thấy trong mẫu đã đo, mô hình lượng nhiệt cấp của Responsive vốn gần với ước lượng từ cảm biến. Vòng dừng trước development. [Số liệu](screen.json)

Tái lập sàng lọc từ gốc repo bằng Python dự án sau khi chạy smoke.

```bash
PYTHONPATH="$PWD" python research/rounds/round-034-responsive-measured-actuation/run_screen.py
```
