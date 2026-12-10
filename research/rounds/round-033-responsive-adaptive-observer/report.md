# Vòng round-033-responsive-adaptive-observer

Quyết định `inconclusive`. Dừng ở sàng lọc vì proxy trung bình thoái lui.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Hiệu chỉnh trạng thái nhiệt bằng hồi quy online

R033 học từ sai số phát sinh sau khi dự báo đã được ghi. Mỗi vùng có mô hình hiệu chỉnh riêng, dùng thay đổi gần nhất của nhiệt độ, ảnh hưởng nhiệt của gió và coil, cùng chênh lệch với khối nhiệt. Chỉ hiệu chỉnh khi đủ 288 mẫu và sai số dự báo trước đó có cải thiện. Lưới điều phối vẫn đủ 680 điểm. [Thiết kế](design.json) · [Policy](../../policies/responsive_adaptive_observer.py)

| Ca | Giảm MAE so với dự báo chưa hiệu chỉnh trên cùng quỹ đạo | Giảm proxy so với Responsive gốc |
| --- | ---: | ---: |
| Atlanta-2 | 0,017% | 0,0049% |
| Denver-2 | 5,582% | 0,0304% |
| Fairbanks-1 | 40,121% | −0,1798% |
| Phoenix-1 | 1,567% | −0,0181% |

Bốn cặp sàng lọc đều đủ 1.440 bước với action hợp lệ. MAE được đo sau giai đoạn làm nóng mô hình, so dự báo gốc và dự báo hiệu chỉnh với cùng nhiệt độ quan sát, cùng quỹ đạo R033. Chênh proxy được đo bằng quỹ đạo riêng của mỗi policy. Tại Fairbanks-1, MAE giảm từ 0,01049 K xuống 0,00628 K. Proxy trung bình trên bốn ca tăng 0,1543%, nên không mở development. [Đo sàng lọc](screen.json)

Tái lập sàng lọc từ gốc repo bằng Python dự án sau khi chạy smoke.

```bash
PYTHONPATH="$PWD" python research/rounds/round-033-responsive-adaptive-observer/run_screen.py
```
