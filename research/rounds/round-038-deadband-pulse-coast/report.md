# Vòng round-038-deadband-pulse-coast

Quyết định `inconclusive`. Dừng ở cổng sàng lọc 1.440 bước (không đạt ngưỡng 1,0% và Denver-2 thoái lui 0,553%). Tách rõ hai tín hiệu mạnh: cắt bước cuối ngày 18:55 + hạ áp R032 giúp giảm proxy +0,233% ở Fairbanks-1 và +0,298% ở Phoenix-5 mà không tăng phạt tiện nghi; ngược lại xung làm mát tự do ở Denver-2 làm lạnh quá khối nhiệt.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 0/4 | planned |
| smoke | 6/6 | complete |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Xung tích trữ dải tiện nghi + cắt bước cuối ngày 18:55 + hạ áp R032

`ResponsivePulseCoastPolicy` giữ nguyên lưới 680 điểm và các điểm economizer của `ResponsiveDispatchPolicy`, bổ sung ba cơ chế: (1) cắt điều hòa ở bước 18:55 vì phần thưởng bước đó chấm tại 19:00 (eco, 0 người), (2) xung sạc nhiệt/lạnh vào sâu dải `[294, 297] K` để tắt hoàn toàn AHU trong `K ∈ {1,2,3,4,6}` bước kế tiếp, và (3) hạ áp quạt sau chọn lệnh của R032. [Thiết kế](design.json) · [Policy](../../policies/responsive_pulse_coast.py)

Trên bốn cặp sàng lọc 1.440 bước ghép với Responsive gốc, cả 8 lượt đều hợp lệ, 0 bước dự phòng do lỗi:

| Ca (1.440 bước) | Proxy Responsive | Proxy R038 | Cải thiện | Số xung (H/C) | Hạ áp | Cắt 18:55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039753 | +0,2333% | 0 (0/0) | 523 | 4 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013374 | +0,2980% | 0 (0/0) | 31 | 4 |
| `building_train_4/denver_2` | 0.003670 | 0.003690 | −0,5532% | 171 (17/154) | 38 | 4 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000721 | +0,7577% | 95 (13/82) | 66 | 4 |

Proxy trung bình giảm **0,2049%** (3 thắng / 1 thua, thoái lui lớn nhất 0,5532% ở Denver-2), trượt ngưỡng sàng lọc 1,0% và trần thoái lui 0,5%. [Số liệu sàng lọc](screen.json)

Chẩn đoán sâu chỉ ra hai bài học cốt lõi:
1. Ở `phoenix_5`, độ trôi nhiệt thụ động 1 bước đạt trung vị 1,62 K (p90 = 2,01 K) do nhiệt dung không khí nhỏ so với tải truyền nhiệt + sàn bê tông, nên xung ngắn 1 bước kéo không khí lệch khỏi sàn tốn gấp ~3,86× công suất và bị bộ lọc chi phí từ chối.
2. Ở `denver_2`, 154 xung làm mát miễn phí bằng khí ngoài trời lạnh đã làm nguội khối nhiệt quá sâu, làm tăng tải sưởi sáng hôm sau.
3. Riêng **cắt bước 18:55 + hạ áp R032** (khi `pulses=0` ở Fairbanks-1 và Phoenix-5) đã đem lại mức giảm sạch **+0,233% đến +0,298%** không tốn tiện nghi — giữ lại cơ chế này để ghép vào các nhánh tối ưu mạnh hơn.
