# Vòng round-039-ml-occupancy-attribution

Trạng thái hiện tại: **đã vượt cổng LOBO giữ riêng tòa nhà và cổng sàng lọc vòng kín 1.440 bước (`+1,1435%`, 4/4 thắng, thoái lui 0,000%)**, đủ điều kiện mở đánh giá `development` đủ 8.640 bước ghép cặp với B0 và Responsive gốc.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| lobo_audit (4 tòa development giữ riêng) | 6/6 | passed |
| smoke (288 bước) | 6/6 | complete |
| screen (1.440 bước ghép cặp Responsive) | 4/4 | passed |
| development (8.640 bước) | 0/12 | planned |
| confirmation (8.640 bước, `building_train_7`, `_8`) | 0/10 | planned |

## Cơ chế lai vật lý + ML GBDT 2-bước gán rời đi & giải phóng dải kép

`ResponsiveMLOccupancyPolicy` giữ nguyên lưới điều phối 680 điểm và các điểm economizer của `ResponsiveDispatchPolicy`, bổ sung bốn cơ chế chặt chẽ:
1. **GBDT 2-bước kiên định nhiệt (60 cây độ sâu 3, suy luận thuần NumPy nhúng trực tiếp):** với các sự kiện giảm `num_occupants` ban ngày (`hour < 19`) mà Responsive bỏ qua, policy đợi đúng 1 bước nhân quả (5 phút) để trích 25 đặc trưng nhân quả (đột biến nhiệt tại `t0`, tín hiệu xác nhận tại `t0+1`, `persist2 = 0.84 * (p0 + min(p1, 0.35))`, độ giảm tải `load_drop2`, nhiễu riêng từng vùng `zone_noise_person`, nhảy công suất HVAC `hvac_jump0/1`, và thứ hạng trong sự kiện).
2. **Bảo toàn tổng số người & thu hồi mâu thuẫn:** chỉ gán tối đa `moved` người mỗi sự kiện, siết ngưỡng xác suất theo rủi ro (`0.94` mặc định, `0.97` khi `count < 12` hoặc `capacity == 1`, `0.985` khi `count < 5`), và lập tức thu hồi tín chỉ ML nếu tổng khe còn lại nhỏ hơn `num_occupants` hoặc vượt `capacity`.
3. **Giải phóng dải kép sưởi & làm mát (`comfort_low - 3 K`, `comfort_high + 10 K`):** khắc phục điểm mù của R036/R037 vốn chỉ nới dải sưởi và bỏ qua toàn bộ vùng làm mát.
4. **Cắt điều hòa bước cuối ngày `18:55` + `HOT_WATER_IDLE = 310 K` + hạ áp quạt sau chọn lệnh R032.**

[Thiết kế](design.json) · [Policy](../../policies/responsive_ml_occupancy.py) · [Mã huấn luyện](../../training/ml-occupancy/train_gbdt.py)

## Kiểm định chéo giữ riêng từng tòa nhà (4-Building LOBO)

Huấn luyện chỉ dùng nhãn mô phỏng từ 4 tòa nhà development (`building_train_1`, `_2`, `_4`, `_5`), hoàn toàn tách biệt với 2 tòa confirmation (`building_train_7`, `_8`). Trên các sự kiện ban ngày mà Responsive gốc bỏ sót (642 lượt rời đi thực):

| Ngưỡng xác suất | TP / Thực (Recall) | FP | Precision | Gán nhầm sát biên ≤ 0,6 K |
| --- | ---: | ---: | ---: | ---: |
| `0.90` | 595 / 642 (92,7%) | 2 | 99,66% | 2 / 507 (0,39%) |
| `0.95` | 574 / 642 (89,4%) | 2 | 99,65% | 2 / 489 (0,41%) |
| `0.97` | 562 / 642 (87,5%) | 2 | 99,65% | 2 / 479 (0,42%) |
| `0.98` | 546 / 642 (85,0%) | 2 | 99,64% | 2 / 463 (0,43%) |

Chi tiết từng tòa nhà giữ riêng tại ngưỡng `0.95` ([lobo-audit.json](lobo-audit.json)):
- `building_train_1/phoenix_5`: 127/127 (recall 100,0%, 0 FP, 0/124 sát biên)
- `building_train_4/singapore_3`: 50/51 (recall 98,0%, 0 FP, 0/50 sát biên)
- `building_train_2/fairbanks_2` (85 vùng): 262/296 (recall 88,5%, 1 FP, 1/207 sát biên)
- `building_train_1/fairbanks_1` (−42°C): 90/106 (recall 84,9%, 1 FP, 1/86 sát biên)
- `building_train_5/phoenix_1`: 20/25 (recall 80,0%, 0 FP, 0/10 sát biên)
- `building_train_4/denver_2` (`capacity=1`): 25/37 (recall 67,6%, 0 FP, 0/12 sát biên)

## Kết quả sàng lọc vòng kín 1.440 bước ghép cặp với Responsive gốc

Tất cả 8 lượt sàng lọc đạt 1.440/1.440 bước hợp lệ, 0 bước dự phòng do lỗi ([screen.json](screen.json)):

| Ca (1.440 bước) | Proxy Responsive | Proxy R039 | Cải thiện | ΔTiện nghi | ΔNăng lượng | ΔCarbon | Tín chỉ ML | Vùng-bước nhả thêm | Thu hồi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039503 | **+0,8597%** | −0,027 | −0,67 | −1,87 | 76 | +1.086 | 1 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013111 | **+2,2580%** | +0,031 | −1,71 | −0,38 | 118 | +1.804 | 0 |
| `building_train_4/denver_2` | 0.003670 | 0.003658 | **+0,3099%** | −0,001 | −0,03 | −0,05 | 16 | +743 | 0 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000724 | **+0,3397%** | −0,000 | −0,01 | −0,01 | 5 | +113 | 0 |
| **Trung bình 4 ca** | **0.014414** | **0.014249** | **+1,1435%** | — | — | — | **215** | **+3.746** | **1** |

Lưu ý: ở `fairbanks_1`, mức chênh phạt tiện nghi `−0,027` chủ yếu nằm ở giờ `06:00` (`−0,018`) do sàn nhà nguội nhẹ hơn qua đêm sau khi nhả vùng buổi chiều; phạt tiện nghi cả buổi chiều `13:00–18:59` chỉ chênh `−0,0045`. Không xuất hiện bùng phạt tiện nghi ở `denver_2` như R037.
