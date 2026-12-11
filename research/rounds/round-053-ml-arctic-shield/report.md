# Vòng round-053-ml-arctic-shield

Trạng thái hiện tại: **đã vượt toàn bộ cổng cục bộ — pass 22/22 unit test, pass smoke 6/6 (`0` lỗi, `0` fallback), bứt phá vượt cổng sàng lọc vòng kín 6 ca 1.440 bước đạt `+3,1757%` so với Responsive gốc (thắng 6/6, thoái lui tối đa `0,0000%`, vượt R051 `+1,2654%` với 5 thắng 1 hòa 0 thua và vượt cả R052 `+0,2625%`, với `0` mâu thuẫn ML trên cả 6 ca và tổng `dProd` dương `+0.4062` tốt hơn Responsive!), đồng thời vượt kiểm định dài hạn 12 ngày (3.456 bước) trên cả 2 ca mùa đông: `fairbanks_1` đạt `+2,8886%` so với Responsive (`0` ML FP, `0` Resp FP, giảm 77,1% phạt tiện nghi) và `denver_2` đạt `+2,8733%` so với R051 (`0` ML FP, `0` Resp FP)**. Giai đoạn `development` đủ 8.640 bước (12 job) sẵn sàng chạy trên Google Colab để đối chiếu chính thức và xuất notebook Kaggle.

- **Policy ứng viên:** [`ResponsiveMLArcticShieldPolicy`](../../policies/responsive_ml_arctic_shield.py) (SHA-256 `805df1af4e156f811aaaa2379a3adb5287dc1fa14d0a6257f5f41a16fd98885f`)
- **Đối chứng chính:** [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (SHA-256 `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`, Kaggle public **0.00939** theo báo cáo nhóm), [`ResponsiveMLTwoStagePolicy`](../../policies/responsive_ml_twostage.py) (R051, đã xác thực 8.640 bước trên Colab đạt `+1,6667%` vs B0 và `+0,4462%` vs Responsive), [`ResponsiveMLGraphDenoisedPolicy`](../../policies/responsive_ml_graph_denoised.py) (R052), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (Kaggle public **0.00953**).
- **Ràng buộc:** giữ nguyên lưới tìm kiếm cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline (`124 KB`), kế thừa nguyên hệ 3 mô hình ML LOBO từ R052, không đọc/huấn luyện/tinh chỉnh trên `building_train_7`/`_8` trước confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `lobo_audit` (kế thừa hệ 3 mô hình ML R052, 4 tòa dev) | 8/8 | passed (`Thermal MAE -64%..-72%`, `FP -40%`, `Prec 99,25%`) |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | complete (`0` lỗi, `0` fallback) |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | **passed (`+3,1757%` vs Resp, `+1,2654%` vs R051, `+0,2625%` vs R052)** |
| `long_horizon_12d` (3.456 bước, `fairbanks_1` & `denver_2`) | 2/2 | **passed (`fairbanks_1 +2,8886%` vs Resp, `denver_2 +2,8733%` vs R051, `0` FP)** |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (sẵn sàng chạy trên Colab) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (chưa mở) |

## Cơ chế nâng cấp của R053 (Khắc phục dứt điểm 2 nguồn rò rỉ `dProd` dài hạn Ngày 6–30)

Sinh tự chứa qua [`build_r053_policy.py`](../../training/ml-occupancy/build_r053_policy.py), kế thừa nguyên hệ 3 mô hình ML nhân quả (Khử nhiễu dư nhiệt + Đồ thị mặt bằng `zone_map` + Mặt nạ vùng còn người Tầng 1 & Tầng 2) và nền vật lý của R052, bổ sung 3 lớp bảo vệ dài hạn:

1. **Khiên xác nhận 2 bước khử nhiễu & thu hồi cho tập gán Responsive gốc (`resp_FP` shield):**
   - Trong chẩn đoán dài hạn 15 ngày trên `fairbanks_1`, việc nâng trực tiếp `OCC_RELEASE_COLD = 6.0 K` cho tín hiệu 1 bước của Responsive khiến 1 ca `resp_FP` (32 bước) bị phạt bình phương gấp 4 lần (`-1.5028 dProd`).
   - R053 giữ biên lạnh cơ sở `OCC_RELEASE_COLD = 3.0 K` khi Responsive mới gán ở `t0`, sau đó kiểm định lại ở `t0+1` bằng cả tín hiệu gốc và tín hiệu đã khử nhiễu qua GBDT nhiệt: thu hồi ngay nếu nảy ngược (`p1 < -0.45 & ps2_d < 0.40` hoặc `ps2 < 0.25 & ps2_d < 0.30`), và chỉ mở khóa nới sâu `OCC_RELEASE_COLD_DEEP = 6.0 K` khi xác nhận bền (`ps2 >= 0.55`, `ps2_d >= 0.45`, `p1 >= -0.25`). Kết quả: triệt tiêu hoàn toàn `resp_FP` (`-1.5028 -> 0.0000`).
2. **Co biên lạnh theo tỷ lệ nghịch số người cuối chiều (`1 / count_now` shield):**
   - Vì hàm reward chuẩn hóa phạt tiện nghi theo tổng số người trong tòa nhà, mỗi người còn lại lúc cuối chiều (`count_now <= 6`) mang trọng số phạt gấp 10–48 lần giữa ngày. Khi `count_now <= 6`, R053 thu gọn biên nới lạnh xuống `4.0 K` (Responsive đã xác nhận) và `2.0 K` (ML), giảm 55–64% rủi ro phạt bình phương trong khi vẫn giữ trọn tiết kiệm cả buổi chiều.
3. **Sưởi đón giờ nhận biết khối nhiệt `mass` chuyên biệt cho sáng sau cuối tuần Bắc Cực (kèm mở khóa `_dispatch`):**
   - Sau 59 giờ cuối tuần đóng băng `-31°C` tại Fairbanks (`01-09`), khối nhiệt tường/sàn (`self.mass`) tụt sâu `10–12 K` dưới ngưỡng tiện nghi, khiến giới hạn `LEAD_MAX_HOURS = 3.0 h` của Responsive và `lead_scale = 0.93` của R052 không đủ công suất hồi nhiệt (mất `-4.76` ở Responsive và `-6.30` ở R052 chỉ trong sáng+trưa thứ Hai `01-09`).
   - R053 kích hoạt mở rộng tối đa tới `8.0 h` (`LEAD_HOURS_PER_K = 0.11`, `eff_scale >= 2.40`, tắt `warm_zone_defer`, và **bỏ qua bộ hoãn theo AHU trong `_dispatch` khi đang hồi phục đóng băng sâu**) **duy nhất** khi đồng thời thỏa: `cold_weather`, sau cuối tuần (`day == 0 & hour < day_start` hoặc `day == 6 & hour >= 20.0`), và khối nhiệt đóng băng sâu (`mass_gap_med > 5.0` hoặc `mass_gap_max > 6.5`). Toàn bộ các đêm thứ Ba–thứ Sáu và khí hậu không Bắc Cực giữ nguyên `lead_scale` kinh tế p95 của R052 (sàn Bắc Cực `0.70`, không để thứ Hai đẩy thang ngày thường). Kết quả: trên `fairbanks_1` 12 ngày, nhánh này chỉ bật đúng **95 bước** vào đêm/sáng `01-08/09`, cắt giảm phạt sáng+trưa `01-09` tới **86,5%** (`-4.76 -> -0.64`) đồng thời **giảm thêm cả năng lượng lẫn carbon** nhờ hồi nhiệt mượt không bão hòa quạt/lò.

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive, R051 & R052)

Nguồn: [`screen.json`](screen.json), chạy qua [`run_screen.py`](run_screen.py). Lưu ý: `dProd > 0` là tiện nghi tốt hơn; `dE < 0` và `dC < 0` là giảm năng lượng và phát thải.

| Scenario | Proxy Resp | Proxy R051 | Proxy R052 | Proxy R053 | vs Resp | vs R051 | vs R052 | `dProd` (vs Resp) | `dE` (vs Resp) | `dC` (vs Resp) | `mlCr (s2)` | `mlCon` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039228 | 0.038666 | **0.038391** | **+3,6499%** | **+2,1325%** | **+0,7091%** | -0.0623 | -3.01 | -7.65 | 108 (1) | 0 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013041 | 0.013035 | **0.013035** | **+2,8237%** | **+0,0441%** | +0,0000% | +0.0954 | -2.00 | -0.44 | 139 (2) | 0 |
| `building_train_4/denver_2` | 0.003670 | 0.003580 | 0.003563 | **0.003563** | **+2,9019%** | **+0,4784%** | +0,0000% | -0.0031 | -0.26 | -0.52 | 26 (0) | 0 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000664 | 0.000664 | **0.000664** | **+8,6390%** | +0,0000% | +0,0000% | +0.0001 | -0.13 | -0.32 | 5 (0) | 0 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017424 | 0.017205 | **0.017270** | **+2,3801%** | **+0,8853%** | -0,3734% | +0.3105 | -0.62 | -1.48 | 298 (4) | 0 |
| `building_train_4/singapore_3` | 0.007034 | 0.006850 | 0.006841 | **0.006841** | **+2,7397%** | **+0,1259%** | +0,0000% | +0.0656 | -0.98 | -0.21 | 54 (0) | 0 |
| **Trung bình 6 ca** | **0.013730** | **0.013464** | **0.013329** | **0.013294** | **+3,1757%** | **+1,2654%** | **+0,2625%** | **+0.4062** | **-7.00** | **-10.62** | — | **0** |

## Kiểm chứng ổn định dài hạn 12 ngày (3.456 bước — băng qua cuối tuần đóng băng Bắc Cực)

Nguồn: [`long-horizon-12d.json`](long-horizon-12d.json).

- **`building_train_1/fairbanks_1` (3.456 bước):**
  - Responsive gốc: proxy `0.053555` (`E = 260.311`, `C = 649.267`, `Prod = -5.2857`, sáng+trưa `01-09` là `-4.7589`).
  - **R053:** proxy **`0.052008`** (**`+2,8891%` so với Responsive**), thắng đồng thời cả 3 thành phần: `E = 255.659` (`-4.652`), `C = 639.411` (`-9.856`), `Prod = -1.2092` (giảm **77,1%** phạt tiện nghi, sáng+trưa `01-09` còn `-0.6442`), với **`0` ML FP, `0` Resp FP, `0` mâu thuẫn ML**.
- **`building_train_4/denver_2` (3.456 bước):**
  - R051: proxy `0.004558` (`Prod = -0.4998`, trong đó `13_18_ml_FP = -0.4663` suốt 61 bước ngày `03-06`).
  - **R053:** proxy **`0.004427`** (**`+2,8698%` so với R051**), `E = 22.360`, `C = 53.984`, `Prod = -0.0516` (giảm **89,7%** phạt tiện nghi), **`0` ML FP, `0` Resp FP**.

## Kết quả Smoke (288 bước, hợp đồng action 100%, 0 lỗi, 0 fallback)

- `building_train_1/atlanta_2`: B0 `-0.02422`, Responsive `-0.00327`, `ml-arctic-shield` `-0.04262` (`prod = 0.0`, `fallbacks = 0`).
- `building_train_4/denver_2`: B0 `-0.94153`, Responsive `-0.64651`, `ml-arctic-shield` `-0.67355` (`prod = 0.0`, `fallbacks = 0`).
- **Trạng thái public Kaggle:** chưa có (chờ chạy full 8.640 bước `development` trên Colab rồi xuất notebook nộp).
