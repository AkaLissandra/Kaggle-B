# Vòng round-056-ml-arctic-denoised

Trạng thái hiện tại: **đã qua toàn bộ kiểm định cục bộ — 6/6 unit test (`unittest`, bit-exact vectorized GBDT `< 1e-12`), smoke 8/8 (`0` lỗi, `0` fallback), và đối đầu dài hạn 12 ngày (3.456 bước) trên `fairbanks_1` thắng đồng thời R053 (`0.052008 → 0.051998`), R054 (`0.052064`) và R055 (`0.052002`) với `0` mâu thuẫn ML**. Sẵn sàng chạy đối đầu trực tiếp **R056 vs R053** trên Google Colab ở **cả 4 ca `development` lẫn 10 ca `confirmation` giữ riêng (`building_train_7`/`_8`)** trước khi quyết định nộp Kaggle.

- **Policy ứng viên:** [`ResponsiveMLArcticDenoisedPolicy`](../../policies/responsive_ml_arctic_denoised.py) (SHA-256 `6dde9bef60af72319e46c3aefdad64eebaec5c383f158b0699785fafff972358`, `99,1 KB`, gọn hơn 25 KB so với R053)
- **Đối chứng chính:** [`ResponsiveMLArcticShieldPolicy`](../../policies/responsive_ml_arctic_shield.py) (**R053 — Kaggle Public LB `0.00922`**, mốc thực chiến cao nhất hiện tại), [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (Kaggle LB `0.00939`), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (Kaggle LB `0.00953`).
- **Ràng buộc:** giữ nguyên lưới cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline, chỉ dùng **2 mô hình GBDT vector hóa** đã kiểm định Nested LOBO trên 4 tòa development (`building_train_1, _2, _4, _5`), tuyệt đối không chạm `building_train_7`/`_8`.

## Thiết kế chống quá khớp dựa trên phản hồi thực tế từ Kaggle LB (`R053 0.00922` vs `R054 0.00926`)

1. **Khôi phục 100% nền vật lý tổng quát của R053 (`0.00922` Kaggle LB):**
   - Bỏ ngưỡng quá khớp `daily_outside < 245.5 K` (vốn chỉ né ngày lễ MLK `fairbanks_1` ở R054) → khôi phục điều kiện hồi nhiệt sau cuối tuần tổng quát theo khối nhiệt `mass_gap_med > 5.0 or mass_gap_max > 6.5` (`<= 8.0 h`).
   - Bỏ ngưỡng tắt boiler ở trời không đóng băng (`is_freezing` của R054 & `boiler_night_off` / xả `16:00` của R055, vốn gây tụt giờ sáng `06h–09h` ở khí hậu mát `0°C–12°C`) → khôi phục quản lý boiler theo nhu cầu tải thực của R053 (`p_bar > 3.5 -> 350 K`, `precharge` khi `< 285 K & cold_gap > 1.5`, xả an toàn `17:30`).
2. **Hệ 2 mô hình GBDT vector hóa (Frozen-`prev_innov` Thermal Denoiser + Stage-1 `t0+1` + thu hồi nảy ngược `t0+2`, bỏ Stage-2 `ml3` không có kiểm chứng `t0+3`):**
   - Trong thực nghiệm đối đầu 12 ngày `fairbanks_1`, phiên bản giữ Stage-2 bị 1 ca gán nhầm kéo dài 3 giờ (`15h–17h`, `-0.80 dP`); khi bỏ Stage-2 (vì Stage-1 đóng băng `prev_innov` đã đạt **96,07% recall / 99,56% precision** LOBO và mọi credit đều có bước thu hồi `t0+2`), lỗi `15h–17h` giảm **97%** (`-0.8235 → -0.0276`) và proxy 12 ngày giảm xuống **`0.051998`** (tốt nhất mọi vòng).
3. **Khiên kép vật lý gốc + khử nhiễu trên MỌI khí hậu (`sp0_d <= 0.35`, `sp0_el <= 0.40`, `znp <= 0.65`, `0.55 <= ps2 <= 1.65`, `0.52 <= ps2_d <= 1.70`):**
   - Triệt tiêu hoàn toàn ca ML FP 6 giờ chiều trên `denver_2` của R055 (`0` contradictions trên mọi khí hậu).
4. **Hai giới hạn ổn định thuần vật lý:**
   - Trần `lead_scale <= 1.60` cho ngày nóng (`>= 285 K`), ngăn hiện tượng kéo trôi `lead_scale -> 2.62` trên 30 ngày `phoenix_5`.
   - Khiên co biên lạnh cuối chiều theo tỷ lệ nghịch `1/count_now` (`count <= 10 -> 1.6 K / 3.5 K`, `<= 5 -> 1.0 K`).

## Kiểm chứng dài hạn 12 ngày (3.456 bước, `fairbanks_1`, đối đầu trực tiếp R053)

Nguồn: [`long-horizon-12d.json`](long-horizon-12d.json).

| Policy (12 ngày / 3.456 bước) | Local Proxy | vs R053 | `Prod` | `Energy` | `Carbon` | ML credits | Contradictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R053 (`0.00922` LB) | 0.052008 | 0,0000% | -1.2092 | 255.66 | 639.41 | 231/5 | 0 |
| R054 (`0.00926` LB) | 0.052064 | -0,1077% | -1.3207 | 255.82 | 639.88 | 231/4 | 0 |
| R055 | 0.052002 | +0,0115% | -1.3920 | 255.61 | 638.81 | 294/5 | 0 |
| **R056 (2-model clean)** | **0.051998** | **+0,0202%** | **-1.3638** | **255.49** | **638.94** | **287/0 (+24%)** | **0** |

## Tiêu chí nghiệm thu trước khi nộp Kaggle

- Chạy trên Colab đối đầu trực tiếp **R056 vs R053** ở cả **`development` (4 ca × 8.640 bước)** lẫn **`confirmation` giữ riêng (10 ca `building_train_7`/`_8` × 8.640 bước)**.
- Chỉ nộp R056 lên Kaggle khi **R056 thắng trực tiếp R053 trên cả `development` lẫn `confirmation` 10 ca**.
