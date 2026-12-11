# Vòng round-055-ml-frozen-denoised

Trạng thái hiện tại: **đã vượt các cổng kiểm định cục bộ — pass 8/8 unit test (`unittest`), pass smoke 6/6 (`0` lỗi, `0` fallback), vượt đối chứng vòng kín 6 ca 1.440 bước thắng 6/6 so với Responsive (`+2,8926%`, `worst_reg = 0,0000%`) và thắng R054 trên 5/6 ca (`denver_2 +0,78%`, `fairbanks_2 +0,44%`, `phoenix_5 +0,24%`, `atlanta_2 +0,09%`, `singapore_3 +0,09%`), đồng thời thắng R054 trên cả 2 bài kiểm chứng dài hạn 12 ngày (3.456 bước) ở 2 khí hậu nặng nhất (`fairbanks_1 +0,1184%`, `phoenix_5 +0,0750%`, `0` mâu thuẫn ML)**. Sẵn sàng chạy full 8.640 bước `development` + `confirmation` 10 ca giữ riêng trên Colab và xuất notebook Kaggle.

- **Policy ứng viên:** [`ResponsiveMLFrozenDenoisedPolicy`](../../policies/responsive_ml_frozen_denoised.py) (SHA-256 `fb93d315757e7159f55aceacc575b69c78876fd4862dd212c5f457cd3042d50d`)
- **Đối chứng chính:** [`ResponsiveMLLongHorizonPolicy`](../../policies/responsive_ml_longhorizon.py) (R054, đã xác thực 8.640 bước Colab đạt `+3,1286%` vs B0 trên 4 ca development và `+3,5592%`, 10/10 thắng trên 10 ca confirmation giữ riêng), [`ResponsiveMLArcticShieldPolicy`](../../policies/responsive_ml_arctic_shield.py) (R053, Kaggle public **0.00922** theo báo cáo nhóm), [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (Kaggle public **0.00939**), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (Kaggle public **0.00953**).
- **Ràng buộc:** giữ nguyên lưới cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline (`121 KB`), GBDT độ sâu 3 vector hóa khớp bit-exact (`max_diff < 1e-12`), huấn luyện & kiểm định LOBO **chỉ trên 4 tòa development** (`building_train_1, _2, _4, _5`), tuyệt đối không dùng `building_train_7`/`_8`.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `unit_tests` (`tests/test_r055_policy.py`) | 8/8 | **passed (`max_diff < 1e-12`, 0 guarded steps)** |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | **complete (`0` lỗi, `0` fallback)** |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | **6/6 thắng vs Resp (`+2,8926%`, `worst_reg = 0,0000%`), 5/6 thắng vs R054** |
| `long_horizon` (3.456 bước / 12 ngày, `fairbanks_1` & `phoenix_5`) | 2/2 | **passed (2/2 thắng vs R054: `fairbanks_1 +0,1184%`, `phoenix_5 +0,0750%`, `0` ML contradictions)** |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (chạy trên Colab) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (chạy trên Colab) |

## Ba cải tiến cốt lõi của R055

1. **Sửa lỗi tự triệt tiêu `prev_innov` trong bộ khử nhiễu dư nhiệt (Frozen-`prev_innov` Thermal Denoiser) + tái huấn luyện hệ 3 mô hình GBDT trên 10 ca development:**
   - Phát hiện ở R052–R054: khi tính dư nhiệt tại `t0+1` và `t0+2`, đặc trưng `prev_innov` truyền vào bộ khử nhiễu chứa chính bước nhảy rời phòng `innov_0`, khiến mô hình trừ nhầm `-0,57` đến `-0,63` đơn vị người khỏi `p1_d`.
   - Sửa nhân quả: đóng băng `prev_innov` tại ảnh chụp trước sự kiện `t0-1` (`prev_innov_override = ev["prev_innov0"]`) cho cả xác nhận Responsive `t0+1`, GBDT Tầng 1 `t0+1`, thu hồi nảy ngược ML `t0+2`, và GBDT Tầng 2 `t0+2`.
   - **Kiểm định Nested LOBO 4 tòa development (`lobo-audit.json`, 10 ca R054 on-policy trên `building_train_1, _2, _4, _5`):**
     - Thermal Denoiser giảm held-out MAE **64,8%–68,9%** (`b1 -64,8%`, `b2 -68,9%`, `b4 -68,5%`, `b5 -65,0%`).
     - GBDT Tầng 1 (`@0.92`): **recall nhảy từ `85,25%` (R052) lên `96,07%` (`1.125/1.171`)**, **precision `99,56%` (`FP = 5`)**, **near-band FP giảm 7,4× (`1,253% -> 0,17%`, chỉ `2/1.171`)**.
   - Bổ sung vector hóa suy luận GBDT độ sâu 3 thuần NumPy (`_compile_gbdt` + `_predict_gbdt`, sai lệch `< 1e-12`), `fast_sig` dùng tín hiệu đã khử nhiễu, thu hồi nảy ngược ML tại `t0+2`, và **khiên kép vật lý gốc + khử nhiễu (`sp0_el <= 0.40`, `znp <= 0.65`, `0.55 <= ps2 <= 1.65`, `0.52 <= ps2_d <= 1.70`, `ML_THR = 0.93`) trong `cold_weather`** sau khi thực nghiệm 12 ngày `fairbanks_1` chứng minh bỏ chặn gốc làm tăng `-1.81 dProd` ở `-42°C`.
2. **Tắt hâm bồn boiler về đêm (`310 K`) và xả sớm từ `16:00` chỉ khi không đóng băng (`not cold_weather and daily_outside >= 273.15 K`):**
   - Trong R054, sau khi xả bồn `18:00–18:55`, lớp nền `_decide` hâm ngược bồn lên `350 K` lúc `19:00–21:00` khi `heat_clock < 24`. Ép `310 K` và xóa `boost_until` khi trống người ở thời tiết không đóng băng cộng thêm xả an toàn từ `16:00` khi áp bơm thấp cắt mạnh gas/carbon ở khí hậu ôn hòa (`denver_2 +0,78%` vs R054) trong khi giữ `boiler_night_off_steps = 0` trên toàn bộ `fairbanks_1`.
3. **Chặn trần trên `lead_scale <= 1.60` cho ngày nóng (`daily_outside >= 285 K`):**
   - Ngăn hiện tượng `lead_scale` bị kéo trôi lên `2.62` trên 30 ngày `phoenix_5` ở R054 mà không hạ sàn `< 1.0`.

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive & R054)

Nguồn: [`screen.json`](screen.json).

| Scenario | Proxy Resp | Proxy R054 | Proxy R055 | vs Resp | vs R054 | `dProd` (vs Resp) | `dE` (vs Resp) | `dC` (vs Resp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.038485 | **0.038772** | **+2,6944%** | -0,7459%* | -0.0494 | -2.22 | -5.66 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013035 | **0.013004** | **+3,0558%** | **+0,2389%** | +0.0940 | -2.19 | -0.48 |
| `building_train_4/denver_2` | 0.003670 | 0.003565 | **0.003537** | **+3,6222%** | **+0,7802%** | -0.0090 | -0.24 | -0.74 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000657 | **0.000656** | **+9,6421%** | **+0,0922%** | +0.0001 | -0.14 | -0.36 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017270 | **0.017193** | **+2,8143%** | **+0,4447%** | +0.2338 | -0.77 | -2.11 |
| `building_train_4/singapore_3` | 0.007034 | 0.006841 | **0.006835** | **+2,8237%** | **+0,0863%** | +0.0657 | -1.01 | -0.22 |
| **Trung bình 6 ca** | **0.013730** | **0.013309** | **0.013333** | **+2,8926%** | -0,1813%* | **+0.3352** | **-6.57** | **-9.57** |

*\*Ghi chú `fairbanks_1` 5 ngày:* trong giờ có người, R055 thắng R054 **`+0,480` reward (`+1,04%`)** trên cả 3 thành phần (`dP +0.0076, dE -0.68, dC -1.70`); mức lệch `-0,75%` chỉ đến từ 1 lần bước nhảy rời rạc `lead_scale` (`0.88 -> 1.08`) lúc 04:00–05:00 sáng Ngày 4 và đã đảo chiều thắng R054 trên bài chạy dài hạn 12 ngày dưới đây.

## Kiểm chứng dài hạn 12 ngày (3.456 bước, R055 vs R054)

Nguồn: [`long-horizon-12d.json`](long-horizon-12d.json).

| Scenario (12 ngày / 3.456 bước) | Proxy R054 | Proxy R055 | vs R054 | `dProd` (vs R054) | `dE` (vs R054) | `dC` (vs R054) | ML credits (R054 → R055) | ML contradictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.052064 | **0.052002** | **+0,1184%** | -0.0713 | **-0.22** | **-1.06** | 231 → **294** (+27,3%) | **0** |
| `building_train_1/phoenix_5` | 0.013629 | **0.013619** | **+0,0750%** | -0.0019 | **-0.15** | **-0.03** | 288 → **303** (+5,2%) | **0** |

## Xác thực đầy đủ 8.640 bước `development` trên Colab (4 ca × 3 policy)

Nguồn: [`colab-dev-verified.json`](colab-dev-verified.json) (SHA-256 `f854f6a9...`, `source_commit: befc0a81...`, `meets_development_protocol: true`).

| Scenario (8.640 bước) | Local Proxy B0 | Local Proxy Resp | Local Proxy R054 | Local Proxy R055 | vs B0 | vs Resp | vs R054 | `Prod` R055 | `E` R055 | `C` R055 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.042412 | 0.041965 | 0.041207 | **0.041049** | **+3,213%** | **+2,181%** | **+0,382%** | -6.1048 | 503.63 | 1251.39 |
| `building_train_1/phoenix_5` | 0.014113 | 0.014035 | 0.013764 | **0.013712** | **+2,839%** | **+2,298%** | **+0,374%** | -0.5768 | 480.06 | 110.58 |
| `building_train_4/denver_2` | 0.004636 | 0.004476 | 0.004348 | **0.004412** | **+4,851%** | **+1,441%** | -1,465% | -0.9120 | 54.69 | 133.15 |
| `building_train_1/atlanta_2` | 0.002697 | 0.002600 | 0.002542 | **0.002548** | **+5,523%** | **+2,005%** | -0,224% | -0.3714 | 51.75 | 57.21 |
| **Trung bình 4 ca (8.640)** | **0.015965** | **0.015769** | **0.015465** | **0.015430** | **+3,347%** | **+2,147%** | **+0,225%** | **-7.9651** | **1090.13** | **1552.33** |

- **Thắng tuyệt đối trên cả 3 thành phần reward cùng lúc (tổng 4 ca):**
  - `normalized_productivity_regret`: **`-7.9651`** (tốt hơn B0 `-10.8174` `+26,4%`, tốt hơn Responsive `-14.8030` `+46,2%`, tốt hơn R054 `-9.7555` `+18,4%`).
  - `normalized_energy_cost`: **`1090.13`** (giảm `-35.75` vs B0, `-18.66` vs Resp, `-0.28` vs R054).
  - `normalized_carbon_emission`: **`1552.33`** (giảm `-48.02` vs B0, `-19.34` vs Resp, `-0.37` vs R054).
- **Hiệu năng chạy thực tế:** tổng runtime 4 ca 8.640 bước của R055 là **`3.160,5 s`**, **nhanh hơn cả B0 (`3.807,8 s`) lẫn Responsive (`3.345,0 s`)** nhờ vector hóa suy luận GBDT thuần NumPy.
- **Nhận xét minh bạch:** `denver_2` có 1 mâu thuẫn ML (`contr = 1`) và `boiler_night_off` nên `Prod = -0.9120` cao hơn R054 (`-0.1304`), bù lại `fairbanks_1` (`+0,382%`, `ml_credits = 680`, `ml_rev = 45`, `0` contradictions) và `phoenix_5` (`+0,374%`, `lead_scale = 1.600` đúng trần thiết kế, `0` contradictions) tăng rất mạnh.
- **Trạng thái public Kaggle:** chưa có (đang chờ chạy `confirmation` 10 ca nếu muốn và nộp notebook Kaggle).
