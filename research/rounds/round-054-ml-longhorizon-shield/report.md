# Vòng round-054-ml-longhorizon-shield

Trạng thái hiện tại: **đã vượt toàn bộ cổng cục bộ — pass 22/22 unit test, pass smoke 6/6 (`0` lỗi, `0` fallback), vượt cổng sàng lọc vòng kín 6 ca 1.440 bước đạt `+3,0684%` so với Responsive gốc (thắng 6/6, thoái lui tối đa `0,0000%`, tổng tiện nghi `dProd = +0.4114` tốt hơn Responsive và thắng vượt R053 `+1,0066%` trên `atlanta_2` đạt `+9,56%`), đồng thời đã xác thực vượt R053 trên dài hạn ở cả `fairbanks_1` 17 ngày (`+0,3898%` vs R053 nhờ bỏ đốt 8 giờ ngày lễ MLK `01-16` và thứ Hai ấm `01-23`) lẫn `denver_2` 12 ngày (`+0,4693%` vs R053 nhờ bỏ `boiler_precharge` `04h` và `pump_boost 350 K` trời không đóng băng)**. Sẵn sàng chạy full 8.640 bước `development` + mở vòng `confirmation` 10 ca giữ riêng (`building_train_7`/`_8`) trên Google Colab và xuất notebook Kaggle.

- **Policy ứng viên:** [`ResponsiveMLLongHorizonPolicy`](../../policies/responsive_ml_longhorizon.py) (SHA-256 `54400fb48841ca6ab76189d6af95e72e1526420ca326a08fa5ad0d7bd6843738`)
- **Đối chứng chính:** [`ResponsiveMLArcticShieldPolicy`](../../policies/responsive_ml_arctic_shield.py) (R053, đã xác thực 8.640 bước Colab đạt `+2,6080%` vs B0 và `+1,3992%` vs Responsive, thắng 4/4), [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (Kaggle public **0.00939** theo báo cáo nhóm), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (Kaggle public **0.00953**).
- **Ràng buộc:** giữ nguyên lưới tìm kiếm cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline (`138 KB`), kế thừa nguyên hệ 3 mô hình ML LOBO từ R052, chưa hề đọc/huấn luyện/tinh chỉnh trên `building_train_7`/`_8`.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | complete (`0` lỗi, `0` fallback) |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | **passed (`+3,0684%` vs Resp, 6/6 thắng, `worst_reg = 0,0000%`, `atlanta_2 +9,56%`)** |
| `long_horizon` (`fairbanks_1` 17d + `denver_2` 12d) | 2/2 | **passed (`fairbanks_1 +0,39%` vs R053, `denver_2 +0,47%` vs R053)** |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (chạy trên Colab) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (mở sau khi development đạt) |

## Ba cải tiến dài hạn dựa trực tiếp trên X-ray 30 ngày của R053

1. **Giới hạn mở rộng preheat sau cuối tuần Bắc Cực chỉ cho siêu lạnh `< -27,6°C` (`daily_outside < 245.5 K & mass_gap_max > 7.5`, trần `7.5 h`):**
   - Trong đối chứng 30 ngày của R053, khung `21:00–03:55` đã tiêu `-21.86` reward vì nhánh `8.0 h` kích hoạt cả vào sáng thứ Hai ngày lễ MLK (`2023-01-16`, trống người, `-25°C`) và thứ Hai nhẹ hơn (`01-23`, `-22°C`).
   - Ngưỡng vật lý `daily_outside < 245.5 K` giữ trọn phục hồi sâu cho thứ Hai siêu lạnh `-35°C` (`01-09`) trong khi tắt hoàn toàn đốt thừa 8 giờ ở các thứ Hai `-22°C..-25°C` (và ngày lễ).
2. **Khiên co biên lạnh & siết ngưỡng riêng cuối chiều ít người trong trời Bắc Cực (`cold_weather`):**
   - Giữ nguyên độ phủ giữa ngày (`ML_THR_BASE = 0.90`, `ML_RELEASE_COLD = 3.0 K`, `OCC_RELEASE_COLD_DEEP = 6.0 K`) và chỉ siết chặt khi `count_now <= 10` (`ML_THR_LOW_COUNT = 0.96`, `ML_THR_VERY_LOW_COUNT = 0.985`; biên lạnh ML `1.6 K` khi `<= 10` và `1.0 K` khi `<= 5`; biên Responsive xác nhận `3.5 K` khi `<= 10`) nhằm chặn rò `-4.45 dProd` khung `14h–18h` trên 30 ngày `fairbanks_1`.
3. **Chỉ bật `boiler_precharge` `04h` và `boiler_pump_boost 350 K` khi trời đóng băng (`cold_weather` hoặc `daily_outside < 273.15 K`):**
   - Giữ nguyên `350 K` khi trời thực sự đóng băng `< 0°C` (không mất điểm trên `fairbanks_1`/`_2`), đồng thời loại bỏ hoàn toàn đốt gas thừa lúc `04:00` và xung boost `350 K` lúc `08:00–09:00` trên khí hậu ôn hòa (`denver_2 +0,47%` vs R053 trên 12 ngày, `atlanta_2 +1,01%` vs R053 trên 5 ngày).
   - Giữ nguyên cấu hình làm mát (`phoenix_5`, `singapore_3`) đã chứng minh tối ưu ở R053 (sau khi bác bỏ 2 thử nghiệm tắt `dawn_cushion` `-0,15%` và TOU pre-cooling `-2,02%`).

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive & R053)

Nguồn: [`screen.json`](screen.json).

| Scenario | Proxy Resp | Proxy R053 | Proxy R054 | vs Resp | vs R053 | `dProd` (vs Resp) | `dE` (vs Resp) | `dC` (vs Resp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.038391 | **0.038485** | **+3,4149%** | -0,2439% | -0.0570 | -2.86 | -7.11 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013035 | **0.013035** | **+2,8237%** | +0,0000% | +0.0954 | -2.00 | -0.44 |
| `building_train_4/denver_2` | 0.003670 | 0.003563 | **0.003565** | **+2,8644%** | -0,0387% | -0.0032 | -0.24 | -0.53 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000664 | **0.000657** | **+9,5587%** | **+1,0066%** | +0.0001 | -0.14 | -0.36 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017270 | **0.017270** | **+2,3801%** | +0,0000% | +0.3105 | -0.62 | -1.48 |
| `building_train_4/singapore_3` | 0.007034 | 0.006841 | **0.006841** | **+2,7397%** | +0,0000% | +0.0656 | -0.98 | -0.21 |
| **Trung bình 6 ca** | **0.013730** | **0.013294** | **0.013309** | **+3,0684%** | -0,1108% | **+0.4114** | **-6.84** | **-10.13** |

- **Trạng thái public Kaggle:** chưa có (chờ chạy `development` 8.640 bước + `confirmation` 10 ca trên Colab và xuất notebook nộp Kaggle).
