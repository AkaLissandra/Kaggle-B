# Vòng round-052-ml-graph-denoised

Trạng thái hiện tại: **đã vượt kiểm định LOBO lồng nhau 4 tòa trên 8 ca on-policy (`Thermal Denoiser MAE -64,2%` đến `-72,1%`, giảm FP gán phòng trống 40% từ `10 -> 6`, `Precision 99,25%`, `Stage-2 extra FP = 0`), qua smoke 6/6 (0 lỗi, 0 fallback), qua 22/22 unit test, và bứt phá vượt cổng sàng lọc vòng kín 6 ca 1.440 bước đạt `+2,9208%` so với Responsive gốc (thắng 6/6, thoái lui tối đa `0,0000%`, đồng thời vượt R051 `+1,0055%` với 5 thắng, 1 hòa, 0 thua và `0` mâu thuẫn ML trên cả 6 ca)**. Giai đoạn `development` đủ 8.640 bước (12 job) sẵn sàng chạy trên Google Colab CPU High-RAM (`--workers 8`, ~15–20 phút) để đối chiếu chính thức và xuất notebook Kaggle.

- **Policy ứng viên:** [`ResponsiveMLGraphDenoisedPolicy`](../../policies/responsive_ml_graph_denoised.py) (SHA-256 `3f3d4e0232a445b10716e8b33b199d6a7c91a7f11ddc479aeaf1f545d14aa8dc`)
- **Đối chứng chính:** [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (SHA-256 `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`, Kaggle public **0.00939** theo báo cáo nhóm), [`ResponsiveMLTwoStagePolicy`](../../policies/responsive_ml_twostage.py) (R051, SHA-256 `a21a1f4e81272eaf2170afa1030334ba817a99edd4eb3c0fdd1f2be49fb0b083`), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (SHA-256 `43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b`, Kaggle public **0.00953**).
- **Ràng buộc:** giữ nguyên lưới tìm kiếm cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline (`24,9 KB` nén `zlib_b64` cho cả 3 mô hình), không đọc/huấn luyện/tinh chỉnh trên `building_train_7`/`_8` trước confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `lobo_audit` (4 tòa development lồng nhau, 8 ca on-policy) | 8/8 | passed (`Thermal MAE -64%..-72%`, `FP -40%`, `Prec 99,25%`) |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | complete (`0` lỗi, `0` fallback) |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | passed (`+2,9208%` vs Resp, `+1,0055%` vs R051) |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (sẵn sàng chạy trên Colab) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (chưa mở) |

## Kiến trúc 3 mô hình ML nhân quả + Đồ thị mặt bằng + Điều khiển `lead_scale` kinh tế

Sinh tự chứa từ `responsive_dispatch.py` qua [`collect_r052_dataset.py`](../../training/ml-occupancy/collect_r052_dataset.py), [`train_r052_ml_stack.py`](../../training/ml-occupancy/train_r052_ml_stack.py) và [`build_r052_policy.py`](../../training/ml-occupancy/build_r052_policy.py), kế thừa toàn bộ nền vật lý đã xác thực của R051 và bổ sung 4 đột phá:

1. **Hệ 3 mô hình ML nhân quả thuần NumPy + Đồ thị mặt bằng (`meta["zone_map"]`):**
   - **Mô hình 1 — GBDT khử nhiễu dư nhiệt nhân quả (50 cây độ sâu 3, 15 đặc trưng gồm chênh nhiệt tường liền kề `nbr_tdiff` và tỷ lệ tường ngoài `ext_frac`, sai lệch xuất `7.07e-7`):** học trên các bước có người không đổi sĩ số để khử sai số hệ thống của mô hình nhiệt tuyến tính, giảm held-out LOBO MAE tới **64,2%–72,1%** trên 4 tòa giữ riêng.
   - **Mô hình 2 & 3 — GBDT gán rời đi 2 tầng có mặt nạ vùng còn người (`eligible-only`) + đặc trưng đồ thị mặt bằng + tín hiệu đã khử nhiễu:** Tầng 1 (80 cây, 43 đặc trưng, ngưỡng `0.90 / 0.94 / 0.975`, sai lệch xuất `1.10e-7`) và Tầng 2 (100 cây, 61 đặc trưng, ngưỡng `0.94 / 0.95 / 0.98`, sai lệch xuất `6.06e-8`), huấn luyện trên 8 ca on-policy thuộc cả 4 tòa development (`building_train_1, _2, _4, _5`). Loại hoàn toàn các phòng đã giải phóng ra khỏi xếp hạng `top_moved`, `cut`, `spread0_el`, giúp giảm 40% FP và tăng recall trên cả `fairbanks_1`, `phoenix_5`, `fairbanks_2`, `singapore_3`.
2. **Bộ điều khiển `lead_scale` sáng kinh tế theo phân vị p95 (chỉ kích hoạt cho ngày sưởi/mát `< 285 K`):**
   - Khắc phục nhược điểm của Responsive gốc (`max_late > 0.25 K -> *1.30x`), vốn chỉ cần 1 phòng góc hụt `0.26 K` lúc 06:00 là kéo cả tòa nhà 39–85 phòng bật sưởi sớm thêm 30% trong trời `-25°C` (đốt gas/carbon gấp 4–100× phạt tiện nghi tránh được).
   - Thay bằng vùng chết p95 có biên giới hạn `[0.60, 1.80]` (`[0.50, 1.80]` trời mát): chỉ tăng nhẹ `×1.12` khi `p95_late > 0.60 K` hoặc `max_late > 1.8 K`; giảm `×0.88` khi `p95_late < 0.30 K & max_late < 0.50 K`; giữ nguyên `lead_scale` gốc của Responsive trên ngày nóng `>= 285 K`.
3. **Mở rộng khởi động nhanh chữ ký `sig` cho tòa lớn (`nz >= 60`):** giữ `2 <= mv <= 4` cho tòa vừa/nhỏ (`nz < 60`) và mở rộng lên `2 <= mv <= 8` cho tòa lớn (`nz >= 60`, như `building_train_2` 85 vùng) mà vẫn giữ nguyên `OCC_MIN_SAMPLES = 8` sạch.
4. **Mở rộng đệm làm mát rạng sáng khi ít người (`> 296 K`):** giữ `-0.15 K` trong 20 phút đầu và bổ sung `-0.12 K` khi `06:20–07:15` với `0 < count < 0.25 * nz`.

## Kiểm định LOBO lồng nhau 4 tòa (8 ca on-policy, không có `building_train_7`/`_8`)

Nguồn: [`lobo-audit.json`](lobo-audit.json) (`8` ca trên `building_train_1`, `_2`, `_4`, `_5`; `929` lượt rời đi dương ban ngày chưa được Responsive gán).

- **GBDT khử nhiễu dư nhiệt (held-out LOBO MAE):**
  - `building_train_1`: `0.00676 -> 0.00242` (**-64,2%**)
  - `building_train_2`: `0.00648 -> 0.00181` (**-72,1%**)
  - `building_train_4`: `0.00455 -> 0.00145` (**-68,1%**)
  - `building_train_5`: `0.00375 -> 0.00129` (**-65,6%**)
- **So sánh gán rời đi trực tiếp trên cùng 929 lượt rời đi dương chưa gán:**
  - `r051_raw25_0.88`: `TP = 789 / 929 (84,93%)`, `FP = 10`, `Precision = 98,75%`, `near-band FP = 7 / 394 (1,777%)`.
  - **`r052_0.88_0.94_rawg`**: **`TP = 792 / 929 (85,25%, Stage-2 +2 / 0 FP)`**, **`FP = 6` (-40%)**, **`Precision = 99,25%`**, **`near-band FP = 5 / 399 (1,253%, -30%)`** (`fairbanks_1` tăng `92 -> 100` TP, giảm FP `3 -> 2`; `phoenix_5` tăng `134 -> 136` TP với `0` FP; `fairbanks_2` giảm FP `7 -> 4`).

## Kết quả Smoke (288 bước, hợp đồng action 100%, 0 lỗi, 0 fallback)

- `building_train_1/atlanta_2`: B0 `-0.02422`, Responsive `-0.00327`, `ml-graph-denoised` `-0.04262` (`prod = 0.0`, `fallbacks = 0`).
- `building_train_4/denver_2`: B0 `-0.94153`, Responsive `-0.64651` (`prod = -0.00061`), `ml-graph-denoised` `-0.67355` (`prod = 0.0`, `fallbacks = 0`).

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive gốc & R051)

Nguồn: [`screen.json`](screen.json), chạy qua [`run_screen.py`](run_screen.py). Lưu ý: `dProd > 0` là tiện nghi tốt hơn; `dE < 0` và `dC < 0` là giảm năng lượng và phát thải.

| Scenario | Proxy Resp | Proxy R051 | Proxy R052 | vs Resp | vs R051 | `dProd` (vs Resp) | `dE` (vs Resp) | `dC` (vs Resp) | `mlCr (s2)` | `mlCon` | `leadSc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039228 | **0.038666** | **+2,9618%** | **+1,4335%** | -1.5791 | -3.68 | -9.56 | 116 (1) | 0 | 0.83 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013041 | **0.013035** | **+2,8237%** | **+0,0441%** | +0.0954 | -2.00 | -0.44 | 139 (2) | 0 | 1.15 |
| `building_train_4/denver_2` | 0.003670 | 0.003580 | **0.003563** | **+2,9019%** | **+0,4784%** | -0.0031 | -0.26 | -0.52 | 26 (0) | 0 | 0.60 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000664 | **0.000664** | **+8,6390%** | **+0,0000%** | +0.0001 | -0.13 | -0.32 | 5 (0) | 0 | 0.78 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017424 | **0.017205** | **+2,7432%** | **+1,2540%** | +0.3054 | -0.75 | -1.83 | 300 (3) | 0 | 1.06 |
| `building_train_4/singapore_3` | 0.007034 | 0.006850 | **0.006841** | **+2,7397%** | **+0,1259%** | +0.0656 | -0.98 | -0.21 | 54 (0) | 0 | 0.85 |
| **Trung bình 6 ca** | **0.013730** | **0.013464** | **0.013329** | **+2,9208%** | **+1,0055%** | — | — | — | — | **0** | — |

- Thắng **6/6 ca** so với Responsive gốc (`worst_reg = 0,0000%`), mọi khí hậu đều cải thiện **+2,74% đến +8,64%**, vượt xa cổng sàng lọc (`>= 2,5%`, `6/6`).
- Thắng **5/6 ca + 1 hòa (0 thua)** so với R051 với **`0` mâu thuẫn ML** trên cả 6 ca.
- **Lưu ý rủi ro cần kiểm chứng ở 8.640 bước:** trên `fairbanks_1`, bộ điều khiển `lead_scale` p95 đánh đổi `-1.58` phạt tiện nghi để tiết kiệm `-3.68` năng lượng và `-9.56` carbon (lãi ròng `+1,43%` trên 5 ngày). Cần xác nhận độ ổn định của điểm cân bằng `lead_scale` (sàn `0.60`) trên đủ **8.640 bước (30 ngày)** của `development` và 10 ca `confirmation` (`building_train_7`/`_8`) trên Colab trước khi kết luận chính thức.
- **Trạng thái public Kaggle:** chưa có.
