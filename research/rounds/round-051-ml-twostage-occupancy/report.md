# Vòng round-051-ml-twostage-occupancy

Trạng thái hiện tại: **đã qua kiểm định LOBO ban ngày (`hour < 19`) giữ riêng tòa nhà (`precision 99,83%`, `near-band FP 0,199%`, `Stage-2 extra FP = 0` ở mọi ngưỡng), qua smoke 6/6 (0 lỗi, 0 fallback), và vượt cổng sàng lọc vòng kín 6 ca 1.440 bước (`+1,9347%` so với Responsive gốc, thắng 6/6, thoái lui tối đa `0,0000%`; đồng thời vượt R040 `+0,2444%` với 5 thắng, 1 hòa, 0 thua và `0` mâu thuẫn ML trên cả 6 ca)**. Giai đoạn `development` đủ 8.640 bước (12 job: B0, Responsive gốc và `ml-twostage` trên 4 ca) ở trạng thái `planned`, sẵn sàng chạy trên Google Colab CPU High-RAM (`--workers 8`, ~15–20 phút) và xuất notebook Kaggle.

- **Policy ứng viên:** [`ResponsiveMLTwoStagePolicy`](../../policies/responsive_ml_twostage.py) (SHA-256 `a21a1f4e81272eaf2170afa1030334ba817a99edd4eb3c0fdd1f2be49fb0b083`)
- **Đối chứng chính:** [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (SHA-256 `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`, Kaggle public **0.00939** theo báo cáo nhóm), [`ResponsiveMLHybridPolicy`](../../policies/responsive_ml_hybrid.py) (R040, SHA-256 `7f8a96c75c6c91260e77e866fb55743c92c67cb68af44d21859a395800895ebc`), và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (SHA-256 `43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b`, Kaggle public **0.00953**).
- **Ràng buộc:** giữ nguyên lưới tìm kiếm cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, thuần NumPy tự chứa offline, không đọc/huấn luyện/tinh chỉnh trên `building_train_7`/`_8` trước confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `lobo_audit` (4 tòa development giữ riêng, `hour < 19`) | 6/6 | passed (`Prec 99,83%`, `Stage-2 FP = 0`) |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | complete (`0` lỗi, `0` fallback) |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | passed (`+1,9347%` vs Resp, `+0,2444%` vs R040) |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (sẵn sàng chạy trên Colab) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (chưa mở) |

## 4 nâng cấp sạch trên nền R040

Sinh tự chứa từ `responsive_dispatch.py` qua [`train_gbdt_twostage.py`](../../training/ml-occupancy/train_gbdt_twostage.py) và [`build_r051_policy.py`](../../training/ml-occupancy/build_r051_policy.py), kế thừa toàn bộ ngăn xếp vật lý R040 (nạp trước bồn boiler khi AHU tắt, tăng `350 K` theo áp bơm `< 16:30`, xả bồn `310 K` từ `17:30`, hạ `310 K` trời ôn hòa, lead time thích nghi toàn cục + hoãn theo từng AHU, đệm làm mát rạng sáng `> 296 K`, cắt `18:55`, hạ áp quạt R032) và bổ sung 4 nâng cấp không mâu thuẫn:

1. **Khởi động nhanh chữ ký người (Day-1 multi-event `sig` warm-start):** khi `len(self.samples) < 12` và có sự kiện `2 <= mv <= 4` trên tòa `>= 8` vùng với nhiễu nền sạch (`sp_c < 0.20`, `0.70 < v < 1.50`, `v > 7.0 * sp_c`, `v > 2.8 * max(cut_c, 0)`), nạp ngay mẫu vào `self.samples`. Mở khóa gán lượt rời đi ngay từ Ngày 1 trên cả 4 tòa (đặc biệt tòa 85 vùng `building_train_2` và ngày làm việc đầu tiên ở `phoenix_5`, `denver_2`, `singapore_3`).
2. **Mô hình ML gán lượt rời đi nhân quả 2 tầng (huấn luyện ban ngày `hour < 19`, `min_samples_leaf = 15`, thuần NumPy nhúng trực tiếp):**
   - **Tầng 1 (`t0+1`, 60 cây độ sâu 3, 25 đặc trưng):** trùng khớp hiệu chuẩn R040 (`thr = 0.88 / 0.94 / 0.975`, `0.55 <= persist2 <= 1.65`, `znp <= 0.65`, `spread0 <= 0.40`, sai lệch xuất `1.86e-7`).
   - **Tầng 2 (`t0+2`, 80 cây độ sâu 3, 38 đặc trưng):** chỉ chạy trên số slot còn dư sau Tầng 1 (`leftover = moved - credited_s1 > 0`) cho các vùng chưa gán, với chặn vật lý chặt (`thr3 = 0.94 / 0.95 / 0.98`, `0.55 <= persist3 <= 1.65`, `znp <= 0.65`, `spread0 <= 0.40`, sai lệch xuất `1.62e-7`).
   - Bảo toàn tổng số người và thu hồi tức thì nếu phát sinh mâu thuẫn (`0` mâu thuẫn trên cả 6 ca sàng lọc).
3. **Nới sâu biên lạnh riêng cho vùng Responsive xác nhận 0-FP:** nâng `OCC_RELEASE_COLD = 6.0 K` (`288 K`) chỉ cho tập `self.released` của Responsive gốc (độ chính xác ~100%), trong khi giữ nguyên `ML_RELEASE_COLD = 3.0 K` (`291 K`) an toàn cho tập `ml_gone`.
4. **Hoãn sưởi sáng bảo thủ cho vùng ấm (`WARM_DEFER_RATE = 0.22 K/step`):** trong cửa sổ tiền sưởi sáng khi còn hơn 40 phút (`steps_left > 8.0`), chỉ hoãn các vùng ấm có `0.05 < gap_z < 0.22 * (steps_left - 6.0)` và `estimate < comfort_high - 0.1` về `idle_low`; không bao giờ bật vùng lạnh sớm hơn R040, chỉ giảm gas/carbon lãng phí ở vùng nội bộ đã ấm.

## Kiểm định LOBO ban ngày (`hour < 19`) giữ riêng tòa nhà

Nguồn: [`lobo-audit.json`](lobo-audit.json) (5.763 dòng, 2.085 dương trên 4 tòa development `building_train_1`, `_2`, `_4`, `_5`; không chứa `building_train_7`/`_8`).

| Cấu hình ngưỡng (Stage-1 / Stage-2) | TP / dương chưa gán | Recall | Stage-2 (`+TP / +FP`) | FP tổng | Precision | Near-band FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_only_0.88` (R040) | 589 / 642 | 91,74% | `+0 / 0` | 1 | 99,83% | 1 / 501 (0,200%) |
| `twostage_0.88_0.94` (mặc định) | **590 / 642** | **91,90%** | **`+1 / 0`** | **1** | **99,83%** | **1 / 502 (0,199%)** |
| `twostage_0.94_0.95` (`count < 12`) | **580 / 642** | **90,34%** | **`+8 / 0`** | **1** | **99,83%** | **1 / 493 (0,203%)** |
| `twostage_0.975_0.98` (`count < 5`) | **563 / 642** | **87,69%** | **`+9 / 0`** | **1** | **99,82%** | **1 / 479 (0,209%)** |

Đạt trọn cả 3 cổng LOBO đã đăng ký (`precision >= 99,5%`, `near_band_fp_rate <= 0,30%`, `Stage-2 extra FP == 0`).

## Kết quả Smoke (288 bước, hợp đồng action 100%, 0 lỗi, 0 fallback)

- `building_train_1/atlanta_2`: B0 `-0.02422`, Responsive `-0.00327`, `ml-twostage` `-0.04262` (`boiler_precharge_steps = 2`, `productivity_regret = 0.0`).
- `building_train_4/denver_2`: B0 `-0.94153`, Responsive `-0.64651` (`prod = -0.00061`), `ml-twostage` `-0.67355` (`boiler_precharge_steps = 12`, `warm_zone_defer_steps = 7`, `productivity_regret = 0.0`).

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive gốc & R040)

Nguồn: [`screen.json`](screen.json), chạy qua [`run_screen.py`](run_screen.py). Lưu ý: `normalized_productivity_regret <= 0`, nên `dProd > 0` là tiện nghi tốt hơn; `dE < 0` và `dC < 0` là giảm năng lượng và phát thải.

| Scenario | Proxy Resp | Proxy R040 | Proxy R051 | vs Resp | vs R040 | `dProd` (vs Resp) | `dE` (vs Resp) | `dC` (vs Resp) | `mlCr (s2)` | `mlCon` | `fSig` | `wDef` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039311 | **0.039228** | **+1,5505%** | **+0,2106%** | -0.0361 | -1.24 | -3.32 | 98 (2) | 0 | 9 | 48 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013105 | **0.013041** | **+2,7808%** | **+0,4900%** | +0.0884 | -1.99 | -0.44 | 131 (1) | 0 | 8 | 0 |
| `building_train_4/denver_2` | 0.003670 | 0.003601 | **0.003580** | **+2,4352%** | **+0,5802%** | -0.0026 | -0.23 | -0.42 | 26 (0) | 0 | 10 | 7 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000664 | **0.000664** | **+8,6390%** | **+0,0000%** | +0.0001 | -0.13 | -0.32 | 5 (0) | 0 | 7 | 0 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017428 | **0.017424** | **+1,5081%** | **+0,0232%** | +0.4067 | -0.26 | -0.44 | 249 (0) | 0 | 9 | 960 |
| `building_train_4/singapore_3` | 0.007034 | 0.006876 | **0.006850** | **+2,6170%** | **+0,3785%** | +0.0484 | -0.97 | -0.21 | 50 (0) | 0 | 6 | 0 |
| **Trung bình 6 ca** | **0.013730** | **0.013497** | **0.013464** | **+1,9347%** | **+0,2444%** | — | — | — | — | **0** | — | — |

- Thắng **6/6 ca** so với Responsive gốc (`worst_reg = 0,0000%`), vượt ngưỡng sàng lọc đã đăng ký (`>= 1,8%`, thắng `6/6`, thoái lui `<= 0,1%`).
- Thắng **5/6 ca + 1 hòa (0 thua)** so với R040 với **`0` mâu thuẫn ML** trên cả 6 ca.
- **Trạng thái public Kaggle:** chưa có (cần chạy đủ 8.640 bước `development` và `confirmation` trên Colab trước khi kết luận chính thức).

## Các hướng đã thử nghiệm vòng kín và loại bỏ trong phiên R051

Để tránh lặp lại ở các vòng sau, các hướng sau đã được kiểm chứng vòng kín và loại bỏ dứt khoát:
- **Đồng bộ pulse-coast AHU (`k=2`)**: thoái lui `-10,6%` đến `-19,4%` so với R040 trên cả 4 khí hậu (Định lý biên nhiệt động: rời biên tiện nghi trong vùng có người luôn tốn năng lượng do tổn thất qua tường/sàn và giảm chênh nhiệt gió cấp làm tăng thuế 30% gió ngoài).
- **Sưởi sớm mục tiêu đầy đủ cho vùng giới hạn công suất**: cứu tiện nghi nhưng làm gas tăng mạnh (`-5,26%` Fairbanks-2, `-6,10%` Fairbanks-1).
- **Tinh chỉnh liên tục SAT sau dispatch**: xấu đi `-0,195%` ở Singapore-3 do tăng thuế gió ngoài.
- **Thu hẹp biên tiện nghi bằng ML dự báo dư nhiệt (Thermal Residual GBDT) hoặc trọng số theo số người**: dù GBDT dư nhiệt giảm MAE 1 bước `56,6%–63,6%` trong LOBO, việc siết biên đều gây lỗ tiện nghi trên cả 4 ca (`-0,083%` vs R040).
- **Gán chặn trên người đến buổi sáng (`arr_gbdt` / `cap1_zero_mask`)**: dù `0/68` FP trong LOBO offline, dịch chuyển nhiệt vòng kín vẫn gây FP ở `cap=2` (`-5,1%` Phoenix, `-7,4%` Fairbanks-2) và `3` lần thu hồi ở `denver_2`; bỏ hẳn cho điểm tốt hơn trên `singapore_3` (`+2,62%` vs `+2,51%`) và `denver_2` (`+2,44%` vs `+2,33%`).
- **Hoãn sưởi vùng ấm quá mạnh (`0.55 K/step`)**: gây lỗ tiện nghi lúc 06:00 (`-0.53` đến `-0.59 dProd`); hạ xuống `0.22 K/step` khi `steps_left > 8` giải quyết triệt để.
- **Xả bồn sớm 16:00 & nâng `ML_RELEASE_COLD = 6.0`**: làm xấu Fairbanks-1 `-0,111%`; chỉ nâng `OCC_RELEASE_COLD = 6.0` riêng cho tập Responsive 0-FP.

## Bước tiếp theo (chạy trên Google Colab CPU High-RAM `--workers 8`)

```bash
# 1. Chạy development đủ 8.640 bước (12 job, ~15–20 phút trên Colab CPU High-RAM)
python -m research_lab resume round-051-ml-twostage-occupancy development --workers 8 --budget-seconds 7200

# 2. So sánh chính thức với B0 (và đối chiếu Responsive)
python -m research_lab compare round-051-ml-twostage-occupancy development --candidate ml-twostage

# 3. Xuất notebook offline thử nghiệm nếu vượt B0
python -m research_lab export round-051-ml-twostage-occupancy --candidate ml-twostage --better-than-b0 \
  --output research/rounds/round-051-ml-twostage-occupancy/kaggle-b-r051-ml-twostage-occupancy-experimental.ipynb

# 4. Nếu vượt cổng mở confirmation (vượt B0 >= 2,2% VÀ vượt Responsive >= 1,2%, thoái lui <= 0,2%):
python -m research_lab resume round-051-ml-twostage-occupancy confirmation --candidate ml-twostage --workers 8 --budget-seconds 14400
python -m research_lab compare round-051-ml-twostage-occupancy confirmation --candidate ml-twostage
python -m research_lab decide round-051-ml-twostage-occupancy --candidate ml-twostage
```
