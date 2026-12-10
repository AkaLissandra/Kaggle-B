# Vòng round-040-ml-hybrid-dispatch

Trạng thái hiện tại: **đã qua kiểm định LOBO giữ riêng tòa nhà (`precision 99,83%`, `near-band FP 0,20%`, `recall 91,7%`), qua smoke 6/6, và vượt cổng sàng lọc vòng kín 6 ca 1.440 bước (`+1,6944%` so với Responsive gốc, thắng 6/6, thoái lui tối đa `0,0000%`)**. Giai đoạn `development` đủ 8.640 bước (12 job: B0, Responsive gốc và `ml-hybrid` trên 4 ca) đã tạm dừng theo yêu cầu bàn giao và giữ nguyên ở trạng thái `planned`, sẵn sàng chạy tiếp trên máy local hoặc Colab/cloud.

- **Policy ứng viên:** [`ResponsiveMLHybridPolicy`](../../policies/responsive_ml_hybrid.py) (SHA-256 `7f8a96c75c6c91260e77e866fb55743c92c67cb68af44d21859a395800895ebc`)
- **Đối chứng chính:** [`ResponsiveDispatchPolicy`](../../policies/responsive_dispatch.py) (SHA-256 `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`, Kaggle public **0.00939** theo báo cáo nhóm) và B0 [`HeatBalanceDispatchPolicy`](../../policies/b0.py) (SHA-256 `43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b`, Kaggle public **0.00953**)
- **Ràng buộc:** giữ nguyên lưới tìm kiếm cơ sở **680 điểm** (+ economizer), hoàn toàn nhân quả, không đụng `building_train_7`/`_8` trong huấn luyện hay sàng lọc.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| `lobo_audit` (4 tòa development giữ riêng) | 6/6 | passed |
| `smoke` (288 bước, 2 ca × 3 policy) | 6/6 | complete |
| `screen` (1.440 bước ghép cặp Responsive, 6 ca) | 6/6 | passed |
| `development` (8.640 bước, 4 ca × 3 policy) | 0/12 | planned (chờ chạy tiếp) |
| `confirmation` (8.640 bước, `building_train_7`/`_8`, 10 ca) | 0/10 | planned (chưa mở) |

## Cơ chế của `ResponsiveMLHybridPolicy`

Sinh tự chứa từ `responsive_dispatch.py` qua [`build_r040_policy.py`](../../training/ml-occupancy/build_r040_policy.py) và [`train_gbdt_guarded.py`](../../training/ml-occupancy/train_gbdt_guarded.py):

1. **GBDT 2-bước kiên định nhiệt có chặn vật lý (60 cây độ sâu 3, thuần NumPy nhúng trực tiếp, sai lệch xuất tối đa `1.86e-7`):**
   - Chặn vật lý trước suy luận: `0.55 <= persist2 <= 1.65`, `zone_noise_person <= 0.65`, `spread0 <= 0.40`, `peak >= 0.5 * nz`.
   - Ngưỡng theo rủi ro còn người: `0.88` (mặc định), `0.94` (`count < 12`), `0.975` (`count < 5`).
   - Bảo toàn tổng số người, thu hồi ngay nếu mâu thuẫn, nhả dải nhiệt hai biên (`comfort_low - 3 K`, `comfort_high + 10 K`), cắt cuối ngày `18:55`.
2. **Quản lý nhiệt bồn boiler chủ động:**
   - Nạp trước bồn khi AHU còn tắt trước rạng sáng (`350 K` khi `cold_weather`; `340/350 K` khi mát `daily_outside < 285 K` và `cold_gap > 1.5 K`).
   - Tăng boiler lên `350 K` khi áp bơm `> 3.5 bar` trước `16:30` để giảm công bơm.
   - Xả bồn về `310 K` từ `17:30` đến `18:55` nếu nước `> 318 K` và bơm `< 5 bar`.
   - Hạ boiler về `310 K` trong thời tiết ôn hòa (`daily_outside > 285 K` và bơm `< 0.8 bar`).
3. **Thời gian dẫn khởi động sáng thích nghi toàn cục + hoãn theo từng AHU:**
   - Khi lạnh: `k = 0.08`; khi không lạnh: tối thiểu `0.30 h`, `k = 0.06` (mát `< 285 K`) hoặc `0.03` (ấm), `steps_left = max(1, wait * 12 - 2)`, hoãn bật từng AHU chưa cần hồi nhiệt sớm.
4. **Đệm làm mát rạng sáng (`-0.15 K` lúc `05:45–06:20` khi `daily_outside > 296 K`)** và **hạ áp quạt sau chọn lệnh giữ lưu lượng đúng như R032**.

## Kiểm định LOBO giữ riêng tòa nhà (4 tòa development, không có `building_train_7`/`_8`)

Nguồn: [`lobo-audit.json`](lobo-audit.json) (5.763 dòng, 2.085 dương, huấn luyện và đánh giá leave-one-building-out trên `building_train_1`, `_2`, `_4`, `_5`).

| Ngưỡng | TP / dương chưa gán | Recall | FP | Precision | Near-band FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `@0.850` | 595 / 642 | 92,68% | 1 | 99,83% | 1 / 507 (0,20%) |
| `@0.880` (ngưỡng chính) | 589 / 642 | 91,74% | 1 | 99,83% | 1 / 501 (0,20%) |
| `@0.940` | 572 / 642 | 89,10% | 1 | 99,83% | 1 / 485 (0,21%) |
| `@0.975` | 554 / 642 | 86,29% | 1 | 99,82% | 1 / 470 (0,21%) |

Đạt cả 3 ngưỡng LOBO đã đăng ký (`precision >= 99%`, `near_band_fp_rate <= 0,5%`, `recall >= 85%`).

## Kết quả Smoke (288 bước, hợp đồng action đạt 100%, 0 lỗi)

- `building_train_1/atlanta_2`: B0 `-0.02422`, Responsive `-0.00327`, `ml-hybrid` `-0.04262` (`boiler_precharge_steps = 2`, `productivity_regret = 0.0`).
- `building_train_4/denver_2`: B0 `-0.94153`, Responsive `-0.64651` (`productivity_regret = -0.00061`), `ml-hybrid` `-0.67361` (`boiler_precharge_steps = 12`, `productivity_regret = 0.0`).
- Lưu ý: cửa sổ smoke 288 bước dừng đúng lúc kết thúc pha nạp trước boiler rạng sáng ngày cuối, nên chỉ ghi nhận chi phí nạp mà chưa thu lợi ích vào ca làm việc (được kiểm chứng trên cửa sổ 1.440 bước dưới đây).

## Kết quả sàng lọc vòng kín 6 ca (1.440 bước, ghép cặp Responsive gốc)

Nguồn: [`screen.json`](screen.json), chạy bằng [`run_screen.py`](run_screen.py). Lưu ý: `normalized_productivity_regret <= 0`, nên `dProd > 0` nghĩa là phạt tiện nghi giảm (tiện nghi tốt hơn); `dE < 0` và `dC < 0` nghĩa là năng lượng và phát thải giảm.

| Scenario | Proxy Responsive | Proxy `ml-hybrid` | Cải thiện | `dProd` | `dE` | `dC` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.039846 | 0.039311 | **+1,3427%** | -0.0235 | -1.16 | -2.77 |
| `building_train_1/phoenix_5` | 0.013414 | 0.013105 | **+2,3021%** | +0.0816 | -1.62 | -0.35 |
| `building_train_2/fairbanks_2` | 0.017691 | 0.017428 | **+1,4853%** | +0.4109 | -0.25 | -0.40 |
| `building_train_4/denver_2` | 0.003670 | 0.003601 | **+1,8659%** | -0.0022 | -0.17 | -0.32 |
| `building_train_4/singapore_3` | 0.007034 | 0.006876 | **+2,2471%** | +0.0473 | -0.82 | -0.18 |
| `building_train_1/atlanta_2` | 0.000727 | 0.000664 | **+8,6390%** | +0.0001 | -0.13 | -0.32 |
| **Trung bình 6 ca** | **0.013730** | **0.013497** | **+1,6944%** | — | — | — |

- Thắng **6/6 ca**, thoái lui tối đa **0,0000%**, vượt xa ngưỡng sàng lọc đã đăng ký (`>= 1,2%`, thắng `>= 5/6`, thoái lui `<= 0,15%`).
- **Trạng thái public Kaggle:** chưa có (chưa chạy development đủ tháng và chưa mở confirmation).

## Hướng tiếp tục (cho phiên tiếp theo / Colab / ChatGPT)

Rủi ro chính cần kiểm chứng: sàng lọc 1.440 bước chỉ đo 5 ngày đầu (R037 từng thắng 1.440 bước nhưng thoái lui ở 8.640 bước). Cần chạy đủ `development` (8.640 bước, 12 job) trước khi xuất notebook hoặc mở `confirmation`:

```bash
# 1. Chạy development đủ 8.640 bước (nên dùng Colab CPU High-RAM --workers 8, ~15–20 phút)
python -m research_lab resume round-040-ml-hybrid-dispatch development --workers 8 --budget-seconds 7200

# 2. So sánh với B0 và đối chiếu từng thành phần (tiện nghi, năng lượng, phát thải) với cả B0 và Responsive
python -m research_lab compare round-040-ml-hybrid-dispatch development --candidate ml-hybrid

# 3. Nếu vượt B0 trên đủ 4 ca development, xuất notebook offline thử nghiệm:
python -m research_lab export round-040-ml-hybrid-dispatch --candidate ml-hybrid --better-than-b0 \
  --output research/rounds/round-040-ml-hybrid-dispatch/kaggle-b-r040-ml-hybrid-dispatch-experimental.ipynb

# 4. Nếu vượt cổng (vượt B0 >= 2,0% VÀ vượt Responsive >= 0,8%, thoái lui từng ca <= 0,2% so với Responsive):
python -m research_lab resume round-040-ml-hybrid-dispatch confirmation --candidate ml-hybrid --workers 8 --budget-seconds 14400
python -m research_lab compare round-040-ml-hybrid-dispatch confirmation --candidate ml-hybrid
python -m research_lab decide round-040-ml-hybrid-dispatch --candidate ml-hybrid
```
