# Bàn giao Kaggle-B

Mục tiêu của nhóm là top 100. Responsive Dispatch đạt **0.00939** trên Kaggle theo báo cáo của nhóm, với mốc top 100 **0.00912** do nhóm cung cấp. Notebook Responsive của thành viên đã nộp được lưu với tên `reference-r028-responsive-original-already-submitted.ipynb` để đối chứng.

- **Ứng viên mới có bằng chứng đủ 8.640 bước tốt nhất hiện tại** là R032 Pressure Trim. So với Responsive, proxy giảm **0,0567%** và thắng bốn ca đủ tháng. Bản thử chưa có public score. [Báo cáo R032](rounds/round-032-responsive-pressure-trim/report.md) · [Notebook R032](rounds/round-032-responsive-pressure-trim/kaggle-b-r032-pressure-trim-experimental.ipynb)
- **Vòng mới nhất & bứt phá mạnh nhất nhánh ML + vật lý (sẵn sàng chạy development 8.640 bước trên Colab)** là **R052 (`exp/052-ml-graph-denoised`)**. Hệ 3 mô hình ML nhân quả thuần NumPy (`Thermal Denoiser -64%..-72%` held-out MAE + GBDT 2 tầng `eligible-only` + đồ thị mặt bằng `zone_map`, giảm 40% FP trên LOBO lồng nhau 8 ca on-policy) kết hợp bộ điều khiển `lead_scale` sáng kinh tế p95 (`< 285 K`) và đệm làm mát rạng sáng ít người. Smoke 6/6 đạt (0 lỗi, 0 fallback), 22/22 unit test OK. Sàng lọc vòng kín 6 ca 1.440 bước giảm proxy **+2,9208%** so với Responsive gốc (`0.013730 -> 0.013329`, thắng **6/6 ca**, thoái lui `0,0000%`) và vượt R051 **+1,0055%** (5 thắng, 1 hòa, 0 thua, `0` mâu thuẫn ML). Chưa có kết quả 8.640 bước và chưa có public score. [Báo cáo R052](rounds/round-052-ml-graph-denoised/report.md)
- **Vòng tiền nhiệm R051 (`exp/051-ml-twostage-occupancy`)**: LOBO ban ngày precision **99,83%**, near-band FP **0,199%**, `Stage-2 FP = 0`, sàng lọc 6 ca 1.440 bước **+1,9347%** so với Responsive gốc (thắng 6/6, vượt R040 `+0,2444%`). [Báo cáo R051](rounds/round-051-ml-twostage-occupancy/report.md)
- **Vòng tiền nhiệm R040 (`exp/040-ml-hybrid-dispatch`)**: LOBO 4 tòa precision **99,83%**, near-band FP **0,20%**, sàng lọc 6 ca 1.440 bước **+1,6944%** so với Responsive gốc (thắng 6/6). [Báo cáo R040](rounds/round-040-ml-hybrid-dispatch/report.md)
- **Vòng đối chứng ML thuần** là **R039 (`exp/039-ml-occupancy-attribution`)**: LOBO `@0.95` precision 99,65%, sàng lọc 4 ca 1.440 bước **+1,1435%** so với Responsive.
- **Hai hướng lai vật lý và ML trước đó** là hồi quy tải nhiệt R024 và hiệu chỉnh bù trễ cảm biến R033. R033 giảm MAE 40,12% ở Fairbanks-1, còn proxy sàng lọc trung bình kém Responsive 0,1543%. Đọc báo cáo trên nhánh tương ứng.
- **Các ràng buộc nghiên cứu** gồm giữ lưới 680 điểm, so với B0 và Responsive gốc, dùng cặp đủ 8.640 bước cho quyết định, không đụng `building_train_7`/`_8` trước confirmation, và đặt tên notebook theo số vòng. [Hướng dẫn làm việc](../AGENTS.md) · [Quy trình nghiên cứu](protocol.md)

## Nhánh nghiên cứu

| Nhánh Git | Nội dung |
| --- | --- |
| `exp/qualify-early-heating` | Vòng 019–022 và notebook sưởi sớm |
| `exp/023-climate-aware` | Biên tiện nghi theo khí hậu |
| `exp/024-residual-ridge` | Dự báo tải nhiệt bằng Ridge |
| `exp/025-horizon-dispatch` | Dispatch dự báo ba bước |
| `exp/026-tariff-dispatch` | Trọng số giá điện |
| `exp/027-climate-ensemble` | Ghép chiến lược khí hậu |
| `exp/028-responsive-climate` | Phân tích Responsive và bản ghép theo khí hậu |
| `exp/029-responsive-cooling-guard` | Biên dự phòng làm mát |
| `exp/030-responsive-ahu-warmup` | Hồi nhiệt theo từng AHU |
| `exp/031-responsive-pressure-reset` | Xếp hạng dispatch theo áp suất đã hạ |
| `exp/032-responsive-pressure-trim` | Hạ áp sau dispatch, giữ lưu lượng |
| `exp/033-responsive-adaptive-observer` | Hồi quy Ridge online để bù trễ cảm biến |
| `exp/034-responsive-measured-actuation` | Dùng cảm biến tái dựng lượng nhiệt cấp |
| `exp/035-responsive-coast-control` | Tích nhiệt để nghỉ quạt bước sau |
| `exp/036-responsive-partial-departures` | Gán một phần lượt rời đi qua tín hiệu nhiệt |
| `exp/037-responsive-vacancy-pressure` | Ghép phát hiện vùng trống và hạ áp |
| `exp/038-deadband-pulse-coast` | Deadband pulse-coast (đóng `inconclusive` ở sàng lọc: `+0,2049%`, Denver `-0,553%`) |
| `exp/039-ml-occupancy-attribution` | GBDT 2-bước gán rời đi + giải phóng dải kép + R032 (`+1,1435%` 4/4 ca sàng lọc) |
| `exp/040-ml-hybrid-dispatch` | GBDT có chặn vật lý + nạp/xả boiler + lead time toàn cục + R032 (`+1,6944%` 6/6 ca sàng lọc) |
| `exp/051-ml-twostage-occupancy` | GBDT 2 tầng (2-step + 3-step ban ngày, 0 FP thêm) + warm-start Ngày 1 + nhả 6 K riêng Responsive + hoãn sưởi vùng ấm (`+1,9347%` 6/6 ca vs Resp, `+0,2444%` vs R040) |
| `exp/052-ml-graph-denoised` | Hệ 3 mô hình ML (Thermal Denoiser `-64%..-72%` MAE + `zone_map` + `eligible-only` 2 tầng, giảm 40% FP) + `lead_scale` p95 (`< 285 K`) + đệm rạng sáng (`+2,9208%` 6/6 ca vs Resp, `+1,0055%` vs R051, chờ development 8.640 bước trên Colab) |

Tài khoản hoặc trợ lý tiếp tục nhánh ML + vật lý nên checkout `exp/052-ml-graph-denoised` ([Báo cáo R052](rounds/round-052-ml-graph-denoised/report.md)) và chạy `development` đủ 8.640 bước trên Google Colab CPU High-RAM (`--workers 8`).


