# Bàn giao Kaggle-B

Mục tiêu của nhóm là top 100. Responsive Dispatch đạt **0.00939** trên Kaggle theo báo cáo của nhóm, với mốc top 100 **0.00912** do nhóm cung cấp. Notebook Responsive của thành viên đã nộp được lưu với tên `reference-r028-responsive-original-already-submitted.ipynb` để đối chứng.

- **Ứng viên mới có bằng chứng đủ 8.640 bước tốt nhất hiện tại** là R032 Pressure Trim. So với Responsive, proxy giảm **0,0567%** và thắng bốn ca đủ tháng. Bản thử chưa có public score. [Báo cáo R032](rounds/round-032-responsive-pressure-trim/report.md) · [Notebook R032](rounds/round-032-responsive-pressure-trim/kaggle-b-r032-pressure-trim-experimental.ipynb)
- **Vòng mới nhất & triển vọng nhất nhánh ML + vật lý (sẵn sàng chạy development 8.640 bước trên Colab)** là **R051 (`exp/051-ml-twostage-occupancy`)**. LOBO ban ngày (`hour < 19`) trên 4 tòa development đạt precision **99,83%**, near-band FP **0,199% (1/502)**, **0 FP thêm ở Tầng 2 trên mọi bậc đếm**. Smoke 6/6 đạt (0 lỗi, 0 fallback). Sàng lọc vòng kín 6 ca 1.440 bước giảm proxy **+1,9347%** so với Responsive gốc (thắng **6/6 ca**, thoái lui tối đa **0,0000%**) và vượt R040 **+0,2444%** (5 thắng, 1 hòa, 0 thua, `0` mâu thuẫn ML). Chưa có kết quả 8.640 bước và chưa có public score. [Báo cáo R051](rounds/round-051-ml-twostage-occupancy/report.md)
- **Vòng tiền nhiệm R040 (`exp/040-ml-hybrid-dispatch`)**: LOBO 4 tòa development đạt precision **99,83%**, near-band FP **0,20% (1/501)**, recall **91,74%**. Smoke 6/6 đạt. Sàng lọc 6 ca 1.440 bước giảm proxy **+1,6944%** so với Responsive gốc, thắng **6/6 ca**, thoái lui `0,0000%` (chờ chạy development 8.640 bước). [Báo cáo R040](rounds/round-040-ml-hybrid-dispatch/report.md)
- **Vòng đối chứng ML thuần** là **R039 (`exp/039-ml-occupancy-attribution`)**: LOBO `@0.95` precision 99,65%, near-band FP 0,41% (2/489), sàng lọc 4 ca 1.440 bước **+1,1435%** so với Responsive, thắng 4/4 ca (chờ chạy development đủ tháng).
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
| `exp/040-ml-hybrid-dispatch` | GBDT có chặn vật lý + nạp/xả boiler + lead time toàn cục + R032 (`+1,6944%` 6/6 ca sàng lọc, chờ development 8.640 bước) |
| `exp/051-ml-twostage-occupancy` | GBDT 2 tầng (2-step + 3-step ban ngày, 0 FP thêm) + warm-start Ngày 1 + nhả 6 K riêng Responsive + hoãn sưởi vùng ấm (`+1,9347%` 6/6 ca vs Resp, `+0,2444%` vs R040, chờ development 8.640 bước trên Colab) |

Tài khoản hoặc trợ lý tiếp tục nhánh ML + vật lý nên checkout `exp/051-ml-twostage-occupancy` ([Báo cáo R051](rounds/round-051-ml-twostage-occupancy/report.md)) và chạy `development` đủ 8.640 bước cho `round-051-ml-twostage-occupancy` trên Google Colab CPU High-RAM (`--workers 8`). Nhánh `exp/040-ml-hybrid-dispatch` giữ nguyên bản tiền nhiệm để đối chiếu song song.

