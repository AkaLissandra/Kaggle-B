# Bàn giao Kaggle-B

Mục tiêu của nhóm là top 100. Responsive Dispatch đạt **0.00939** trên Kaggle theo báo cáo của nhóm, với mốc top 100 **0.00912** do nhóm cung cấp. Notebook Responsive của thành viên đã nộp được lưu với tên `reference-r028-responsive-original-already-submitted.ipynb` để đối chứng.

- **Ứng viên mới có bằng chứng local tốt nhất hiện tại** là R032 Pressure Trim. So với Responsive, proxy giảm **0,0567%** và thắng bốn ca đủ tháng. Bản thử chưa có public score. [Báo cáo R032](rounds/round-032-responsive-pressure-trim/report.md) · [Notebook R032](rounds/round-032-responsive-pressure-trim/kaggle-b-r032-pressure-trim-experimental.ipynb)
- **Vòng mới nhất** là R037. Proxy giảm **1,6364%** so với B0 và tăng **0,2288%** so với Responsive trên bốn ca đủ tháng. R037 mang nhãn thử nghiệm. [Báo cáo R037](rounds/round-037-responsive-vacancy-pressure/report.md) · [Notebook R037](rounds/round-037-responsive-vacancy-pressure/kaggle-b-r037-vacancy-pressure-experimental.ipynb)
- **Hai hướng lai vật lý và ML** là hồi quy tải nhiệt R024 và hiệu chỉnh bù trễ cảm biến R033. R033 giảm MAE 40,12% ở Fairbanks-1, còn proxy sàng lọc trung bình kém Responsive 0,1543%. Đọc báo cáo trên nhánh tương ứng.
- **Các ràng buộc nghiên cứu** gồm giữ lưới 680 điểm, so với B0 và Responsive gốc, dùng cặp đủ 8.640 bước cho quyết định và đặt tên notebook theo số vòng. [Hướng dẫn làm việc](../AGENTS.md) · [Quy trình nghiên cứu](protocol.md)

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

Tài khoản tiếp tục công việc có thể checkout nhánh `exp/037-responsive-vacancy-pressure` để đọc hồ sơ mới nhất. Mã và kết quả của từng hướng độc lập nằm ở các nhánh trên.
