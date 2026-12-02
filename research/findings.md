# Sổ kết quả nghiên cứu

## Vòng 0 · tái lập B0

Policy `HeatBalanceDispatchPolicy` đã được trích nguyên từ notebook mẫu. SHA-256 của policy, notebook và starter kit nằm trong [baseline.json](baseline.json). Mốc public 0.00953 do nhóm cung cấp và đang chờ submission ref để đối chiếu.

Hai smoke test đã chạy trên tòa nhà 4 AHU/39 zone và 6 AHU/54 zone. Mỗi ca kiểm tra đủ 288 action theo contract. Pilot dài đi qua giờ đổi mùa ở Atlanta đã phát hiện lỗi gom nhóm giờ trong chẩn đoán local. Runner hiện dùng giờ mô phỏng trực tiếp với timestamp không mang timezone và chỉ chuyển timezone nếu timestamp mang timezone. Simulator, reward và policy giữ nguyên.

Runner và evaluator gốc đều chạy đủ 8.640 bước cho `building_train_1/atlanta_2` và cho cùng reward tổng `-23.301986511341966`, tương ứng local proxy `0.0026969891795534683` trên một scenario. Runner kiểm tra đủ 8.640 action và mất 557,7 giây. Notebook đính kèm ghi `-23.3035542901016` ở 8.641 bước cho practice case. Cờ terminal vẫn tắt sau bước 8.640 của runner. Mã local kiểm tra terminal trước khi tăng bộ đếm, phù hợp với chênh lệch số bước. Cần gateway và cùng phiên bản dữ liệu để đối chiếu trực tiếp trên Kaggle. [Kết quả kiểm chứng](rounds/round-000/validation.json) · [Nguồn](sources.md)

Ở Atlanta, comfort chiếm khoảng 0,1% độ lớn reward tổng của B0 sau khi áp trọng số chính thức. Telemetry của bốn AHU ghi 212 lần đổi trạng thái, trong đó 21 lần xảy ra trong vòng 15 phút kể từ lần đổi trước của cùng AHU. Cần đo theo tải và khí hậu để kiểm tra liệu hysteresis ở AHU có giảm chi phí mà vẫn giữ comfort. [Chẩn đoán](rounds/round-000/validation.json)

Đợt đầu của tập 30 scenario lưu **3/30** episode đầy đủ, cùng trên `building_train_1`. Cả ba local proxy được đối chiếu riêng với scorer gốc.

| Scenario | Local proxy | Reward tổng | Thời gian (giây) |
| --- | ---: | ---: | ---: |
| `building_train_1/atlanta_2` | 0.002696989 | -23.301986511 | 557,7 |
| `building_train_1/denver_7` | 0.001548033 | -13.375007781 | 507,9 |
| `building_train_1/fairbanks_1` | 0.042412085 | -366.440410794 | 507,6 |

Ở Fairbanks, 88% comfort regret tập trung từ 06:00 đến 08:59 giờ mô phỏng. Energy và carbon đóng góp khoảng 98,3% độ lớn reward. Ưu tiên kiểm tra liệu điều chỉnh khởi động sưởi theo tốc độ hồi nhiệt có giảm chi phí và giữ comfort đầu giờ trên nhiều scenario lạnh. Số đo hiện có chỉ bao phủ một topology, vì vậy cần xác nhận tín hiệu trên các building development khác. [Kết quả từng scenario](rounds/round-000/results/full/control)

Đợt đầu dùng hai worker với khoảng 4 GB RAM trống. Khi còn thiếu 27 scenario, runner đã từ chối tính điểm `full`, tái sử dụng kết quả pilot trong `full` và resume riêng `pilot` với 0 lần chạy mới. [Manifest và số liệu kiểm tra](rounds/round-000/manifest.json)

Đã xuất notebook B0 offline và đối chiếu hash, competition ID và gateway entry point theo notebook mẫu. Gateway chính thức, runtime của bản export và output cần nộp vẫn cần kiểm tra trên Kaggle. Lần mở Codex CLI mới trên máy này bị chặn tại `Could not find home directory`. Đã kiểm tra luồng kỹ thuật `plan → compare → decide` trong test cô lập. [Kết quả kiểm chứng](rounds/round-000/validation.json)

### Kết quả đầy đủ ngày 02/12/2026

Vòng 0 đã đóng với quyết định `baseline_measured`. B0 đạt local proxy **0.006686080491041967** trên **30/30 scenario** thuộc sáu tòa nhà và năm trạm thời tiết. Mỗi ca có 8.640 bước và vượt kiểm tra action ở mọi bước. Scorer gốc đối chiếu đủ 30 ca và hiển thị **0.00669**. Đợt hoàn tất dùng bốn worker, tái sử dụng ba kết quả và chạy mới 27 ca trong 6.363,8 giây, không có job lỗi. [Báo cáo vòng 0](rounds/round-000/report.md) · [Quyết định](rounds/round-000/decision.json) · [Manifest](rounds/round-000/manifest.json)

Trên 20 ca development, local proxy của B0 là **0.0065358435838937705**. Fairbanks có trung bình cao nhất trong năm trạm với **0.013773484**, và `building_train_1/fairbanks_1` là ca development có proxy cao nhất (**0.042412085**). Cả bốn ca Fairbanks development đều tập trung phần phạt tiện nghi vào 06:00–08:59 giờ mô phỏng. Độ lớn phần phạt chênh lệch đáng kể giữa các tòa nhà. Các tỷ lệ energy và carbon dưới đây dùng trọng số reward của simulator. [Kết quả từng scenario](rounds/round-000/results/full/control)

| Scenario development | Local proxy | Độ lớn comfort regret | Comfort regret lúc 06:00–08:59 | Energy và carbon trong reward |
| --- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.042412085 | 10,2962 | 87,9% | 98,3% |
| `building_train_2/fairbanks_2` | 0.010240593 | 0,6219 | 99,7% | 99,6% |
| `building_train_4/fairbanks_4` | 0.001097825 | 0,0232 | 88,4% | 99,9% |
| `building_train_5/fairbanks_5` | 0.001343435 | 0,0149 | 88,1% | 99,9% |

Khởi động sưởi theo tốc độ hồi nhiệt vẫn là giả thuyết cần kiểm tra bằng biến thể ghép cặp với B0. Vòng 0 chỉ đo B0. Notebook xuất offline có cùng hash với lần kiểm chứng trước. [Backlog](backlog.md)

Ngày 02/12/2026, nhóm báo bản xuất `control.ipynb` đạt **0.00953** trên public leaderboard. Hồ sơ B0 ghi điểm ở nguồn `team_reported` cùng SHA-256 của file local. Cần submission ref và phiên bản notebook trên Kaggle để xác minh điểm. [Notebook B0](rounds/round-000/exports/control.ipynb) · [Hồ sơ B0](baseline.json)
