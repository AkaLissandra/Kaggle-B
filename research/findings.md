# Sổ kết quả nghiên cứu

## Thermal v3 theo chế độ — 09/12/2026

Đã hoàn tất kiểm tra gate quanh MLP v2 đóng băng. Phương án đạt trên cohort cũ nhưng không đạt trên hai ca mới của building 5; dừng trước rollout control, giữ B0 và không xuất notebook. Báo cáo số liệu tổng hợp duy nhất của lượt này ở [thermal-v3/README.md](training/thermal-v3/README.md). Kết quả v2 bên dưới được giữ nguyên để đối chiếu lịch sử.

## Thermal-v2 local — 07/12/2026

Thí nghiệm mở rộng cohort giữ nguyên 13 feature, horizon 1.152 bước, seed 42, giới hạn fit 30.000 mẫu và hyperparameter Ridge/MLP. Thu thập đủ 10 ca train trên building 1/2 và 5 ca validation trên building 4, tổng cộng 1.023.500 mẫu; mọi action hợp lệ. Ba dataset trùng v1/v2 khớp toàn bộ các mảng dữ liệu. Cả 47 test cuối qua, và hai model NumPy xuất ra khớp sklearn với sai khác 0 trên mẫu kiểm tra export. [Design](training/thermal-v2/design.json) · [Kết quả](training/thermal-v1/outputs/thermal-v2/results.json)

Trên cùng 5 ca validation, MAE vật lý là 0.004786523 K, Ridge v2 là 0.005017056 K (+4.82%), MLP v2 là 0.004250536 K (-11.20%). MLP v2 thắng vật lý cả 5/5 ca và giảm MAE 53.39% so với MLP v1 đóng băng trên đúng cohort mới; Ridge v2 giảm 21.21% so với Ridge v1 nhưng vẫn kém vật lý. Các phép so sánh này ủng hộ mở rộng cohort cho MLP trong phạm vi development; các mẫu zone-thời gian tương quan không cho phép tự suy ra ý nghĩa thống kê hoặc hiệu quả control.

MLP qua gate trung bình nhưng không qua review theo mode: air_cooling tăng MAE 7.12% tại Denver (18.669 mẫu) và 12.99% tại Fairbanks (22.706 mẫu), vượt ngưỡng 5%. Coil_heating tại Atlanta/Singapore không có mẫu, ghi chưa đo. MLP chạm 60 epoch với cảnh báo chưa hội tụ. Quyết định `retain-physics-predictor`; không mở test dự phòng, không tích hợp dispatch, không có control/public score mới hoặc notebook dự thi. B0 vẫn là best_local. [Review và bằng chứng](training/thermal-v2/README.md)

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

Ngày 02/12/2026, nhóm báo bản xuất `control.ipynb` đạt **0.00953** trên public leaderboard. Ảnh chụp Kaggle do nhóm gửi hiển thị notebook `notebook6c8f8ce1ad` phiên bản 1, public score **0.00953**, runtime **13 phút 44 giây** và SHA-256 của policy trùng với B0. Hồ sơ B0 ghi điểm ở nguồn `team_reported` cùng SHA-256 của file local. Cần submission ref để xác minh qua Kaggle CLI. [Notebook B0](rounds/round-000/exports/control.ipynb) · [Hồ sơ B0](baseline.json)

## Vòng 1 · Khởi động sưởi theo tốc độ hồi nhiệt từng vùng

Biến thể `zone-recovery` dùng tốc độ hồi nhiệt quan sát được trong các buổi sáng gần đây để chọn thời điểm sưởi từng vùng. Design đặt ngưỡng cải thiện local proxy tối thiểu 1% so với B0. Hai cặp smoke đạt hợp đồng action ở đủ 288 bước mỗi ca. Cả **20/20 cặp development** đo đủ 8.640 bước mỗi policy, với reward hữu hạn và không có bước dùng action dự phòng do lỗi. [Design](rounds/round-001-zone-recovery/design.json) · [Manifest](rounds/round-001-zone-recovery/manifest.json)

Local proxy tăng từ **0.006535843584** (B0) lên **0.006537861967** (`zone-recovery`), thoái lui **0,03088%**. Ứng viên thắng 1 ca, hòa 14 và thua 5. Nhóm thoái lui nhiều nhất là `building_train_5` (+0,08537%). Ca thoái lui lớn nhất là `building_train_1/fairbanks_1` (+0.000025267). Hai mức này nằm trong giới hạn đã chốt. Scorer gốc đối chiếu đủ 20 ca cho mỗi policy. Quyết định `rejected` vì ứng viên trượt ngưỡng cải thiện trung bình. B0 tiếp tục là `best_local`. Vòng kết thúc ở development, với 0/10 ca confirmation và chưa có điểm Kaggle cho ứng viên. [Quyết định](rounds/round-001-zone-recovery/decision.json) · [Báo cáo](rounds/round-001-zone-recovery/report.md)

Nhánh sưởi thích nghi kích hoạt ở 6/20 ca, gồm 2/4 ca Fairbanks. Ở `building_train_1/fairbanks_1`, tổng phạt năng lượng và carbon có trọng số lúc 03:00–05:59 giảm từ 86,2250 xuống 86,1660, trong khi phạt tiện nghi lúc 06:00–08:59 tăng từ 5,4321 lên 5,5028. `building_train_2/fairbanks_2` cải thiện 0.000000700 local proxy và hai ca Fairbanks còn lại hòa. Trước khi thử lại hướng này, cần đo sai số dự báo giờ đạt tiện nghi theo từng vùng và mức độ kích hoạt trên các ca lạnh. Kết quả theo giờ của vòng này chưa có sai số dự báo đó. [Chẩn đoán theo ca](rounds/round-001-zone-recovery/validation.json)

## Vòng 2 · Hysteresis cho điểm vận hành AHU

Biến thể `ahu-hysteresis` ưu tiên giữ điểm vận hành trong ba bước 5 phút sau khi đổi nếu chi phí dự báo gần bằng phương án B0 và nhiệt độ từng vùng còn trong giới hạn. Hai cặp smoke đạt hợp đồng action ở đủ 288 bước mỗi ca. Cả **20/20 cặp development** đều đủ 8.640 bước mỗi policy, qua kiểm tra action ở mọi bước, có reward hữu hạn và không có bước dùng action dự phòng do lỗi. Scorer gốc đối chiếu đủ 20 ca cho cả hai policy. [Design](rounds/round-002-ahu-hysteresis/design.json) · [Manifest](rounds/round-002-ahu-hysteresis/manifest.json)

Local proxy tăng từ **0.006535843584** (B0) lên **0.006536943308** (`ahu-hysteresis`), thoái lui **0,01683%**. Ứng viên thắng 9 ca và thua 11. Nhóm thoái lui nhiều nhất là trạm Atlanta (+0,02601%) và ca thoái lui nhiều nhất là `building_train_1/fairbanks_1` (+0.000012403). Cả hai nằm trong giới hạn đã chốt. Quyết định `rejected` vì ứng viên trượt ngưỡng cải thiện trung bình 1%. B0 tiếp tục là `best_local`. Vòng dừng ở development, với 0/10 ca confirmation và chưa có public score cho ứng viên. [Quyết định](rounds/round-002-ahu-hysteresis/decision.json) · [Báo cáo](rounds/round-002-ahu-hysteresis/report.md)

Hysteresis giữ điểm vận hành ở 14.539 lượt AHU đang bật trên cả 20 ca và 0 lượt AHU đang tắt. Trong `building_train_1/atlanta_2`, tổng số lần đổi lệnh bật/tắt tăng 212 → 214, còn số lần đổi cách lần đổi trước của cùng AHU không quá 15 phút tăng 21 → 24. Kết quả này chỉ đối chiếu được trên ca có chuỗi lệnh B0 lưu sẵn. Tổng reward tăng 0,06698 ở các bước tòa nhà trống và giảm 0,25702 ở các bước có người. Chi phí năng lượng, phát thải và độ lớn của phạt tiện nghi chuẩn hóa đều tăng khi cộng trên 20 ca. [Chẩn đoán](rounds/round-002-ahu-hysteresis/validation.json)

## Vòng 3 · Ngưỡng tin cậy khi gán lượt rời đi theo vùng

Ứng viên `occupancy-confidence` yêu cầu tín hiệu nhiệt của mỗi vùng được gán lệch tối đa 0,25 người so với số người rời vùng ước tính. Giả thuyết là siết ngưỡng sẽ giảm local proxy ít nhất 1% so với B0. Hai cặp smoke hoàn tất đủ 288 bước. Development dùng sáu worker, tái sử dụng 20 kết quả B0 khớp fingerprint và chạy mới 20 ca trong 4.940,4 giây. Cả **20/20 cặp** đạt 8.640 bước mỗi policy, với reward hữu hạn, action hợp lệ ở mọi bước và 0 bước dùng action dự phòng do lỗi. Scorer starter kit xác nhận đủ 20 ca ở cả hai policy. [Design](rounds/round-003-occupancy-confidence/design.json) · [Manifest](rounds/round-003-occupancy-confidence/manifest.json)

Local proxy tăng từ **0.006535843584** lên **0.006540403139** (+0,06976%). Ứng viên thắng 1 ca và thua 19 ca. Nhóm thoái lui lớn nhất là `building_train_4` (+0,18195%). Ca thoái lui lớn nhất là `building_train_1/fairbanks_1` (+0.0000568083). Cả hai mức nằm trong giới hạn đã chốt. Quyết định `rejected` vì ứng viên trượt ngưỡng cải thiện trung bình. B0 tiếp tục là `best_local`. Confirmation chưa mở (0/10) và ứng viên chưa có public score. [Quyết định](rounds/round-003-occupancy-confidence/decision.json) · [Báo cáo](rounds/round-003-occupancy-confidence/report.md)

Ngưỡng mới bác 855/6.745 sự kiện đã qua các điều kiện B0 trên quỹ đạo của ứng viên. Lượt vùng-bước dùng mục tiêu nới lỏng giảm từ 141.809 xuống 119.706 (−15,59%). Phạt tiện nghi chuẩn hóa giảm 0,89096 khi cộng trên 20 ca, trong khi chi phí năng lượng tăng 2,87842 và phát thải tăng 3,73391. Ca thắng duy nhất, `building_train_2/denver_8`, giảm local proxy 0.0000596541 và đóng góp 0,91148 vào mức giảm phạt tiện nghi. Hai policy tạo ra lịch sử nhiệt khác nhau, nên số sự kiện bị bác và số lượt vùng-bước chỉ đo mức can thiệp. Độ chính xác của phép gán theo từng vùng vẫn chưa được đo. [Chẩn đoán](rounds/round-003-occupancy-confidence/validation.json)

## Vòng 4 · Ước tính nhiệt độ nước nóng cấp cho sưởi lại

Ứng viên `water-temperature-observer` dùng cân bằng nhiệt của bồn để ước tính nhiệt độ nước cấp khi thiếu số đo trực tiếp. Giả thuyết là thay giá trị dự phòng 330 K bằng ước tính này sẽ giảm local proxy ít nhất 1% so với B0. Hai cặp smoke qua đủ 288 bước. Development dùng **6 worker**, tái sử dụng 20 kết quả B0 khớp fingerprint và chạy mới 20 ca trong 6.270,8 giây. Cả **20/20 cặp** hoàn tất 8.640 bước cho mỗi policy, với action hợp lệ, reward hữu hạn và 0 bước dùng action dự phòng do lỗi policy. [Design](rounds/round-004-water-temperature-observer/design.json) · [Manifest](rounds/round-004-water-temperature-observer/manifest.json)

Local proxy của cả hai policy là **0.006535843584** (chênh lệch **0%**). Cả 20 ca trùng reward tổng và các thành phần tiện nghi, chi phí năng lượng, phát thải. Mức thoái lui lớn nhất theo ca và theo nhóm đều bằng 0. Scorer starter kit xác nhận đủ 20 ca cho mỗi policy. Quyết định `rejected` ở development vì trượt ngưỡng cải thiện 1%. B0 tiếp tục là `best_local`. Confirmation chưa mở (0/10), ứng viên chưa có public score và sổ Kaggle không có submission chờ. [Quyết định](rounds/round-004-water-temperature-observer/decision.json) · [Báo cáo](rounds/round-004-water-temperature-observer/report.md)

Design đã suy ra sai rằng cảm biến bị thiếu từ nội dung `config.gin`. Môi trường đưa trường `hws_supply_water_temperature_sensor` vào observation từ danh sách trường của thiết bị. Ứng viên dùng số đo trực tiếp ở cả **172.800/172.800 bước development** và cả 576 bước smoke. Nhánh ước tính có 0 lần kích hoạt, nên phép đo này xác định mức tác động trên interface hiện tại. Độ chính xác khi thực sự thiếu cảm biến vẫn chưa được đo trong mô phỏng. [Chẩn đoán](rounds/round-004-water-temperature-observer/validation.json)

## Vòng 5 · Tính điện bơm và điều chỉnh nhiệt độ nước theo tải

Hai ứng viên cho yêu cầu nộp thủ công được so sánh với B0 trên **6 scenario thuộc 5 trạm thời tiết**, mỗi episode đủ 8.640 bước. Tập chọn có hai ca Fairbanks để kiểm tra tải sưởi. Mọi action qua kiểm tra giao diện, không có bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ 6 ca cho mỗi policy. B0 đạt **0.012044568547** trên tập này. [Design](rounds/round-005-manual-hydronics/design.json) · [Kết quả](rounds/round-005-manual-hydronics/validation.json)

`pump-aware-dispatch` thêm điện bơm dự báo vào hàm chọn điểm vận hành AHU. Local proxy **0.012044643094** (+0,00062%), thắng 1 ca, hòa 4 và thua 1. `demand-water-reset` thêm điều chỉnh nhiệt độ nước theo tải gần đây. Local proxy **0.012047945018** (+0,02803%), thắng 1 ca, hòa 2 và thua 3. Ứng viên thứ hai giảm 1,16% ở Atlanta nhưng tăng 0,78% ở Denver. Ở Denver, tổng reward lúc 05:00–05:59 giảm 1,1636 điểm, trong khi tổng reward ở 11:00 và 12:00 tăng 0,7059 điểm. Tổng phạt tiện nghi tăng ở cả hai ứng viên khi cộng trên 6 ca. [Kết quả từng scenario](rounds/round-005-manual-hydronics/results/development)

Quyết định `rejected` ở development. Cả hai bản xuất được kiểm tra hash và cấu hình offline. Confirmation chưa mở (0/10) và chưa có public score cho hai ứng viên. [Quyết định](rounds/round-005-manual-hydronics/decision.json) · [Manifest](rounds/round-005-manual-hydronics/manifest.json)

## Vòng 6 · Giới hạn nhiệt nước khi tải sưởi thấp

`low-load-water-hold` chỉ giới hạn setpoint nước ở 315 K sau 90 phút đầu giờ tiện nghi, khi ngoài trời từ 283,15 K và áp suất bơm dự báo ở 315 K không quá 1 bar trong bốn bước liên tiếp. Hai cặp smoke đủ 288 bước. Cả hai cặp development đủ 8.640 bước, không có action dự phòng do lỗi, và scorer starter kit đối chiếu đủ hai ca. Đây là hai ca đã dùng chẩn đoán ở vòng 5. [Design](rounds/round-006-water-hold/design.json) · [Kết quả](rounds/round-006-water-hold/validation.json)

B0 đạt **0.003666735345** và ứng viên đạt **0.003666876075** (+0,00384%). Atlanta giảm 0,0133% với 583 bước hạ setpoint. Denver tăng 0,0138% với 1.171 bước hạ setpoint. Quyết định `rejected`. Confirmation chưa mở (0/10) và chưa có public score. [Quyết định](rounds/round-006-water-hold/decision.json)

## Vòng 7 · Rút ngắn sưởi đón giờ làm

`shorter-morning-preheat` giới hạn thời gian chuẩn bị ở 2,5 giờ khi sưởi chi phối. Hai cặp Fairbanks đủ 288 bước smoke và 8.640 bước development mỗi policy. B0 đạt **0.026326338767** và ứng viên đạt **0.026314317780** (giảm 0,04566%). `fairbanks_1` tăng 0,16664% với 119 bước hoãn sưởi, còn `fairbanks_2` giảm 0,92492% với 150 bước hoãn sưởi. Worker riêng ghi kết quả `fairbanks_2` theo fingerprint đã đóng băng. Lệnh `resume` xác nhận và dùng lại đủ bốn kết quả ghép cặp. Scorer starter kit đối chiếu cả hai ca. Quyết định `rejected` vì dưới ngưỡng 1%. Confirmation chưa mở (0/10) và chưa có public score. [Design](rounds/round-007-morning-preheat/design.json) · [Kết quả](rounds/round-007-morning-preheat/validation.json) · [Quyết định](rounds/round-007-morning-preheat/decision.json)

## Vòng 8 · Nới giới hạn sưởi khi tải lạnh hoặc điều chỉnh nước khi trời ôn hòa

Cả hai ứng viên qua smoke Atlanta ở 288 bước và development ghép cặp với B0 trên **hai scenario** Atlanta và Fairbanks, đủ 8.640 bước mỗi policy. Mọi action qua kiểm tra giao diện, không có bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ hai ca. B0 đạt **0.022554536881** trên tập chọn theo chẩn đoán của các vòng trước. [Design](rounds/round-008-guarded-hvac/design.json) · [Kết quả](rounds/round-008-guarded-hvac/validation.json)

`longer-cold-preheat` cho phép thêm tối đa 30 phút khi sưởi chi phối và bộ điều khiển thích nghi yêu cầu thời gian chuẩn bị dài hơn. Proxy đạt **0.022543771898** (giảm **0,04773%**), với Atlanta hòa và Fairbanks giảm 0,05076% sau 89 bước mở rộng thời gian sưởi. `mild-weather-water-reset` điều chỉnh nhiệt độ nước khi nhiệt độ ngoài trời lọc theo thời gian đạt 286,15 K và tải bơm dưới ngưỡng. Proxy đạt **0.022550754976** (giảm **0,01677%**), với Fairbanks hòa và Atlanta giảm 0,28045% sau 5.876 bước dùng quy tắc điều chỉnh. [Kết quả từng scenario](rounds/round-008-guarded-hvac/results/development)

Cả hai dưới ngưỡng 1% để mở confirmation. Quyết định của vòng là `rejected` cho việc nghiệm thu nội bộ. Hai notebook thủ công được xuất từ đúng hash đã đo và kiểm tra cấu hình offline. Ưu tiên thử `longer-cold-preheat` theo proxy trên cặp này. Confirmation chưa mở (0/10), và hai notebook chưa chạy gateway Kaggle hay có public score. [Quyết định](rounds/round-008-guarded-hvac/decision.json) · [Báo cáo xác minh notebook](rounds/round-008-guarded-hvac/validation.json)

## Dự báo gió hồi theo lưu lượng của từng phương án AHU

`flow-matched-dispatch` dự báo nhiệt độ gió hồi từ lưu lượng mà mỗi phương án sẽ cấp cho từng vùng. Bộ điều khiển bổ sung các mức áp suất trung gian và tỷ lệ gió ngoài có thể đạt nhiệt độ cấp bằng economizer. Hai cặp smoke qua 288 bước. Development hoàn tất **6/6 cặp**, qua đủ 8.640 bước mỗi policy trên ba tòa nhà và năm trạm. Runner tái sử dụng sáu kết quả B0 khớp fingerprint và chạy sáu episode mới trong 1.591,3 giây với sáu worker. Tất cả action hợp lệ, với 0 bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ sáu ca cho cả hai policy. [Design](rounds/round-009-flow-matched-dispatch/design.json) · [Manifest](rounds/round-009-flow-matched-dispatch/manifest.json)

Local proxy giảm từ **0.013426497221** xuống **0.013412549653** (giảm **0,10388%**). Ứng viên thắng 5 ca và thua 1 ca. Mức giảm theo ca lớn nhất theo tỷ lệ là Atlanta-2 (0,33550%). Ca duy nhất thoái lui là `building_train_4/singapore_3`, tăng **0,000000348189** (0,00539%). Tổng năng lượng chuẩn hóa giảm 2,24220, tổng phát thải chuẩn hóa giảm 0,73258 và độ lớn phạt tiện nghi giảm 0,21348. Ứng viên chọn 2.526 điểm economizer bổ sung và 5.243 điểm áp suất trung gian trong 117.358 lượt AHU bật. So sánh chỉ đo hiệu ứng chung của các thay đổi dispatch. [Chẩn đoán từng ca](rounds/round-009-flow-matched-dispatch/validation.json)

Quyết định `rejected` vì mức cải thiện dưới ngưỡng 1% đã chốt. B0 vẫn là `best_local`. Confirmation chưa mở (0/10), và ứng viên chưa có public score Kaggle. [Quyết định](rounds/round-009-flow-matched-dispatch/decision.json) · [Báo cáo](rounds/round-009-flow-matched-dispatch/report.md)

## Pilot học máy thermal-v1 · 07/12/2026

Đã triển khai pipeline thu thập transition observer của B0 và huấn luyện Ridge/MLP học phần sai số dự báo. Collector căn nhãn theo `applied[-2]`, chụp feature trước khi nhận nhãn vào observer, kiểm tra action contract ở mọi bước và action parity với B0 tại tám bước đầu mỗi ca. Ba rollout dài 1.152 bước tạo 151.800 mẫu zone–thời điểm, không loại mẫu nào vì cảm biến đích lỗi. Train gồm hai ca Fairbanks/Singapore của building 1 (89.700 mẫu); validation là Atlanta của building 4 (62.100 mẫu). Cùng 30.000 mẫu train được chọn bằng seed 42 cho hai model; scaler và target normalization chỉ fit trên train. [Design](training/thermal-v1/design.json) · [Manifest và kết quả](training/thermal-v1/outputs/results.json)

MAE validation của phương trình B0 là **0,004024114 K**; B0 + Ridge đạt **0,003936079 K**, giảm **2,1877%**; B0 + MLP đạt **0,004840423 K**, tăng **20,2854%**. MLP giảm MAE train 47,43% và chưa đạt hội tụ khi chạm giới hạn 60 epoch. Đây là bằng chứng giới hạn về khả năng chuyển giao của cấu hình hiện tại, không chứng minh MLP nói chung kém hơn Ridge. Ridge chưa đạt ngưỡng giảm MAE 5% đã chốt. Quyết định `retain-physics-predictor`; chưa tích hợp model vào dispatch và không có điểm điều khiển/public mới. [Báo cáo](training/thermal-v1/REPORT.md)

Hai model được lưu bằng JSON trọng số/scaler để inference với NumPy; kiểm tra xuất model khớp sklearn. Chạy lại script tái sử dụng đủ ba dataset và cho cùng hash trọng số và toàn bộ metric. 27 test qua, B0 và fingerprint starter kit không đổi, `best_local` vẫn 0,006686080491041967. Validation chỉ có một scenario development; chưa có phép kiểm tra mới trên building chưa được xem. [Kiểm tra](training/thermal-v1/verification.json)
