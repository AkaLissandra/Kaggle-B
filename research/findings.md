# Sổ kết quả nghiên cứu

## Notebook public mới · Responsive Dispatch

Ngày 10/12/2026, nhóm báo notebook [`0.00939.ipynb`](../0.00939.ipynb) đạt public score **0.00939**; thấp hơn mốc V1 đã ghi nhận là 0.00952 nhưng còn cao hơn mục tiêu nhóm mới **≤ 0.00930**. Notebook metadata xác định policy `ResponsiveDispatchPolicy`, policy SHA-256 `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`; notebook SHA-256 `1adef4c97a4b75229b8540ca44a6469c963a9abd967c3d18cc2e2c3c6eb48e0d`. Ghi nhận score ở nguồn `team_reported`: chưa có submission ref hoặc notebook version để đồng bộ/xác minh qua Kaggle CLI, và chưa có local paired evaluation nên không đổi `best_local`. Hồ sơ: [public-score.json](rounds/public-responsive-dispatch/public-score.json). Vòng `r-20261209-160402-baefc881` đang hoạt động và được giữ nguyên.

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

## Vòng 9 · Dự báo gió hồi theo lưu lượng của từng phương án AHU

`flow-matched-dispatch` dự báo nhiệt độ gió hồi từ lưu lượng mà mỗi phương án sẽ cấp cho từng vùng. Bộ điều khiển bổ sung các mức áp suất trung gian và tỷ lệ gió ngoài có thể đạt nhiệt độ cấp bằng economizer. Hai cặp smoke qua 288 bước. Development hoàn tất **6/6 cặp**, qua đủ 8.640 bước mỗi policy trên ba tòa nhà và năm trạm. Runner tái sử dụng sáu kết quả B0 khớp fingerprint và chạy sáu episode mới trong 1.591,3 giây với sáu worker. Tất cả action hợp lệ, với 0 bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ sáu ca cho cả hai policy. [Design](rounds/round-009-flow-matched-dispatch/design.json) · [Manifest](rounds/round-009-flow-matched-dispatch/manifest.json)

Local proxy giảm từ **0.013426497221** xuống **0.013412549653** (giảm **0,10388%**). Ứng viên thắng 5 ca và thua 1 ca. Mức giảm theo ca lớn nhất theo tỷ lệ là Atlanta-2 (0,33550%). Ca duy nhất thoái lui là `building_train_4/singapore_3`, tăng **0,000000348189** (0,00539%). Tổng năng lượng chuẩn hóa giảm 2,24220, tổng phát thải chuẩn hóa giảm 0,73258 và độ lớn phạt tiện nghi giảm 0,21348. Ứng viên chọn 2.526 điểm economizer bổ sung và 5.243 điểm áp suất trung gian trong 117.358 lượt AHU bật. So sánh chỉ đo hiệu ứng chung của các thay đổi dispatch. [Chẩn đoán từng ca](rounds/round-009-flow-matched-dispatch/validation.json)

Quyết định local là `rejected` vì mức cải thiện dưới ngưỡng 1% đã chốt. B0 vẫn là `best_local`. Confirmation chưa mở (0/10). [Quyết định](rounds/round-009-flow-matched-dispatch/decision.json) · [Báo cáo](rounds/round-009-flow-matched-dispatch/report.md)

Ngày 07/12/2026, nhóm ghi nhận từ ảnh Kaggle rằng notebook `flow-matched-dispatch` V1 đạt public score **0.00952**, giảm **0.00001** (khoảng **0,105%**) so với mốc **0.00953** của B0 và thấp hơn ngưỡng mục tiêu của nhóm. Kaggle hiển thị runtime **13 phút 25 giây**. Class và SHA-256 của policy trong ảnh khớp với bản đã đo ở development. Điểm được lưu với nguồn `team_reported`, chờ submission ref để đối chiếu qua Kaggle CLI. [Hồ sơ điểm public](rounds/round-009-flow-matched-dispatch/public-score.json) · [Mốc B0](baseline.json)

## Vòng 10 · Tính hồi lưu theo lưu lượng tại nhiệt độ cấp mục tiêu

`exact-economizer` bổ sung vào V1 các phương án tính lưu lượng từng vùng ở nhiệt độ cấp mục tiêu, rồi dùng chính các lưu lượng đó để tính tỷ lệ gió hồi khả thi. Giả thuyết là giảm phần làm lạnh cơ học do gió trộn vượt nhiệt độ cấp, hạ proxy so với V1 và cải thiện ít nhất 1% so với B0. Hai cặp smoke qua đủ 288 bước. Development hoàn tất **6/6 cặp**, đủ **8.640 bước** cho mỗi policy. Runner tái sử dụng sáu kết quả B0 và chạy sáu episode mới trong **2.213,2 giây** với sáu worker. Sáu kết quả V1 khớp phiên bản simulator, adapter, môi trường, scenario, seed và dữ liệu. Mọi action hợp lệ, reward hữu hạn, với 0 bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ sáu ca cho cả ba policy. [Design](rounds/round-010-exact-economizer/design.json) · [Manifest](rounds/round-010-exact-economizer/manifest.json)

Local proxy của ứng viên là **0.013412632476**. So với B0 (**0.013426497221**), proxy giảm **0,10326%**, thắng 5 ca và thua 1 ca. So với V1 (**0.013412549653**), proxy tăng **0,00062%**, thắng 2 ca, hòa 3 ca và thua 1 ca. Atlanta giảm 0,01010% so với V1, Fairbanks-2 giảm 0,00000523% và Denver tăng 0,01661% (chênh tuyệt đối 0.000000768951). Singapore hòa V1 và vẫn cao hơn B0 0,00539%. [Quyết định](rounds/round-010-exact-economizer/decision.json) · [So sánh với V1](rounds/round-010-exact-economizer/validation.json)

Trong mẫu chẩn đoán 1.152 bước đầu mỗi ca, V1 chọn economizer 684 lần ở Atlanta và Denver, với sai lệch gió trộn lớn nhất 0,001405 K. Singapore có 0 lượt chọn trong mẫu. Trên toàn bộ development, ứng viên chọn điểm mới 32 lần trong 117.358 lượt AHU bật (0,0273%), gồm Atlanta 5, Fairbanks-2 9 và Denver 18. Ở các lượt này, mô hình dispatch dự báo giảm khoảng 0,00052 kWh điện làm lạnh và 0,00687 kWh nhiệt sưởi lại, đồng thời tăng 0,00467 kWh điện quạt so với phương án V1 tại cùng trạng thái. Trên quỹ đạo mô phỏng đầy đủ, tổng chi phí năng lượng chuẩn hóa tăng 0,00881 và tổng phát thải chuẩn hóa tăng 0,01272 so với V1. [Chẩn đoán](rounds/round-010-exact-economizer/validation.json)

Quyết định `rejected` ở development vì mức giảm so với B0 dưới ngưỡng 1%. Confirmation chưa mở (0/10). B0 là `best_local`. Ứng viên chưa có public score. Mốc V1 **0.00952** vẫn có nguồn `team_reported` và chưa có submission ref để đối chiếu. [Báo cáo](rounds/round-010-exact-economizer/report.md) · [Hồ sơ điểm V1](rounds/round-009-flow-matched-dispatch/public-score.json)

## Vòng 11 · Tinh chỉnh nhiệt độ gió cấp khi lưu lượng cố định

`supply-refinement` kiểm tra liệu có thể giảm làm lạnh cơ học ở các điểm lưới V1 bằng cách nâng nhiệt độ gió cấp hoặc tăng tỷ lệ gió ngoài. Policy giữ cố định lưu lượng từng vùng và áp suất quạt của phương án V1, rồi chỉ đổi lệnh nếu chi phí dự báo giảm và độ lệch khỏi dải tiện nghi dự báo không tăng ở bất kỳ vùng nào. Hai cặp smoke qua đủ 288 bước. Development hoàn tất **6/6 cặp**, đủ **8.640 bước** mỗi policy trên ba tòa nhà và năm trạm. Sáu kết quả B0 được tái sử dụng theo fingerprint và sáu episode ứng viên chạy trong **3.274,4 giây** với sáu worker. Sáu kết quả tham chiếu V1 khớp simulator, adapter, môi trường, scenario, seed và dữ liệu. Mọi action hợp lệ, reward hữu hạn và có 0 bước dùng action dự phòng do lỗi. Scorer starter kit đối chiếu đủ sáu ca cho cả ba policy. [Design](rounds/round-011-supply-refinement/design.json) · [Manifest](rounds/round-011-supply-refinement/manifest.json)

Ứng viên đạt local proxy **0.013412549652** so với **0.013426497221** của B0, giảm **0,10388%**, thắng 5 ca và thua 1 ca. Atlanta-2 giảm 0,33550%. Singapore-3 là ca duy nhất thoái lui so với B0, tăng **0,00539%** (chênh tuyệt đối **0.000000348189**). So với V1 (**0.013412549653**), chênh tuyệt đối trung bình là **−9,61 × 10⁻¹³**. Fairbanks-2 thắng với chênh **−5,77 × 10⁻¹²** và năm ca còn lại hòa. [Quyết định](rounds/round-011-supply-refinement/decision.json) · [So sánh với V1](rounds/round-011-supply-refinement/validation.json)

Trong 117.358 lượt AHU bật, 36.829 lượt có điểm lưới thường và làm lạnh cơ học theo mô hình dispatch. Quy tắc chỉ đổi tỷ lệ gió ngoài ở 3 lượt tại Fairbanks-2 và nâng nhiệt độ gió cấp ở 0 lượt. Ba thay đổi này giảm khoảng **0,00002665 kWh** điện làm lạnh dự báo, tăng **0,00000075 kWh** điện quạt dự báo và giữ nguyên nhiệt sưởi lại dự báo. Kết quả giới hạn ở phép tinh chỉnh giữ lưu lượng và áp suất cố định với các tỷ lệ hồi lưu đã chốt. [Chẩn đoán từng ca](rounds/round-011-supply-refinement/validation.json)

Quyết định `rejected` ở development vì mức giảm so với B0 dưới ngưỡng 1%. B0 vẫn là `best_local`. Confirmation chưa mở (0/10) và ứng viên chưa có public score. Public score **0.00952** của V1 vẫn có nguồn `team_reported`, chưa có submission ref để đối chiếu. [Báo cáo](rounds/round-011-supply-refinement/report.md) · [Hồ sơ điểm V1](rounds/round-009-flow-matched-dispatch/public-score.json)

## Vòng 12 · Điều chỉnh đồng thời nhiệt độ gió cấp và lưu lượng vùng

`joint-cooling` kiểm tra lệnh làm lạnh cơ học của V1 bằng cách đổi nhiệt độ gió cấp và tính lại lưu lượng vùng tại các mức áp suất lân cận. Phép chẩn đoán giữ lệnh V1 trên quỹ đạo mô phỏng và chấm chi phí quạt, làm lạnh, sưởi lại và độ lệch tiện nghi dự báo của lệnh thay thế tại cùng trạng thái. Hai cặp smoke với B0 qua đủ 288 bước. Ba ca chẩn đoán qua đủ 1.152 bước mỗi ca. Mọi action hợp lệ và có 0 lượt dùng action dự phòng do lỗi. [Design](rounds/round-012-joint-cooling/design.json) · [Manifest](rounds/round-012-joint-cooling/manifest.json)

Phoenix-5 có 4 lệnh cải thiện trong 1.992 lượt làm lạnh cơ học và chi phí dự báo giảm **0,0000925%**. Singapore-3 có 250 lệnh cải thiện trong 2.952 lượt và chi phí dự báo giảm **0,00663%**. Cửa sổ Atlanta-2 không có lượt làm lạnh cơ học ở điểm lưới thường. Cả 254 lệnh cải thiện đều giữ áp suất V1. Điện làm lạnh dự báo giảm 0,11847 kWh, điện quạt tăng 0,00994 kWh và nhiệt sưởi lại giữ nguyên. [Chẩn đoán](rounds/round-012-joint-cooling/shadow-screen.json)

Quyết định `inconclusive`. Có 0/3 ca đạt ngưỡng mở development, vốn yêu cầu ít nhất 2 ca có từ 10 lượt cải thiện và giảm chi phí dự báo từ 0,1%. Development chưa mở (0/6 cặp), nên ứng viên chưa có local proxy trên cặp 8.640 bước. Confirmation chưa mở (0/10), B0 vẫn là `best_local` và ứng viên chưa có public score. Mốc V1 **0.00952** vẫn có nguồn `team_reported` và chưa có submission ref. [Quyết định](rounds/round-012-joint-cooling/decision.json) · [Báo cáo](rounds/round-012-joint-cooling/report.md)

## Vòng 13 · Kiểm tra vùng còn người sau khi V1 nới dải nhiệt

Trên Codex Cloud, bốn ca train chạy 4.320 bước mỗi ca. Cả 16.093 lượt vùng-bước V1 đã nới dải và nhiệt độ sát hoặc ngoài biên tiện nghi đều có nhãn vùng trống. Tập fit có một lớp nên vòng dừng trước khi kiểm tra holdout hay đánh giá điều khiển. Kết quả áp dụng cho bốn ca đã thu thập. [Kiểm tra nhãn](rounds/round-013-cloud-occupancy-risk/label-audit.json) · [Báo cáo](rounds/round-013-cloud-occupancy-risk/report.md)

## Vòng 14 · Dự báo vùng trống khi V1 vẫn giữ dải tiện nghi

Mô hình logistic đã fit trên 13.797 lượt vùng-bước thuộc hai tòa nhà. Trên hai tòa nhà giữ riêng, precision của nhóm mô hình chọn là 55,09% ở Fairbanks-1 và 62,63% ở Denver-8, dưới ngưỡng 95% đã chốt. Nhóm được chọn có 2.129 và 2.125 lượt vùng còn người tương ứng. Vòng dừng trước smoke và chưa có local proxy hoặc điểm Kaggle của ứng viên. [Trọng số](rounds/round-014-cloud-vacancy/model.json) · [Báo cáo](rounds/round-014-cloud-vacancy/report.md)

## Vòng 14 (flow-matched dispatch) · Ablation occupancy release trong flow-matched dispatch

Ứng viên `no-release` kế thừa `FlowMatchedDispatchPolicy` và tắt `OCC_ENABLED`. Hai smoke scenario hoàn tất; development hoàn tất **6/6 cặp**, đủ **8.640 bước** mỗi episode, không có job lỗi. So với B0, local proxy tăng từ **0.013426497221** lên **0.013482272203** (**thoái lui 0,41541%**); ứng viên thua **6/6** ca. Scorer starter kit xác minh đủ sáu ca. Quyết định `rejected`; không mở confirmation và không xuất notebook ứng viên. Kết quả không ủng hộ giả thuyết rằng tắt occupancy release sẽ cải thiện điểm. Thời gian rollout development là 3.140 giây; tổng runtime episode control/candidate trong báo cáo lần lượt 5.359/5.896 giây. [Design](rounds/r-20261209-204210-38d4ac9d/design.json) · [Báo cáo](rounds/r-20261209-204210-38d4ac9d/report.md) · [Quyết định](rounds/r-20261209-204210-38d4ac9d/decision.json)

## Vòng 15 · Phân bổ nhiệt theo vùng vào đầu giờ

Trên 18 cửa sổ ghép cặp 60 phút với V1, giảm biên sưởi ở vùng tự giữ nhiệt tăng reward cao nhất 0,00849%, còn chuyển một phần nhiệt sang vùng dễ hụt tiện nghi tăng tối đa 0,00279%. Cả hai trượt ngưỡng chẩn đoán 0,02% ở ít nhất hai ca. Vòng đóng trước development. [Báo cáo](rounds/round-015-cloud-morning-heat/report.md) · [Kết quả theo cửa sổ](rounds/round-015-cloud-morning-heat/snapshot-screen.json)

## Vòng 16 · Hạ sàn sưởi có giới hạn khi chưa có người vào

Quy tắc dùng chuỗi headcount đang quan sát để hạ sàn nhiệt tạm thời trong giờ tiện nghi đầu tiên khi trời lạnh. Hai cửa sổ sáng vắng tăng reward 9,29% và 6,21% so với V1. Sáu cửa sổ ngày làm việc giữ nguyên action và reward. Đối chứng Cloud trên ba ca đủ 8.640 bước giảm local proxy từ **0,019096386117** của B0 và **0,019076568508** của V1 xuống **0,019061335011**, cải thiện tương ứng **0,184%** và **0,080%**. Ứng viên thắng cả ba ca so với B0, và thắng hai ca Fairbanks, hòa Denver-2 so với V1. Fairbanks-1 giảm phạt năng lượng và carbon so với V1, đồng thời phạt tiện nghi tăng nhẹ. Mức giảm proxy so với B0 dưới ngưỡng mở confirmation 1%. Đã xác thực notebook offline khớp hash policy để chấm thủ công trên Kaggle. [Báo cáo](rounds/round-016-cloud-empty-morning-heat/report.md) · [Kết quả](rounds/round-016-cloud-empty-morning-heat/development-comparison.json)

## Vòng 17–18 · Tốc độ sưởi và phản hồi qua nhiều ngày

Vòng 17 huấn luyện Ridge với 81 nhãn reward từ 27 trạng thái và đo tăng reward 3,82% trên cửa sổ holdout. Quy tắc giảm nhịp ở cả ba mốc làm local proxy xấu đi 0,430% trên các episode đầy đủ. Denver-2 cho thấy hệ số tự chỉnh preheat tăng lên 4,0 so với 0,65 của baseline. Vòng 18 giới hạn can thiệp ở mốc 90 phút. Local proxy giảm **0,082%** trên ba ca đủ 8.640 bước. Dữ liệu ngắn hữu ích để tìm phương án, còn chấm đủ episode phát hiện chi phí tích lũy qua nhiều ngày. [Vòng 17](rounds/round-017-cloud-heating-lookahead/report.md) · [Vòng 18](rounds/round-018-cloud-early-heating/report.md)

## Vòng 019 · Đối chiếu policy sưởi sớm với B0

Policy vòng 018 giảm local proxy từ **0.011402164** xuống **0.011365840** (**0,3186%**) trên **6/6 cặp** đủ 8.640 bước ở năm khí hậu. Ứng viên thắng 5 ca và thoái lui 0,0054% ở Singapore-3. Scorer starter kit đối chiếu đủ sáu ca, toàn bộ action hợp lệ và không có bước dùng action dự phòng do lỗi. Tổng chi phí năng lượng và phát thải chuẩn hóa giảm lần lượt 4,3163 và 5,1073. Độ lớn phạt tiện nghi tăng 0,0028. [Kết quả và tái lập](rounds/round-019-cloud-early-heating-b0/report.md)

Mức giảm dưới ngưỡng mở confirmation 1%. B0 vẫn là `best_local`. Đã xuất notebook offline từ đúng policy đã đo, trùng byte với bản vòng 018. Điểm Kaggle của ứng viên còn chờ đo. Notebook V1 nhóm gửi có mã nguồn trùng bản xuất vòng 009, với public score **0.00952** và hạng **274** do nhóm báo. Dùng đúng V1 làm đối chứng cho hướng lập lịch hồi nhiệt có dự báo, bên cạnh B0. [Quyết định](rounds/round-019-cloud-early-heating-b0/decision.json) · [Hồ sơ V1](rounds/round-009-flow-matched-dispatch/public-score.json) · [Backlog](backlog.md)

## Vòng 020 · MPC hồi nhiệt

MPC chọn lịch hồi nhiệt theo từng AHU, dự báo tới hai giờ và dùng V1 thực thi lệnh. Trên bốn ca development đủ 8.640 bước, MPC đạt 0.015054343, B0 đạt 0.014996537 và V1 đạt 0.014979411. MPC thắng Denver-2 và Atlanta-2, thua Fairbanks-1 và Fairbanks-2. Proxy trung bình tăng 0,385% so với B0 và 0,500% so với V1. Tại Fairbanks-1, thành phần năng lượng giảm từ 517,50 xuống 512,22 so với V1 nhưng độ lớn phạt tiện nghi tăng từ 10,09 lên 22,11. Mức tăng phạt tiện nghi làm mất phần tiết kiệm theo trọng số của scorer. Vòng dừng ở development, ứng viên không đạt tiêu chí xuất notebook. [Báo cáo](rounds/round-020-predictive-recovery/report.md)

## Vòng 021 · Tối ưu phân bổ gió và sưởi lại có ràng buộc

Bộ tối ưu mới giữ mô hình nhiệt B0 và thay cách chọn lệnh HVAC. Trên bốn ca đủ 8.640 bước, local proxy là **0.015258912**, kém B0 **1,750%** và V1 **1,866%**. Ứng viên thua cả bốn ca. Phạt tiện nghi giảm nhẹ so với V1, còn chi phí năng lượng và phát thải tăng. Cả ba policy có đủ 34.560 action hợp lệ và scorer starter kit xác nhận đủ bốn ca. Quyết định `rejected` ở development, dưới tiêu chí xuất notebook. [Báo cáo](rounds/round-021-constrained-dispatch/report.md)

## Vòng 022 · Hiệu chỉnh trọng số dispatch theo scorer

Ứng viên giữ lưới 680 điểm của V1 và thay trọng số điện và tiện nghi dựa theo scorer công khai. Trên bốn ca đủ 8.640 bước, local proxy đạt **0.015697520**, kém B0 **4,674%** và V1 **4,794%**. Atlanta và Denver cải thiện nhẹ, còn Fairbanks-1 kém V1 6,357% và Fairbanks-2 kém 1,837%. Hai thành phần năng lượng và phát thải giảm, nhưng độ lớn phạt tiện nghi tăng từ 10,824 lên 65,295 trên bốn ca. Đã kiểm tra riêng nhánh đổi trọng số lúc có người trên Denver. Quyết định `rejected`. [Báo cáo](rounds/round-022-scorer-weights/report.md)

Phép đo tốc độ 576 bước ở Denver cho thấy lưới 192 điểm cho reward kém 0,1103%. Numba trên lưới 680 cho chuỗi action y hệt V1 và giảm CPU trong dispatch sau khi loại biên dịch. Phép đo toàn lượt không cho thấy tăng tốc. Theo yêu cầu nhóm, giữ 680 điểm cho policy. [Đo tốc độ](rounds/round-022-scorer-weights/speed-warm-benchmark.json)

## Vòng 028 · Responsive Dispatch và biên tiện nghi theo khí hậu

Nhóm báo Responsive đạt **0.00939** trên Kaggle. Mã trong tệp gửi trùng SHA-256 của đối chứng. Trong bốn ca chung đủ tháng, Responsive gốc vượt ClimateAware 023 1,367% và ensemble 027 1,210%. Bản ghép giảm 0,0080% so với Responsive ở development. Trên mười ca confirmation, mức giảm so với B0 là 0,494%, dưới ngưỡng 1%. Trên ba ca đối chứng trực tiếp với Responsive ở confirmation, bản ghép kém 0,541%, chủ yếu do tiện nghi ở Phoenix-3. Đóng vòng và giữ Responsive gốc làm mốc Kaggle do nhóm báo. [Báo cáo](rounds/round-028-responsive-climate/report.md)

## Vòng 031 · Xếp hạng dispatch theo áp suất quạt tối thiểu

Trên bốn cặp 1.440 bước với Responsive gốc, proxy giảm ở Atlanta (0,1238%), Denver (0,0151%) và Phoenix (0,0419%), tăng ở Fairbanks-1 (0,1885%). Ứng viên hạ áp 1.253 lượt. Việc tính lại chi phí quạt trước khi chọn lệnh có thể đổi phương án nhiệt. Vòng dừng theo ngưỡng cải thiện đã chốt. [Báo cáo](rounds/round-031-responsive-pressure-reset/report.md)

## Vòng 032 · Hạ áp quạt sau khi chọn phương án nhiệt

R032 dùng nguyên phép chọn dispatch Responsive rồi giảm áp và mở van gió giữ cùng lưu lượng. Thắng cả bốn cặp đủ tháng trước Responsive, giảm proxy từ 0.012720484 xuống 0.012713269 (0,0567%). Mức giảm so với B0 là 1,6620%. Scorer đối chiếu đủ bốn ca cho từng policy, không có action dự phòng do lỗi. Đã xuất notebook offline thử nghiệm theo ngưỡng B0. Mức cải thiện so với Responsive còn dưới ngưỡng mở confirmation 0,5%. [Báo cáo](rounds/round-032-responsive-pressure-trim/report.md)

## Vòng 036 · Gán bổ sung lượt rời đi theo tín hiệu nhiệt

Hai ca Fairbanks có 1.441 lượt vùng-bước mới sát biên sưởi và 0 lượt còn người trong nhóm này. Denver có 57 lượt gán nhầm ngoài phạm vi sát biên. Vòng kín giảm proxy lần lượt 0,21654% và 0,20269% ở hai ca Fairbanks. Atlanta và Denver hòa. Mức giảm trung bình 0,197209% dưới ngưỡng 0,2%. [Báo cáo](rounds/round-036-responsive-partial-departures/report.md)

## Vòng 037 · Ghép gán lượt rời đi và hạ áp quạt

R037 thắng cả bốn ca 1.440 bước với mức giảm proxy 0,2516%. Trên bốn ca đủ 8.640 bước, R037 giảm 1,6364% so với B0 nhưng kém Responsive 0,2288%. Denver-2 và Fairbanks-1 thoái lui vì tăng phạt tiện nghi. Trên ba ca chung đủ tháng, R037 kém R032 0,3351%. Đã xuất notebook theo ngưỡng B0 và giữ nhãn thử nghiệm. [Báo cáo](rounds/round-037-responsive-vacancy-pressure/report.md)

## Vòng 038 · Deadband Pulse-Coast (nhánh `exp/038-deadband-pulse-coast`)

Đóng `inconclusive` ngay ở bước sàng lọc 1.440 bước: trung bình giảm `+0,2049%` so với Responsive nhưng `denver_2` thoái lui `-0,553%`. Không mở rộng sang development.

## Vòng 039 · Gán lượt rời đi bằng ML GBDT 2-bước (nhánh `exp/039-ml-occupancy-attribution`)

`ResponsiveMLOccupancyPolicy` nhúng GBDT 60 cây độ sâu 3 thuần NumPy trên 25 đặc trưng nhân quả 2 bước (trễ 5 phút), kết hợp bảo toàn tổng số người, giải phóng dải kép (sưởi + làm mát), cắt cuối ngày `18:55`, `HOT_WATER_IDLE = 310 K` và hạ áp quạt R032. Kiểm định LOBO trên 4 tòa development giữ riêng (`@0.95`): precision `99,65%`, near-band FP `2/489 (0,41%)`. Smoke 6/6 đạt. Sàng lọc vòng kín 4 ca 1.440 bước giảm proxy **+1,1435%** so với Responsive, thắng **4/4 ca** (thoái lui `0,000%`). Chưa chạy development đủ 8.640 bước.

## Vòng 040 · Lai ML có chặn vật lý + Quản lý bồn Boiler + Lead Time toàn cục (nhánh `exp/040-ml-hybrid-dispatch`)

`ResponsiveMLHybridPolicy` (SHA-256 `7f8a96c7...`) giữ nguyên lưới cơ sở 680 điểm (+ economizer) và nâng cấp R039 với: (1) GBDT có chặn vật lý (`0.55 <= persist2 <= 1.65`, `zone_noise_person <= 0.65`, `spread0 <= 0.40`, `peak >= 0.5 * nz`, ngưỡng `0.88/0.94/0.975`) đạt LOBO `@0.88` precision **99,83%**, recall **91,74%**, near-band FP **1/501 (0,20%)** trên 4 tòa development; (2) nạp trước bồn boiler khi AHU còn tắt, tăng `350 K` theo áp bơm trước `16:30`, xả bồn về `310 K` từ `17:30`, và hạ `310 K` khi thời tiết ôn hòa; (3) lead time sáng thích nghi toàn cục kèm hoãn bật theo từng AHU (`steps_left = max(1, wait * 12 - 2)`); (4) đệm làm mát rạng sáng (`-0.15 K` khi `> 296 K`) và hạ áp R032. Smoke 6/6 đạt hợp đồng action. Sàng lọc 6 ca 1.440 bước ghép cặp Responsive giảm proxy **+1,6944%** (`0.013730 -> 0.013497`), thắng **6/6 ca** (`fairbanks_1 +1,34%`, `phoenix_5 +2,30%`, `fairbanks_2 +1,49%`, `denver_2 +1,87%`, `singapore_3 +2,25%`, `atlanta_2 +8,64%`), thoái lui tối đa **0,0000%**. Chưa chạy `development` đủ 8.640 bước và chưa mở `confirmation` (tạm dừng theo yêu cầu bàn giao). [Báo cáo R040](rounds/round-040-ml-hybrid-dispatch/report.md)

## Vòng 051 · ML gán rời đi 2 tầng (2-step + 3-step ban ngày) + Warm-start Ngày 1 + Nhả biên lạnh 6 K riêng Responsive + Hoãn sưởi vùng ấm (nhánh `exp/051-ml-twostage-occupancy`)

`ResponsiveMLTwoStagePolicy` (SHA-256 `a21a1f4e...`) giữ nguyên lưới cơ sở 680 điểm (+ economizer) cùng toàn bộ ngăn xếp vật lý R040 và bổ sung 4 nâng cấp sạch: (1) khởi động nhanh `sig` Ngày 1 từ các sự kiện đa người sạch (`2 <= mv <= 4`, `len(samples) < 12`); (2) mô hình GBDT 2 tầng nhân quả huấn luyện ban ngày (`hour < 19`, `min_samples_leaf = 15`): Tầng 1 25 đặc trưng (`@t0+1`, `0.88/0.94/0.975`) + Tầng 2 38 đặc trưng (`@t0+2` trên slot dư, `0.94/0.95/0.98`, chặn vật lý chặt `0.55 <= persist3 <= 1.65`, `znp <= 0.65`, `spread0 <= 0.40`), đạt LOBO 4 tòa development precision **99,83%**, near-band FP **1/502 (0,199%)**, **0 FP thêm ở Tầng 2 trên mọi mức đếm** (`+1/+8/+9` TP bổ sung theo bậc đếm); (3) nâng `OCC_RELEASE_COLD = 6.0 K` riêng cho tập Responsive 0-FP trong khi giữ `ML_RELEASE_COLD = 3.0 K` cho ML; (4) hoãn sưởi sáng bảo thủ cho vùng ấm (`WARM_DEFER_RATE = 0.22 K/step` khi `steps_left > 8`). Smoke 6/6 đạt (0 lỗi, 0 fallback). Sàng lọc vòng kín 6 ca 1.440 bước giảm proxy **+1,9347%** so với Responsive gốc (`0.013730 -> 0.013464`, thắng **6/6 ca**, thoái lui tối đa **0,0000%**) và vượt R040 **+0,2444%** (5 thắng, 1 hòa, 0 thua, `0` mâu thuẫn ML trên cả 6 ca: `fairbanks_1 +1,55%`, `phoenix_5 +2,78%`, `denver_2 +2,44%`, `atlanta_2 +8,64%`, `fairbanks_2 +1,51%`, `singapore_3 +2,62%`). Chưa có kết quả `development` 8.640 bước, `confirmation` hay public Kaggle (sẵn sàng chạy trên Google Colab). [Báo cáo R051](rounds/round-051-ml-twostage-occupancy/report.md)

## Vòng 052 · Hệ 3 mô hình ML nhân quả (Khử nhiễu dư nhiệt + Đồ thị mặt bằng `zone_map` + Mặt nạ vùng còn người) + Điều khiển `lead_scale` sáng kinh tế p95 (nhánh `exp/052-ml-graph-denoised`)

`ResponsiveMLGraphDenoisedPolicy` (SHA-256 `3f3d4e02...`) giữ nguyên lưới cơ sở 680 điểm (+ economizer) cùng toàn bộ nền vật lý R051 và tích hợp: (1) **3 mô hình GBDT thuần NumPy (`24,9 KB`)** — GBDT khử nhiễu dư nhiệt 15 đặc trưng (gồm đồ thị tường liền kề `zone_map`) giảm held-out LOBO MAE **64,2%–72,1%** trên 4 tòa development, đưa tín hiệu đã khử nhiễu cùng đặc trưng đồ thị mặt bằng và mặt nạ chỉ xếp hạng vùng còn người (`eligible-only`) vào GBDT Tầng 1 (80 cây, 43 đặc trưng, `0.90/0.94/0.975`) và Tầng 2 (100 cây, 61 đặc trưng, `0.94/0.95/0.98`), giúp giảm 40% FP (`10 -> 6`, `Precision 99,25%`) và giảm 30% near-band FP trên kiểm định LOBO lồng nhau 8 ca on-policy; (2) **bộ điều khiển `lead_scale` sáng kinh tế theo phân vị p95 chỉ kích hoạt ngày sưởi/mát (`< 285 K`)** với sàn `[0.60, 1.80]`, loại bỏ hiện tượng sưởi sớm quá mức của quy tắc `late > 0.25 -> ×1.30` của Responsive gốc; (3) mở rộng warm-start `sig` sạch lên `mv <= 8` cho tòa lớn (`nz >= 60`) và mở rộng đệm làm mát rạng sáng ít người (`> 296 K`, `06:20–07:15`). Smoke 6/6 đạt (0 lỗi, 0 fallback), 22/22 unit test OK. Sàng lọc vòng kín 6 ca 1.440 bước giảm proxy **+2,9208%** so với Responsive gốc (`0.013730 -> 0.013329`, thắng **6/6 ca**, thoái lui tối đa **0,0000%**) và vượt R051 **+1,0055%** (5 thắng, 1 hòa, 0 thua, `0` mâu thuẫn ML: `fairbanks_1 +2,96%`, `phoenix_5 +2,82%`, `denver_2 +2,90%`, `atlanta_2 +8,64%`, `fairbanks_2 +2,74%`, `singapore_3 +2,74%`). Chẩn đoán dài hạn 12–15 ngày xác nhận R052 triệt tiêu hoàn toàn ca ML FP 5 giờ trên `denver_2` (`0.004558 -> 0.004426`, `-2,90%` so với R051) và giảm 92% ML FP trên `fairbanks_1`, nhưng lộ 2 điểm yếu mùa đông Bắc Cực (`lead_scale = 0.933` tụt sâu sáng thứ Hai `01-09` và `OCC_RELEASE_COLD = 6.0 K` không bảo vệ khuếch đại 1 ca `resp_FP = -1.5028`). **Nghiệm thu đầy đủ 8.640 bước `development` trên Windows (`round-052-ml-graph-denoised-win`, nhánh `main`, cùng design và policy SHA-256 `3f3d4e02...`, 12/12 job, 0 lỗi, 0 fallback, official scorer `verified`):** B0 `0.015964632` → Responsive `0.015768915` → **R052 `0.015602627`**, giảm **`+2,2675%` so với B0** (`-0.000362005`, thắng 4/4, `worst_scenario_regression = 0,0`, `worst_relative_group_regression = 0,0`) và giảm **`+1,0545%` so với Responsive** (thắng 4/4: `fairbanks_1 +0,5339%` với `dProd -4.1967`, `phoenix_5 +1,9304%`, `denver_2 +2,6566%`, `atlanta_2 +1,9712%`; tổng 4 ca `E -18.85`, `C -23.15`, `Prod -4.4216` vs Responsive). Do không đạt ngưỡng mở `confirmation` đã chốt trong `stop` (`>= 2,8%` vs B0 và `>= 1,8%` vs Responsive), confirmation không mở (`0/10`), vòng đóng `inconclusive`, giữ nguyên `best_local = B0`, và đã xuất notebook offline thử nghiệm (`--better-than-b0`, `notebook_sha256: 5b113a5e...`). Trạng thái public Kaggle: chưa có. [Báo cáo R052 gốc](rounds/round-052-ml-graph-denoised/report.md) · [Báo cáo 8.640 bước R052](rounds/round-052-ml-graph-denoised-win/report.md) · [Quyết định](rounds/round-052-ml-graph-denoised-win/decision.json) · [Đối chiếu](rounds/round-052-ml-graph-denoised-win/validation.json) · [Notebook thử nghiệm](rounds/round-052-ml-graph-denoised-win/kaggle-b-r052-ml-graph-denoised-experimental.ipynb)

## Vòng 053 · Khiên xác nhận 2 bước khử nhiễu chống `resp_FP` + Co biên nghịch `1/count_now` + Sưởi sau cuối tuần Bắc Cực nhận biết khối nhiệt `mass` (nhánh `exp/053-ml-arctic-shield`)

`ResponsiveMLArcticShieldPolicy` (SHA-256 `805df1af...`) kế thừa nguyên hệ 3 mô hình ML nhân quả LOBO và lưới cơ sở 680 điểm (+ economizer) từ R052, bổ sung 3 lớp bảo vệ dài hạn khắc phục dứt điểm 2 nguồn rò rỉ `dProd` Ngày 6–30 phát hiện từ đối chứng 8.640 bước Colab của R051 (`+1,6667%` vs B0, `+0,4462%` vs Responsive) và X-ray 15 ngày R052: (1) giữ `OCC_RELEASE_COLD = 3.0 K` ở `t0` cho tập gán Responsive gốc, chỉ mở khóa `6.0 K` sau khi `t0+1` xác nhận bền trên cả tín hiệu gốc và tín hiệu đã khử nhiễu ML, đồng thời thu hồi ngay các xung nảy ngược; (2) co biên lạnh cuối chiều khi `count_now <= 6` (`4.0 K` Resp / `2.0 K` ML) theo quy luật khuếch đại phạt `1/count_now`; (3) mở rộng preheat nhận biết khối nhiệt `mass` tối đa `8.0 h` **chuyên biệt** cho sáng sau cuối tuần Bắc Cực đóng băng sâu (`cold_weather` + sau cuối tuần + `mass_gap_med > 5.0` hoặc `mass_gap_max > 6.5`, bỏ qua bộ hoãn theo AHU trong `_dispatch` khi đang hồi phục) trong khi giữ nguyên `lead_scale` kinh tế p95 trên mọi đêm thứ Ba–thứ Sáu và các khí hậu còn lại. Đạt **22/22 unit test**, **smoke 6/6** (`0` lỗi, `0` fallback). Sàng lọc vòng kín 6 ca 1.440 bước đạt **`+3,1757%` so với Responsive gốc** (`0.013730 -> 0.013294`, thắng **6/6 ca**, thoái lui tối đa **0,0000%**), vượt R051 **`+1,2654%`** (5 thắng, 1 hòa, 0 thua) và vượt R052 **`+0,2625%`** với `0` mâu thuẫn ML và tổng `dProd` dương (`+0.4062` tốt hơn Responsive: `fairbanks_1 +3,65%`, `phoenix_5 +2,82%`, `denver_2 +2,90%`, `atlanta_2 +8,64%`, `fairbanks_2 +2,38%`, `singapore_3 +2,74%`). Kiểm định dài hạn 12 ngày (3.456 bước) trên cả 2 ca mùa đông đạt **`fairbanks_1 +2,8891%` so với Responsive** (`0.053555 -> 0.052008`, thắng cả 3 thành phần: `E -4.65`, `C -9.86`, `Prod` giảm 77,1% từ `-5.29 -> -1.21`, **0 ML FP, 0 Resp FP**) và **`denver_2 +2,8698%` so với R051** (`0.004558 -> 0.004427`, `Prod` giảm 89,7%, **0 FP**). Sẵn sàng chạy `development` đủ 8.640 bước trên Google Colab và xuất notebook nộp Kaggle. [Báo cáo R053](rounds/round-053-ml-arctic-shield/report.md)
