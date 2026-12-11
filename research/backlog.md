# Giả thuyết cần kiểm tra

Mục tiêu public mới của nhóm là **≤ 0.00930**. Notebook `0.00939.ipynb` (`ResponsiveDispatchPolicy`) được nhóm báo đạt **0.00939**, còn cao hơn mục tiêu mới 0.00009; nguồn `team_reported`, chưa có submission ref/version để xác minh qua Kaggle CLI. SHA-256 notebook `1adef4c97a4b75229b8540ca44a6469c963a9abd967c3d18cc2e2c3c6eb48e0d`, policy `d99a473268e519806713c64e0df465e74cbfd43509c42150da35738a20a5cb71`. [Hồ sơ điểm](rounds/public-responsive-dispatch/public-score.json) · [Notebook](../0.00939.ipynb). Vòng 14 bác ablation tắt occupancy release khi dùng flow-matched dispatch; 6/6 ca development thua B0, proxy xấu hơn 0,41541%. Không lặp lại ablation này. Vòng `r-20261209-160402-baefc881` vẫn đang hoạt động; không tự ý tiếp quản.

`flow-matched-dispatch` V1 của vòng 009 từng đạt public score **0.00952** (hạng **274** theo báo cáo ngày 10/12/2026). Nguồn các cell trong notebook nhóm cung cấp khớp bản xuất vòng 009. Đo các biến thể phát triển từ V1 theo cặp trên cùng scenario đủ 8.640 bước và dùng B0 làm mốc nghiệm thu local. Vòng 12 cho phép đổi lưu lượng vùng và xét các mức áp suất lân cận. Chẩn đoán chỉ tìm được mức giảm chi phí dự báo cao nhất 0,00663% trong ba ca. [Hồ sơ điểm public](rounds/round-009-flow-matched-dispatch/public-score.json) · [Vòng 12](rounds/round-012-joint-cooling/shadow-screen.json)

| Ưu tiên | Giả thuyết | Bằng chứng cần tìm trước khi thử | Tác động kỳ vọng | Chi phí dự kiến |
| --- | --- | --- | --- | --- |
| 1 | Điều khiển dự báo (MPC) chọn thời điểm và mức hồi nhiệt, dùng dispatch của V1 để thực thi. | Đo sai số nhiệt độ theo vùng sau 30, 60 và 120 phút trên các buổi sáng chưa dùng để hiệu chỉnh. Sau đó đối chiếu lịch dự báo và lịch V1 trong nhiều ngày liên tiếp, có cả các ca thiếu nhiệt đầu giờ và ca ấm. Theo dõi phạt tiện nghi khi có người, năng lượng, carbon và thời gian chạy thiết bị. | Tìm phần tiết kiệm từ việc đổi cả lịch vận hành và lượng nhiệt cần cấp. Dùng kết quả để quyết định có thay luôn tầng dispatch hay không. | Bắt đầu bằng mô hình nhiệt bậc thấp và một số lịch khả thi cho mỗi AHU. Chạy ghép cặp nhiều ngày trước khi chọn ứng viên cho episode đầy đủ. |
| 2 | Học bộ chọn chế độ nếu trạng thái quan sát được dự báo hành động nào có lợi qua nhiều ngày. | So các lịch hoặc chế độ từ cùng trạng thái ban đầu, giữ vòng phản hồi của bộ điều khiển trong phép đo, tách tòa nhà và cửa sổ thời tiết khi kiểm tra. | Chọn lịch theo nhiệt tích trữ, tải và sai số dự báo thay vì áp cùng một nhịp sưởi cho mọi ngày. | Dùng các lượt mô phỏng ghép cặp để tạo nhãn, rồi đánh giá so với lịch cố định trên episode đầy đủ. |
| 3 | Đo lợi ích theo reward của việc giữ hay nới dải nhiệt theo vùng vào cuối giờ. | Chạy các cặp từ cùng trạng thái V1 ở Denver-8, Fairbanks-1 và một tòa nhà development khác. Đo tiện nghi cả ở vùng được đổi và vùng lân cận, cùng năng lượng và carbon. | Tìm quyết định có lợi lặp lại trên nhiều ca để làm nhãn huấn luyện. | Chạy các cửa sổ ghép cặp trước khi chọn model hoặc chạy episode đầy đủ. |

Mô hình MPC ban đầu có thể dùng nhiệt độ không khí và nhiệt tích trữ trong kết cấu cho mỗi vùng, hiệu chỉnh từ nhiệt độ quan sát và lịch sử lệnh. Dùng metadata, lịch tiện nghi và lịch sử quan sát được phép tại thời điểm ra quyết định. So lợi ích của lịch mới với V1 và B0 khi chạy đủ 8.640 bước. Vòng 017 đã cho thấy việc đo một cửa sổ riêng lẻ bỏ sót chi phí sưởi tăng ở các buổi sáng tiếp theo. [Vòng 017](rounds/round-017-cloud-heating-lookahead/report.md) · [Vòng 018](rounds/round-018-cloud-early-heating/report.md)

## Hướng đã thử

**Giảm nhịp sưởi ở 30 phút đầu, hồi nhiệt theo nhịp chuẩn trong giờ cuối.** Vòng 019 đo lại policy vòng 018 với B0 trên sáu ca đủ 8.640 bước. Local proxy giảm 0,3186%, thắng 5/6 ca và thoái lui 0,0054% tại Singapore-3. Đã xuất notebook offline theo hash đã đo. Vòng dừng ở development vì mức giảm dưới 1%. Ưu tiên kiểm tra lịch dự báo nhiều giờ trên V1 trước khi thử thêm các hệ số nhịp sưởi cố định. [Vòng 019](rounds/round-019-cloud-early-heating-b0/report.md)

**Giảm sưởi trong giờ đầu khi bộ đếm liên tục ghi nhận tòa nhà trống.** Vòng 16 giảm proxy 0,184% so với B0 và 0,080% so với V1 trên ba ca đầy đủ. Quy tắc cải thiện cả hai ca Fairbanks so với V1 và hòa Denver-2. Mức giảm dưới ngưỡng confirmation 1%, đã xuất notebook để chấm Kaggle thủ công. [Vòng 16](rounds/round-016-cloud-empty-morning-heat/report.md)

**Giảm biên sưởi ở vùng dự báo tự giữ nhiệt và cấp lại phần nhiệt tiết kiệm.** Vòng 15 đo 18 cửa sổ 60 phút từ cùng trạng thái V1. Reward tăng cao nhất 0,00849%, dưới ngưỡng chẩn đoán, nên vòng dừng trước development. [Vòng 15](rounds/round-015-cloud-morning-heat/report.md)

**Phân loại occupancy theo vùng gần biên tiện nghi.** Vòng 13 có 0/16.093 lượt vùng còn người trong nhóm V1 đã nới dải ở bốn ca train. Vòng 14 fit logistic trên các vùng V1 vẫn giữ tiện nghi. Precision trên hai ca holdout đạt 55,09% và 62,63%, dưới ngưỡng 95%. Cả hai vòng dừng trước đánh giá điều khiển. [Vòng 13](rounds/round-013-cloud-occupancy-risk/report.md) · [Vòng 14](rounds/round-014-cloud-vacancy/report.md)

**Điều chỉnh đồng thời nhiệt độ gió cấp và lưu lượng từng vùng.** Vòng 12 xét 4.944 lượt làm lạnh cơ học trên quỹ đạo V1 trong mẫu 1.152 bước mỗi ca. Phoenix-5 và Singapore-3 giảm chi phí dự báo lần lượt 0,0000925% và 0,00663%. Mẫu Atlanta-2 có 0 lượt làm lạnh cơ học. Có 0/3 ca đạt ngưỡng mở development, vòng đóng `inconclusive` và chưa có local proxy. Chỉ thử lại nếu chẩn đoán trên nhiều cửa sổ có làm lạnh cơ học cho thấy mức tiết kiệm đáng kể sau khi tính điện quạt, điện làm lạnh và nhiệt sưởi lại. [Quyết định](rounds/round-012-joint-cooling/decision.json) · [Chẩn đoán](rounds/round-012-joint-cooling/shadow-screen.json)

**Tinh chỉnh nhiệt độ gió cấp và tỷ lệ hồi lưu khi giữ lưu lượng và áp suất.** Vòng 11 kiểm tra 36.829 lượt làm lạnh cơ học ở điểm lưới thường trên sáu ca đủ 8.640 bước. Policy không tăng nhiệt độ cấp ở lượt nào và chỉ tăng gió ngoài ở ba lượt tại Fairbanks-2, với tổng mức giảm điện làm lạnh dự báo 0,00002665 kWh. Proxy giảm 0,10388% so với B0 và giảm 9,61 × 10⁻¹³ so với V1. Vòng bị bác ở development. Chỉ thử lại quy tắc giữ lưu lượng nếu tìm thấy biên nhiệt độ cấp hoặc tỷ lệ hồi lưu khả thi tạo mức tiết kiệm đáng kể trên nhiều ca. [Quyết định](rounds/round-011-supply-refinement/decision.json) · [Chẩn đoán](rounds/round-011-supply-refinement/validation.json)

**Tính tỷ lệ hồi lưu từ lưu lượng tại nhiệt độ cấp mục tiêu.** Vòng 10 chọn điểm mới 32 lần trong 117.358 lượt AHU bật. Trên sáu ca development, proxy giảm 0,10326% so với B0 và tăng 0,00062% so với V1. Denver tăng 0,01661% so với V1 và Singapore hòa. Sai lệch gió trộn của các điểm V1 đã chọn trong mẫu chẩn đoán không quá 0,001405 K. Chỉ thử lại phép hiệu chỉnh này nếu tìm được sai lệch hoặc tải làm lạnh đáng kể trong nhiều ca development. [Quyết định](rounds/round-010-exact-economizer/decision.json) · [Chẩn đoán](rounds/round-010-exact-economizer/validation.json)

**Dự báo gió hồi theo phương án và bổ sung điểm economizer, áp suất.** Proxy development giảm 0,10388% so với B0 trên sáu ca, thắng 5/6 và ở dưới ngưỡng mở confirmation 1%. Mức giảm xuất hiện ở cả các ca sưởi và làm lạnh. Notebook V1 có public score **0.00952** theo ảnh Kaggle do nhóm cung cấp, thấp hơn mốc B0 **0.00001**. [Kết quả](rounds/round-009-flow-matched-dispatch/decision.json) · [Chẩn đoán](rounds/round-009-flow-matched-dispatch/validation.json) · [Hồ sơ điểm public](rounds/round-009-flow-matched-dispatch/public-score.json)

**Đổi giới hạn thời gian sưởi đón giờ làm.** Vòng 7 rút giới hạn từ 3 xuống 2,5 giờ. Hai ca Fairbanks cho kết quả trái chiều, proxy trung bình giảm 0,04566%. Vòng 8 cho phép nới giới hạn lên 3,5 giờ nếu bộ điều khiển thích nghi yêu cầu. Fairbanks-1 giảm 0,05076%, Atlanta hòa. Cần đo trên nhiều ca lạnh trước khi đề xuất đổi B0. [Vòng 7](rounds/round-007-morning-preheat/validation.json) · [Vòng 8](rounds/round-008-guarded-hvac/validation.json)

**Điều chỉnh nhiệt độ nước theo tải khi trời ôn hòa.** Vòng 8 dùng ngưỡng nhiệt ngoài trời lọc 286,15 K và giới hạn tải bơm. Atlanta cải thiện 0,28045%, Fairbanks hòa vì không kích hoạt. Cần kiểm tra nhiều cửa sổ ôn hòa, đặc biệt các ca có sưởi buổi sáng, trước khi dùng cho đối chứng. [Vòng 8](rounds/round-008-guarded-hvac/validation.json)

**Hạ nhiệt nước có điều kiện sau giờ phục hồi.** Vòng 6 giới hạn setpoint ở 315 K khi thời tiết ôn hòa và tải bơm dự báo thấp. Trên hai ca Atlanta và Denver đã dùng chẩn đoán, proxy trung bình tăng 0,00384%. Chỉ thử lại khi phân tích được phần điện bơm và nhiệt nạp bồn theo cửa sổ có tải nhẹ. [Vòng 6](rounds/round-006-water-hold/validation.json)

**Tính điện bơm trong dispatch và điều chỉnh nhiệt độ nước theo tải.** Vòng 5 đo 6 ca thuộc 5 trạm thời tiết. Proxy tăng 0,00062% khi thêm chi phí bơm và tăng 0,02803% khi thêm cả nhiệt độ nước động. Nhiệt độ động thắng ở Atlanta nhưng thoái lui nhiều nhất ở Denver, trong đó phần lớn mức giảm reward theo giờ tập trung lúc 05:00–05:59. Vòng 6 kiểm tra quy tắc giới hạn hạ nhiệt nước trong tải nhẹ, sau giai đoạn phục hồi đầu giờ. [Vòng 5](rounds/round-005-manual-hydronics/validation.json) · [Design vòng 6](rounds/round-006-water-hold/design.json)

**Ước tính nhiệt độ nước nóng khi thiếu cảm biến.** Vòng 4 bác ứng viên sau 20 cặp development với 6 worker. Cả 20 ca hòa và local proxy chênh 0%. Metadata lúc chạy cung cấp số đo trực tiếp ở cả 172.800 bước development, nên nhánh ước tính không kích hoạt. Chỉ thử lại trên một tập hợp lệ có ca thực sự thiếu cảm biến, sau khi kiểm tra các trường observation tại interface lúc chạy và xác nhận nhánh ước tính được sử dụng trong smoke. [Báo cáo](rounds/round-004-water-temperature-observer/report.md) · [Chẩn đoán](rounds/round-004-water-temperature-observer/validation.json)

**Siết ngưỡng gán lượt rời đi theo vùng.** Vòng 3 bác ngưỡng cố định 0,25 người sau 20 cặp development. Local proxy tăng 0,06976% và ứng viên thua 19/20 ca. Số lượt vùng-bước nhả comfort giảm 15,59%. Phạt tiện nghi giảm khi cộng trên 20 ca, với phần giảm tập trung ở một ca Denver, trong khi chi phí năng lượng và phát thải tăng. Chỉ thử lại biến thể ngưỡng khi có bằng chứng về điều kiện quan sát được giúp nhận ra các ca có lợi trên nhiều tòa nhà. [Báo cáo](rounds/round-003-occupancy-confidence/report.md) · [Chẩn đoán](rounds/round-003-occupancy-confidence/validation.json)

**Hysteresis cho điểm vận hành AHU.** Vòng 2 bác ứng viên sau 20 cặp development. Local proxy tăng 0,01683%. Có 14.539 lượt giữ điểm khi AHU bật và 0 lượt giữ khi tắt. Ca Atlanta có chuỗi lệnh đối chiếu ghi số lần đổi bật/tắt trong vòng 15 phút tăng 21 → 24. Chỉ thử lại khi có số đo trên nhiều ca cho thấy những lần bật/tắt ngắn ở tải ổn định đóng góp đáng kể vào chi phí và xác định được những bước có thể giữ lệnh cũ mà vẫn đạt tiện nghi. [Báo cáo](rounds/round-002-ahu-hysteresis/report.md) · [Chẩn đoán](rounds/round-002-ahu-hysteresis/validation.json)

**Khởi động sưởi theo tốc độ hồi nhiệt từng vùng.** Vòng 1 bác ứng viên sau 20 cặp development. Local proxy tăng 0,03088%. Nhánh thích nghi kích hoạt ở 2/4 ca Fairbanks. Trong ca Fairbanks thoái lui nhiều nhất, phạt năng lượng và carbon trước giờ làm giảm nhẹ, đồng thời phạt tiện nghi đầu giờ tăng. Chỉ thử lại khi có số đo sai số dự báo giờ đạt tiện nghi theo vùng trong các buổi sáng lạnh và bằng chứng rằng thay đổi thời điểm sưởi có hiệu lực trên nhiều ca hơn. [Kết quả vòng 1](rounds/round-001-zone-recovery/report.md)

Số đo ban đầu và giới hạn của từng ca nằm trong [findings](findings.md).

## Sau vòng 020

Kiểm tra sai số một phía ở các vùng lạnh nhất ngay đầu giờ có người. Đối chiếu lịch MPC với lịch V1 trên các buổi sáng độc lập, rồi thử dự phòng thời gian hồi nhiệt dựa trên phân vị sai số nếu phạt tiện nghi tập trung vào các vùng dự báo quá ấm. [Vòng 020](rounds/round-020-predictive-recovery/report.md)

## Hiệu chỉnh theo scorer và dữ liệu phản hồi

- Từ công thức chuẩn hóa và giá mặc định của ca Fairbanks-1 công khai, tác động biên của 1 W điện tương đương 1,81–2,35 W gas tùy giờ và tháng. Với một vùng có 1/39 số người, khi lệch nhiệt nằm trong đoạn tuyến tính 5 K, phạt tiện nghi tương đương khoảng 10,8–12,1 kW gas cho mỗi K. Tỷ lệ người và công suất chuẩn hóa thay đổi theo vùng và tòa nhà. Đo độ lệch thực khi có người trước khi đổi biên nhiệt hoặc hệ số phạt toàn bộ. [Mã scorer](../starter-kit/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py) · [Cấu hình Fairbanks-1](../starter-kit/smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin)
- Đối chiếu sai số nhiệt có dấu ở vùng lạnh nhất và theo giờ. Thử hồ sơ tải theo giờ khi có sai số lặp lại qua ngày. Đánh giá riêng tác động của tốc độ thích nghi trong 48 bước đầu.
- Huấn luyện lại Lookahead khi có nhãn reward ghép cặp qua nhiều ngày, tách tòa nhà ở tập kiểm tra và đưa lựa chọn giữ V1 vào tập hành động. Đo đầy đủ khi thay các mốc kích hoạt vì vòng 017 đã cho thấy tác động qua nhiều ngày. [Vòng 017](rounds/round-017-cloud-heating-lookahead/report.md)
- Đo nhả dải nhiệt khi vùng còn người bằng occupancy của simulator trong khâu đánh giá. Dùng số lượt nhả và `shortfall_k` để định vị bước cần đọc. Với economizer, tìm cụm timestep còn làm lạnh cơ học và có biên khả thi cho gió ngoài trước khi tăng mật độ lưới. [Vòng 003](rounds/round-003-occupancy-confidence/report.md) · [Vòng 012](rounds/round-012-joint-cooling/report.md)

## Sau vòng 021

Bộ tối ưu mới thua V1 1,866% trên bốn ca đủ tháng. Giữ V1 làm đối chứng cho kiến trúc lai với dự báo phần tải nhiệt chưa giải thích được ở chân trời 1–3 giờ. Đo Ridge trên tòa nhà và khoảng thời gian tách khỏi tập huấn luyện trước khi đưa dự báo vào bộ chọn lịch sưởi. Nếu thử chấm lệnh AHU qua 3–6 bước, đo riêng giá trị của chân trời dự báo và phần phạt đổi trạng thái, đồng thời ghi số lần bật/tắt và thay đổi áp suất. [Vòng 021](rounds/round-021-constrained-dispatch/report.md) · [Vòng 002](rounds/round-002-ahu-hysteresis/report.md)

## Sau vòng 022

Trọng số tiện nghi suy ra từ giả định phân đều số người gây kết quả xấu tại hai ca Fairbanks. Ưu tiên đo sai số theo vùng lạnh nhất trong các bước có người, rồi thử dự báo tải trên V1 với biên tiện nghi đối chứng. Khi đánh giá lại hệ số điện, thay riêng hệ số điện để xác định đóng góp của nó. Giữ lưới cơ sở 680 điểm. [Vòng 022](rounds/round-022-scorer-weights/report.md)

## Sau vòng 028

Responsive gốc do nhóm gửi là mốc public 0.00939. Giảm thêm biên tiện nghi khi ấm có lợi nhẹ ở development nhưng làm xấu phần lớn điểm tại Phoenix-3 trên tòa nhà giữ lại. Chi phí và phát thải tại ca đó chỉ thay đổi rất nhỏ. Thử dự phòng làm mát theo tải ở ca nóng development với Responsive làm đối chứng. [Vòng 028](rounds/round-028-responsive-climate/report.md)

**Áp suất quạt thấp với cùng lưu lượng.** Vòng 031 tính lại áp suất trước khi xếp hạng các phương án. Ba ca giảm nhẹ nhưng Fairbanks-1 thoái lui. Kiểm tra riêng việc đổi áp suất và van gió sau khi Responsive chọn phương án để đo hiệu quả khi giữ nguyên quyết định nhiệt. [Vòng 031](rounds/round-031-responsive-pressure-reset/report.md)

**Dùng hạ áp sau dispatch khi cần giữ quỹ đạo nhiệt.** Vòng 032 thắng bốn ca đủ tháng trước Responsive, giảm proxy 0,0567%. Có thể giữ quy tắc này độc lập để ghép với một ứng viên có hiệu quả lớn hơn. Vòng 031 đã cho thấy đổi thứ tự lựa chọn dispatch từ chi phí áp suất có thể làm Fairbanks thoái lui. [Vòng 032](rounds/round-032-responsive-pressure-trim/report.md)

**Gán từng phần lượt rời đi.** R036 qua đối chiếu nhãn sát biên và cải thiện cả hai ca Fairbanks, với mức giảm trung bình bốn ca 0,197209%. Đo riêng phương án ghép với hạ áp sau dispatch của R032 để kiểm tra lợi ích tích lũy. [Vòng 036](rounds/round-036-responsive-partial-departures/report.md)

**Gán vùng trống qua cả tháng.** R037 cho thấy kiểm tra 1.440 bước của R036 còn bỏ sót tình huống làm tiện nghi xấu đi tại Denver-2 và Fairbanks-1. Một mô hình gán sự kiện tiếp theo cần được đánh giá theo tòa nhà giữ lại và đối chiếu cả lượt vùng-bước gần biên nhiệt trong episode đủ tháng. [Vòng 037](rounds/round-037-responsive-vacancy-pressure/report.md)

## Sau vòng 052 (ưu tiên cao nhất — nhánh ML + vật lý)

- **Ưu tiên 1 — Nghiệm thu `development` đủ 8.640 bước cho R052** (`round-052-ml-graph-denoised` trên nhánh `exp/052-ml-graph-denoised`): chạy 12 job ghép cặp B0, Responsive gốc và `ml-graph-denoised` trên Google Colab CPU High-RAM (`--workers 8`, ~15–20 phút). Kiểm tra đặc biệt độ ổn định của điểm cân bằng `lead_scale` p95 qua đủ 30 ngày trên `fairbanks_1` và `denver_2`, xuất notebook offline (`--better-than-b0`) và mở `confirmation` 10 ca (`building_train_7`/`_8`) nếu vượt cổng (`>= 2,8%` vs B0 và `>= 1,8%` vs Responsive). [Báo cáo R052](rounds/round-052-ml-graph-denoised/report.md)
- **Ưu tiên 2 — Đối chiếu song song kết quả 8.640 bước của R051** (`exp/051-ml-twostage-occupancy`) và **R040** (`exp/040-ml-hybrid-dispatch`) để tách rạch ròi đóng góp dài hạn của nhánh 3-mô-hình ML và nhánh `lead_scale` p95.
- **Các hướng đã kiểm chứng vòng kín và bác bỏ (không lặp lại):**
  - Phiên R038–R051: deadband pulse-coast (`k=2`, `-10,6%` đến `-19,4%`); `tou_precool` (`-17,4%`); sưởi sớm mục tiêu đầy đủ cho vùng nghẽn công suất (`-5,26%` đến `-6,10%`); tinh chỉnh liên tục SAT sau dispatch (`-0,195%`); siết biên tiện nghi bằng ML dư nhiệt (`-0,083%`); gán chặn trên người đến buổi sáng (`arr_gbdt`/`cap1_zero_mask`); hoãn sưởi vùng ấm `0.55 K/step`; xả bồn sớm 16:00 + nâng `ML_RELEASE_COLD = 6.0`; huấn luyện GBDT không lọc `hour < 19`.
  - Phiên R052: hồi quy tải nền rỗng chậm (`empty-baseline` / `midday-drop`, `recall@1%FP < 1%` do quán tính khối nhiệt); ép cứng ngưỡng `persist2_den >= 0.50` (cắt nhầm TP làm mát ở `phoenix_5`); trọng số phạt `3×` lên mẫu âm gần biên (làm lệch hiệu chuẩn xác suất GBDT so với unweighted); nén sớm `sig` ở `n >= 2` (gây FP trên Ngày 2 `fairbanks_2`); tăng `lead_scale` nhanh hơn (`×1.66`, gây lỗ `-1,42%` ở `fairbanks_1` và `-0,85%` ở `fairbanks_2`); áp dụng giảm `lead_scale` p95 cho ngày nóng `>= 285 K` (gây `-0,138%` ở `phoenix_5`); hạ ngưỡng bơm tăng boiler xuống `1.2 bar` (tăng nhẹ gas cuối ngày ở `fairbanks_1`); nâng biên lạnh ML lên `6 K` / Responsive lên `8 K` (`-0,102%` ở `fairbanks_1`).



