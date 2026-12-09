# Vòng round-012-joint-cooling

Quyết định `inconclusive`. Chẩn đoán không đạt ngưỡng mở development. B0 vẫn là `best_local`. [Quyết định](decision.json)

| Giai đoạn | Scenario hoàn tất | Số bước mỗi episode |
| --- | ---: | --- |
| Smoke | 2/2 cặp | 288 |
| Chẩn đoán trên quỹ đạo V1 | 3/3 | 1.152 |
| Development | 0/6 cặp | 8.640 dự kiến |
| Confirmation | 0/10 cặp | 8.640 dự kiến |

Giả thuyết là điều chỉnh đồng thời nhiệt độ gió cấp và lưu lượng vùng quanh lệnh làm lạnh cơ học của V1 sẽ giảm tổng chi phí dự báo, đồng thời giảm local proxy so với V1 và ít nhất 1% so với B0. Ứng viên thử nhiệt độ lệch 0,5 hoặc 1 K, các mức áp suất lân cận và lưu lượng tính lại cho từng vùng. Tỷ lệ hồi lưu lấy từ lệnh V1. Hai cặp smoke Atlanta-2 và Denver-2 qua đủ 288 bước, mọi action hợp lệ và không có action dự phòng do lỗi. Cả hai cửa sổ smoke có 0 lượt làm lạnh cơ học ở điểm lưới thường. [Design](design.json) · [Manifest](manifest.json)

Trong chẩn đoán, môi trường thực thi lệnh V1 và ứng viên chỉ chấm các lệnh thay thế ở cùng trạng thái. Ngưỡng mở development là ít nhất 2 ca có từ 10 lượt cải thiện và tổng chi phí thiết bị có trọng số giảm từ 0,1%. Cả ba ca đủ 1.152 bước, mọi action hợp lệ và không có action dự phòng do lỗi. [Chẩn đoán](shadow-screen.json)

| Scenario | Lượt V1 làm lạnh cơ học | Lượt có lệnh tốt hơn theo mô hình | Mức giảm chi phí dự báo |
| --- | ---: | ---: | ---: |
| Atlanta-2 | 0 | 0 | — |
| Phoenix-5 | 1.992 | 4 | 0,0000925% |
| Singapore-3 | 2.952 | 250 | 0,00663% |

Trong 254 lượt được chọn theo mô hình, nhiệt độ gió cấp tăng 142 lần và giảm 112 lần. Cả 254 lượt giữ áp suất V1 và thay đổi lưu lượng vùng. Điện làm lạnh dự báo giảm 0,11847 kWh, điện quạt dự báo tăng 0,00994 kWh và nhiệt sưởi lại giữ nguyên. Mức tăng độ lệch tiện nghi dự báo lớn nhất là 5,68 × 10⁻¹⁴ K. Cửa sổ Atlanta không đủ dữ liệu để đánh giá cơ hội làm lạnh tại ca này. [Kết quả chi tiết](shadow-screen.json)

Vòng chưa có local proxy của ứng viên vì chưa chạy cặp 8.640 bước. Confirmation chưa mở và ứng viên chưa có public score. Sổ Kaggle không có submission đang chờ. Điểm 0.00952 của V1 có nguồn `team_reported` và chưa có submission ref để xác minh. [Hồ sơ điểm V1](../round-009-flow-matched-dispatch/public-score.json)
