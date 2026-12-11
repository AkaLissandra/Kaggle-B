# Vòng 015 · Phân bổ nhiệt theo vùng vào đầu giờ

Đã chạy **18 cửa sổ ghép cặp, mỗi cửa sổ 12 bước**, trên Codex Cloud. Hai biến thể tính khả năng giữ nhiệt trong 30 phút từ mô hình cân bằng nhiệt của V1. `heat-buffer` giảm phần sưởi dành cho biên dự phòng ở vùng có thể tự giữ nhiệt. `heat-redistribution` cấp một phần nhu cầu tiết kiệm được cho vùng dễ hụt nhiệt trên cùng AHU. [Thiết kế](design.json)

| Ca | Mức tăng reward của heat-buffer | Mức tăng reward của heat-redistribution |
| --- | ---: | ---: |
| Fairbanks-1 | 0,001587% | 0,000414% |
| Fairbanks-2 | 0,008492% | 0,002487% |
| Denver-2 | 0,006383% | 0,002795% |

Các phần trăm dùng tổng reward ghép cặp của V1 trong các cửa sổ trên từng ca. Ngưỡng mở development là tăng reward từ 0,02% ở ít nhất hai ca. Cả hai biến thể đạt 0/3. `heat-buffer` giảm đích sưởi ở 210 lượt vùng-bước. `heat-redistribution` tăng đích ở 339 lượt vùng-bước, với mức tăng reward thấp hơn `heat-buffer` ở cả ba ca. [Dữ liệu từng cửa sổ](snapshot-screen.json)

Tất cả 18 nhánh V1 sao chép khớp action, observation, reward và các thành phần reward của quỹ đạo V1 gốc. Lần thử kỹ thuật ban đầu dùng fork và bị kiểm tra replay bác do trạng thái ngẫu nhiên của Numba thay đổi. Lần đo giữ nguyên factorization chỉ đọc và sao chép phần trạng thái còn lại, rồi lưu và khôi phục trạng thái ngẫu nhiên khi chạy mỗi nhánh. Cả 22 test sẵn có của repo qua. [Mã đo](experiment.py)

Vòng đóng `inconclusive` ở chẩn đoán. Development 0/3 cặp, confirmation 0/10 cặp. Ứng viên chưa có local proxy theo episode đầy đủ hay điểm Kaggle. [Quyết định](decision.json)
