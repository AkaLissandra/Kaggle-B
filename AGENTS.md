# NeurIPS Smart Buildings

Khi người dùng yêu cầu **“Nghiên cứu vòng tiếp theo”**, hãy tự thực hiện đúng một vòng nghiên cứu trong repo này.

1. Đọc `README.md`, `research/protocol.md`, `research/state.json`, `research/backlog.md` và mục mới nhất trong `research/findings.md`. Chạy `python -m research_lab status` bằng môi trường đã thiết lập. Đồng bộ điểm của các submission còn chờ nếu có quyền đọc Kaggle.
2. Tiếp tục vòng của phiên này hoặc vòng người dùng chỉ định nếu còn dở. Nếu bắt đầu vòng mới, chọn một giả thuyết có đối chứng dựa trên số liệu hiện có, dùng vòng có ID riêng và lưu design trước khi sửa policy. Giữ `research/policies/b0.py` và `starter-kit/` làm mốc.
3. Viết biến thể rồi chạy smoke, development và confirmation khi có ứng viên đạt điều kiện. Dùng cặp kết quả cùng scenario và đủ 8.640 bước để nghiệm thu. Chốt ứng viên trước khi mở confirmation. Dùng các lệnh trong protocol để lưu kết quả, resume, quyết định và xuất notebook.
4. Xuất notebook offline cho mỗi ứng viên có local proxy thấp hơn B0 trên toàn bộ cặp development đã chốt bằng `python -m research_lab export <ROUND> --candidate <NAME> --better-than-b0`. Giữ ngưỡng development và confirmation của design khi quyết định promote.
5. Cập nhật `research/findings.md` và `research/backlog.md` bằng dữ liệu thật, kể cả kết quả âm hoặc chưa đủ bằng chứng. Báo giả thuyết, số scenario, local proxy, quyết định, trạng thái public score nếu có và đường dẫn bằng chứng. Dừng sau một vòng. Nếu hết ngân sách hoặc có lỗi ngoài khả năng xử lý, lưu tiến độ và câu lệnh tiếp tục.

Chỉ gửi notebook lên Kaggle khi nhóm đã bật tùy chọn nộp và thỏa các điều kiện trong README. Giữ kết quả nội bộ và thay đổi của các thành viên khác. Policy chạy qua giao diện hợp lệ ở mọi scenario, sử dụng metadata và quan sát có sẵn tại thời điểm quyết định.

Giữ lưới tìm kiếm cơ sở 680 điểm của V1 cho các policy dựa trên bộ điều phối V1, theo yêu cầu của nhóm.

Khi xuất notebook mới, dùng `--output` để đặt tên dạng `kaggle-b-rNNN-ten-phuong-phap.ipynb`. Thêm hậu tố `-experimental` nếu ứng viên chưa đạt ngưỡng đề xuất nộp. Đánh dấu bản sao của notebook nhóm đã nộp bằng tiền tố `reference-` và hậu tố `-already-submitted`. Chỉ dùng các bản tham chiếu để đối chứng và phát triển.
