# Thiết kế thermal-v2: mở rộng độ phủ dữ liệu

Trạng thái ngày 07/12/2026: **đã chốt thiết kế và kiểm tra cohort; chưa thu thập hoặc train v2**. Không chạy thêm rollout nặng khi agent reward-dispatch đang làm trên cùng máy.

## Bằng chứng từ v1

[Chẩn đoán](../thermal-v1/outputs/diagnostics/REPORT.md) cho thấy MLP giảm MAE 13,35% ở nhóm `air_cooling`, nhưng tăng 55,73% ở nhóm `idle` (57,39% mẫu validation). MLP cũng tăng lỗi trong nhóm nằm trong khoảng feature train; tỷ lệ ngoài khoảng chỉ 6,62%. Chưa thể kết luận nguyên nhân chỉ là ngoại suy hoặc thiếu epoch.

V2 kiểm tra một thay đổi: train trên **2 building × 5 khí hậu** thay cho một building với hai ca nóng/lạnh. Validation là **5 ca của building 4**. Cấu hình Ridge/MLP, 13 feature, seed, số mẫu fit 30.000 và horizon 1.152 bước đều giữ nguyên để so sánh tác động của độ phủ dữ liệu. Mẫu được chọn không hoàn lại bằng seed giống v1; việc thay cohort làm thay danh tính các mẫu fit.

Danh sách cụ thể và gate nằm trong [design.json](design.json). Đã kiểm tra các file input của 10 ca train và 5 ca validation, building không trùng và cửa sổ thời tiết không chồng lấn. Không đọc thêm score của cohort trong bước preflight này.

## Điều kiện thực thi

1. Chạy lại doctor và kiểm tra provenance ngay trước khi chạy; một worker trên máy hiện tại.
2. Thu thập dataset theo design và train các model đã chốt bằng pipeline hiện có.
3. Đánh giá cả model v2 và model v1 đã đóng băng trên **cùng** dataset validation v2 để làm ablation độ phủ dữ liệu. Hook so sánh model cũ cần được bổ sung trước khi nghiệm thu v2; kết quả train mặc định của thermal.py chưa tự thực hiện phần này.
4. Chạy diagnostics để review gate theo mode. Gate trung bình giảm MAE 5% được pipeline kiểm tra; gate thoái lui theo mode trong design cần được review riêng.
5. Chỉ sau khi chọn và khóa model mới sinh tập test đã đặt trước. Chưa có test score ở giai đoạn này.

Không tự chọn kết hợp Ridge cho idle và MLP cho cooling từ chính validation v1 rồi gọi đó là cải tiến đã xác nhận. Mô hình theo chế độ là giả thuyết tiếp theo, cần design và tập đánh giá riêng.

## Giới hạn và bàn giao

Các building đã có baseline B0 được xem trước đây nên cohort này vẫn là development. Hai building sinh mới được dự kiến chọn theo seed 1301–1304; cần kiểm tra lại va chạm seed và xác nhận tách cửa sổ thời tiết trước khi tạo test. Tập test chỉ mở sau khi đóng băng một model.

Không sửa B0, starter kit hoặc state của agent reward-dispatch. [Kế hoạch đối chiếu hai hướng](../../coordination/integration-plan.md) quy định cách đo riêng và đo kết hợp bằng rollout control đầy đủ.
