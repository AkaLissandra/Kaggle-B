# Diễn giải chẩn đoán thermal-v1

Ngày 07/12/2026. Phân tích 151.800 mẫu và các predictor đã đóng băng. Không huấn luyện lại, không chạy thêm rollout, không thay baseline hoặc best_local.

## Phát hiện chính

Kết quả MLP tăng MAE validation 20,28% không đồng nghĩa model kém ở mọi chế độ. Khi tách theo action khí/coil đã áp dụng:

| Chế độ validation | Số mẫu | Tỷ trọng | MAE B0 (K) | MAE Ridge (K) | MAE MLP (K) |
|---|---:|---:|---:|---:|---:|
| Air cooling | 26.441 | 42,58% | 0,0048481 | 0,0054324 | **0,0042011** |
| Idle | 35.640 | 57,39% | 0,0034128 | **0,0028205** | 0,0053146 |
| Air warming | 19 | 0,03% | 0,0040281 | 0,0140623 | 0,0051636 |

MLP giảm MAE **13,35%** ở air cooling nhưng tăng **55,73%** ở idle. Nhóm idle đóng góp +0,00109148 K vào chênh MAE toàn ca; cooling bù lại −0,00027552 K. Ridge có chiều ngược lại: giảm 17,35% ở idle nhưng tăng 12,05% ở air cooling. Nhóm warming chỉ có 19 mẫu, chưa đủ để lựa chọn mô hình theo nhóm này. Ca validation không có mẫu coil heating nên chưa đánh giá chuyển giao sưởi tại đây.

Không lựa chọn một rule ghép Ridge/MLP từ chính ca này rồi báo đó là kết quả validation mới. Mô hình theo chế độ hoặc giảm correction lúc idle là giả thuyết có cơ chế để thử trong một design riêng.

## Feature shift chưa giải thích toàn bộ lỗi

Có **6,62%** mẫu validation có ít nhất một feature ngoài min/max toàn bộ train. Tuy nhiên, MLP vẫn tăng MAE **21,35%** trong nhóm nằm trong các khoảng train, so với tăng 11,16% ở nhóm ngoài khoảng. Vì vậy, chỉ kiểm tra khoảng feature không đủ để phát hiện sự suy giảm này.

Các chênh trung bình lớn nhất theo độ lệch chuẩn train là nhiệt độ zone (+0,730 std), chênh nhiệt khí cấp (+0,658 std), tải ước lượng trên diện tích (+0,585 std) và gain nhân diện tích (+0,538 std). Train có coil heating, trong khi ca validation này có công suất coil bằng 0 ở toàn bộ mẫu. Đây là khác biệt phân phối quan sát được; chưa chứng minh quan hệ nhân quả với lỗi MLP.

## Lỗi theo thời điểm và zone

MLP có MAE validation lớn nhất tại các giờ ra quyết định 05:00 (0,0107721 K), 03:00 (0,0083611 K) và 06:00 (0,0082005 K). Giờ 06:00 vẫn tốt hơn physics khoảng 14,95%, nên vị trí lỗi tuyệt đối lớn không đồng nghĩa với vị trí model làm tệ hơn baseline. Bảng đầy đủ theo giờ, episode-day, comfort-mode, support và zone có trong [groups.csv](outputs/diagnostics/groups.csv).

Clock được tính từ reset_timestamp + step index × 300 giây. Target cảm biến có độ trễ theo B0; không diễn giải clock này thành thời gian thu nhận cảm biến chính xác.

## Quyết định kế tiếp

[Thermal-v2](../thermal-v2/design.json) sẽ kiểm tra việc mở rộng dữ liệu từ một building/hai khí hậu lên hai building/năm khí hậu, giữ nguyên feature, horizon, fit-budget, seed và hyperparameter. Validation mở rộng sang năm ca của building 4. Đây vẫn là development; tập test building sinh mới được đặt trước và chưa mở.

Các mô hình v1 cần được đánh giá trên cùng dataset validation v2 để tách tác động của dữ liệu. Sau đó mới chọn một mô hình, khóa artifact và kiểm tra trên test. Chưa tích hợp predictor vào dispatch hoặc tuyên bố cải thiện điểm control.

![Feature shift và lỗi theo nhóm](outputs/diagnostics/diagnostics.png)

## Tái lập và kiểm tra

- [Spec chẩn đoán](diagnostics-spec.json) đã lưu trước khi phân tích.
- [Code](../../../research_lab/thermal_diagnostics.py), [JSON đầy đủ](outputs/diagnostics/diagnostics.json), [bảng feature shift](outputs/diagnostics/feature_shift.csv).
- Hash model/dataset khớp báo cáo v1; MAE, RMSE và P95 tái tạo trong sai số tuyệt đối 1e-12 K. Không có cặp step-zone trùng/thiếu.
- 31 test regression đã qua, bao gồm group metrics, clock wrap, tách chế độ và range thống kê chỉ từ train.
- Các mẫu zone-thời điểm tương quan; chưa thực hiện kiểm định độc lập, khoảng tin cậy hoặc thử nghiệm quy kết nguyên nhân.
