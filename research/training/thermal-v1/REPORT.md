# Pilot huấn luyện mô hình nhiệt thermal-v1

Ngày 07/12/2026. Đã hoàn tất một pilot dự báo; chưa có ứng viên điều khiển mới.

Đã có bước tiếp theo: [chẩn đoán theo chế độ/zone/thời điểm](DIAGNOSTICS.md) và [thiết kế thermal-v2](../thermal-v2/README.md). V2 chưa train.

## Mục tiêu và đối chứng

Giữ nguyên `HeatBalanceDispatchPolicy` (B0), dùng phương trình observer của B0 làm baseline dự báo và train model sửa sai số còn lại. Đây là bước đầu để có mô hình được huấn luyện thực sự cho bài tập. Giả thuyết và ngưỡng giảm MAE validation ít nhất 5% được chốt trong [design.json](design.json) trước khi triển khai.

Bổ sung persistence (giữ nguyên nhiệt độ lần trước) làm mốc dự báo đơn giản. Điểm local điều khiển của B0 trên 30 ca không phải MAE nhiệt độ trong báo cáo này.

## Dữ liệu và căn chỉnh nhãn

| Split | Scenario | Số zone | Số bước | Số mẫu |
|---|---|---:|---:|---:|
| Train | building_train_1/fairbanks_1 | 39 | 1.152 | 44.850 |
| Train | building_train_1/singapore_8 | 39 | 1.152 | 44.850 |
| Validation | building_train_4/atlanta_5 | 54 | 1.152 | 62.100 |
| Tổng | | | 3.456 | 151.800 |

Hai bước đầu chưa đủ lịch sử nên không sinh nhãn. Mẫu được ghi từ chỉ số bước 2 đến 1.151; toàn bộ zone của một scenario thuộc cùng split. Không có mẫu bị loại vì cảm biến đích không hợp lệ. Ca Fairbanks có 313 bước occupied, ca Singapore có 469 bước occupied, nên dữ liệu bao gồm hoạt động có người sử dụng.

Collector dùng đúng action trễ `applied[-2]`. Feature được lấy trước khi observer cập nhật load, gain và noise bằng nhãn mới. Mười ba feature gồm nhiệt độ trước, biến thiên dự báo vật lý, chênh nhiệt khối nhiệt, gain chuẩn hóa diện tích, tải, tải theo mode, lưu lượng nhiệt của khí cấp, chênh nhiệt khí cấp, công suất coil, hệ số liên kết khối nhiệt, diện tích, noise và mode comfort. Building ID/weather ID/seed không phải feature. Chỉ số zone và bước chỉ dùng kiểm tra dữ liệu.

## Huấn luyện

- Cùng 30.000 mẫu từ train được lấy không hoàn lại bằng seed **42**.
- StandardScaler chỉ fit trên các mẫu train được chọn. Validation không tham gia fit hoặc chuẩn hóa.
- Ridge: `alpha=10`.
- MLP: hai lớp ẩn **32 và 16** neuron, ReLU, Adam, `alpha=0.001`, batch 256, learning rate 0.001, tối đa 60 epoch. Target residual của MLP được chuẩn hóa bằng thống kê train. Không dùng random split từ validation để early stopping.
- Khi dự báo, cộng correction vào dự báo vật lý và giới hạn correction trong **±1 K**, giống nhau khi đánh giá và inference.
- Lần train đầu mất khoảng **0,03 giây** cho Ridge và **7,89 giây** cho MLP trên CPU. Thu thập ba ca mất tổng khoảng **637,7 giây**; đây là phần tốn thời gian chính.
- MLP chạm giới hạn 60 epoch và sklearn cảnh báo chưa hội tụ. Loss curve và cảnh báo được giữ nguyên trong bằng chứng.

## Kết quả validation

Validation trên một scenario của tòa nhà khác train, với 62.100 mẫu.

| Mô hình | MAE (K) ↓ | RMSE (K) ↓ | P95 sai số tuyệt đối (K) ↓ | Thay đổi MAE so với B0 |
|---|---:|---:|---:|---:|
| Persistence | 0,009183481 | 0,037409003 | 0,021636963 | +128,21% |
| Phương trình B0 | 0,004024114 | 0,007937404 | 0,013389767 | Mốc |
| B0 + Ridge residual | **0,003936079** | **0,007245529** | **0,011502707** | **−2,19%** |
| B0 + MLP residual | 0,004840423 | 0,007960037 | 0,015577438 | +20,28% |

MAE trung bình theo scenario train giảm từ 0,007433235 K xuống 0,003907659 K khi dùng MLP (−47,43%), nhưng sai số validation tăng. Cấu hình này chưa chuyển giao tốt từ một building train sang building validation. Chưa đủ bằng chứng để xác định nguyên nhân là độ phủ dữ liệu, feature, regularization hay số epoch.

![MAE validation và loss curve](outputs/training_summary.png)

## Quyết định và giới hạn

Ridge có cải thiện MAE 2,1877%, nhưng chưa qua ngưỡng **5%** đã chốt. Giữ dự báo vật lý và B0 làm đối chứng; không cập nhật `best_local`, không nộp Kaggle, không tuyên bố cải thiện điểm điều khiển.

Đây là pilot 4 ngày và chỉ có một scenario validation. Các building có kết quả B0 đã được xem trước đó, nên không gọi đây là test hoàn toàn mới. Dữ liệu hành vi chỉ đến từ B0; chất lượng cho các action khác và dự báo nhiều bước chưa được đo. Collector kiểm tra action contract ở mọi bước, còn đối chiếu trực tiếp action với một B0 shadow chỉ thực hiện ở tám bước đầu mỗi ca.

Thử nghiệm tiếp theo nên mở rộng dữ liệu sang nhiều building/khí hậu, phân tích lỗi và phân phối feature trước khi chốt design/hyperparameter mới. Khóa tập building sinh mới cho kiểm tra cuối. Cần đánh giá rollout điều khiển ghép cặp đầy đủ sau khi tích hợp predictor vào một policy riêng.

## Bằng chứng và tái lập

- [Code collector và training](../../../research_lab/thermal.py).
- [Manifest design/code/input/environment](outputs/manifest.json).
- [Kết quả có cấu trúc](outputs/results.json), [lần train đầu](outputs/initial_results.json), [loss curve CSV](outputs/learning_curve.csv).
- Model: [Ridge](outputs/artifacts/ridge.json), [MLP](outputs/artifacts/mlp.json), chứa scaler, trọng số và hash dữ liệu train. Inference dùng NumPy.
- Dataset NPZ và log: `.research-cache/training/thermal-v1/` (không đưa file dữ liệu lớn vào Git). Hash và số mẫu được lưu trong [datasets.json](outputs/datasets.json).
- [Kiểm tra](verification.json): 27 test qua; trọng số và metric giống hệt khi chạy lại với cùng seed, tái sử dụng ba dataset. B0 và starter kit giữ nguyên.

Từ root repo:

```powershell
.\scripts\train_thermal.ps1 -Python ..\starter-kit\.venv\Scripts\python.exe
& ..\starter-kit\.venv\Scripts\python.exe scripts/plot_thermal_training.py
```

Trên máy khác, thay đường dẫn Python bằng môi trường CPython 3.12 đã qua `research_lab doctor`. Khi đổi design, mã collector/training, môi trường hoặc input, tạo thí nghiệm ID mới; pipeline từ chối dùng lại dữ liệu có fingerprint không khớp.
