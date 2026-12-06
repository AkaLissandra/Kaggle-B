# Học mô hình nhiệt kết hợp B0

Quyết định ngày 07/12/2026: Kaggle-B là dự án chính thức. Bài tập cần có quá trình huấn luyện model, artifact và đánh giá tái lập được. Hướng chính là học phần sai số dự báo nhiệt của B0, sau đó kiểm tra việc dùng model trong dispatch.

Điều kiện xuất notebook dự thi được người dùng chốt: **vượt baseline B0 về điểm điều khiển** trên cùng bộ đánh giá đã khóa, cùng input/simulator và đủ 8.640 bước/scenario, qua protocol. Sau mỗi lần train, lưu model và số liệu; chỉ xuất `.ipynb` để người dùng nộp khi có bằng chứng control đạt điều kiện. Cải thiện MAE/RMSE dự báo không đủ. V1 hiện chưa có policy tích hợp model hoặc kết quả control nên chưa xuất notebook dự thi. Không tự nộp lên Kaggle.

## Các mốc đối chứng

- `pid_water`: bộ điều khiển tham chiếu từ starter kit.
- B0: đối chứng vật lý mạnh, giữ nguyên `research/policies/b0.py` và starter kit.
- Ridge residual: baseline học máy đơn giản.
- MLP residual: thử khả năng mô hình hóa phi tuyến với cùng dữ liệu và feature.

Mô hình học dự báo sai số còn lại sau dự báo nhiệt của B0. Một mẫu là một zone tại một thời điểm; model dùng chung cho các zone và tòa nhà. Feature chỉ dùng trạng thái và action đã biết trước nhãn. Collector theo đúng quy ước trễ observation của B0, không sửa action của B0.

## Thử nghiệm đầu tiên

Design được lưu trước khi triển khai tại [thermal-v1/design.json](thermal-v1/design.json). Train trên hai ca lạnh/nóng của building 1; validation trên building 4. Toàn bộ zone và thời điểm của một scenario luôn nằm trong cùng split. Scaler và model chỉ fit trên train. Pilot dùng 1.152 bước/scenario để kiểm tra pipeline, chưa dùng làm điểm điều khiển 30 ngày.

Không gọi các building có kết quả B0 đã được xem là tập test hoàn toàn mới. Khi chọn mô hình và tích hợp điều khiển, cần sinh thêm building và khóa tập test trước khi xem kết quả.

Mỗi lần thử phải lưu design, hash mã nguồn/dữ liệu, seed, tham số, artifact, số mẫu, thời gian train và MAE/RMSE theo scenario. Đánh giá dự báo và đánh giá điều khiển là hai phép đo riêng. Chỉ cập nhật `best_local` sau khi ứng viên qua quy trình trong `research/protocol.md`.

## Chạy pipeline

Từ thư mục gốc Kaggle-B, dùng môi trường CPython 3.12 đã qua `research_lab doctor`:

```powershell
.\scripts\train_thermal.ps1 -Python ..\starter-kit\.venv\Scripts\python.exe
```

Đường dẫn Python trên dùng lại environment đã có trong workspace; simulator được import từ `Kaggle-B/starter-kit`, không từ dự án cũ. Trên máy khác truyền đường dẫn environment của máy đó. Có thể gọi trực tiếp:

```powershell
& $Python -m research_lab.thermal collect --design research/training/thermal-v1/design.json
& $Python -m research_lab.thermal train --design research/training/thermal-v1/design.json
```

`run` thực hiện cả hai bước. Dataset NPZ và log nằm trong `.research-cache/training/thermal-v1/`; metadata, model JSON, báo cáo và loss curve nằm trong `thermal-v1/outputs/`. `collect` dùng lại từng dataset có đúng fingerprint; dữ liệu bị sửa hoặc design/code/input/môi trường thay đổi sẽ bị từ chối. Khi thay đổi thí nghiệm, dùng design trong thư mục ID mới.

Model JSON chứa scaler và trọng số; `research_lab.thermal.predict_residual` chạy inference bằng NumPy. Correction bị giới hạn theo design (pilot: ±1 K), và giới hạn này được áp dụng cả khi đánh giá. Artefact có hash dữ liệu train; scaler/target normalization chỉ fit trên cùng tối đa 30.000 mẫu train được chọn bằng seed đã chốt.

Feature được chụp **trước** khi B0 cập nhật observer với nhãn mới. Nhãn không đi vào feature. Collector lưu chỉ số bước/zone để kiểm tra, loại mẫu có cảm biến đích không hợp lệ, kiểm tra action contract ở mọi bước và action parity với B0 gốc ở tám bước đầu mỗi scenario. Thử nghiệm hiện chỉ có dữ liệu hành vi B0; chưa xác nhận chất lượng cho action ngoài phân phối hoặc dự báo nhiều bước.

Sau khi train, vẽ biểu đồ validation và loss curve bằng:

```powershell
& $Python scripts/plot_thermal_training.py
```

## Chẩn đoán và thiết kế tiếp theo

Đã có [diễn giải chẩn đoán v1](thermal-v1/DIAGNOSTICS.md), [bảng theo nhóm](thermal-v1/outputs/diagnostics/REPORT.md) và [thiết kế thermal-v2](thermal-v2/README.md). V2 mới được preflight, chưa thu thập hoặc train. Chẩn đoán không fit lại model hoặc chạy rollout:

```powershell
& $Python -m research_lab.thermal_diagnostics
& $Python scripts/plot_thermal_diagnostics.py
```

Kết quả phân tích ghi trong `thermal-v1/outputs/diagnostics/`. Giờ trong các bảng là giờ ra quyết định theo simulator, không phải timestamp thu nhận của cảm biến bị trễ. Các nhóm dưới 100 mẫu được đánh dấu ít mẫu; không suy ra ý nghĩa thống kê từ số lượng mẫu zone-thời điểm tương quan.

## Nội dung báo cáo bài tập

1. Mô tả bài toán, simulator, observation/action và metric.
2. Baseline PID, B0 và baseline học máy; phân biệt thành phần viết bằng quy tắc với thành phần được train.
3. Nguồn dữ liệu rollout, cách căn chỉnh nhãn, chia train/validation/test và chống rò rỉ dữ liệu.
4. Feature, mô hình, loss, hyperparameter, seed, thời gian và đường cong học.
5. Bảng dự báo và bảng điều khiển riêng, comfort/energy/carbon, ca xấu nhất và runtime.
6. Ablation, các hướng thất bại và giới hạn của kết luận.
