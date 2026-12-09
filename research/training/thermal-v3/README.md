# Thermal v3: MLP theo chế độ và kiểm tra trên building mới

Ngày 09/12/2026. Đã triển khai và hoàn tất thí nghiệm dự báo local. **Ứng viên không đạt trên hai ca building 5, dừng trước rollout điều khiển và giữ B0.**

## Thay đổi được kiểm tra

Dùng lại trọng số MLP v2 đã train, giữ 13 feature và correction tối đa 1 K. Chỉ áp dụng residual khi feature action đã áp dụng cho biết trạng thái idle hoặc có coil heating; mọi trạng thái còn lại dùng đúng dự báo vật lý, gồm cooling, warming và neutral ventilation. Gate không đọc tên scenario, nhãn nhiệt độ hiện tại hay trạng thái ẩn của simulator. Không fit trọng số mới, tăng epoch hoặc chọn ngưỡng từ kết quả mới.

[Design](design.json) được lưu trước khi chạy đánh giá. [Mã thực thi](../../../research_lab/thermal_gate.py) và checksum nguồn/artifact/input/environment được khóa trong [manifest](../thermal-v1/outputs/thermal-v3/manifest.json). Model gốc có SHA-256 `54e98e793136bb2d7188c14aa442dc27b9cc743aef1ff9bafb3d66b3bb923c0a`; artifact v3 là wrapper theo chế độ quanh model này, không phải một lần train mới.

## Cohort và tiêu chí

Tập development cũ gồm 5 ca building 4 đã dùng chẩn đoán/chọn giả thuyết, vì vậy việc qua gate ở đây không phải xác nhận độc lập. Hai ca mới được khai báo trước là `building_train_5/fairbanks_5` và `building_train_5/singapore_4`, chưa dùng để lựa chọn gate. Train gốc chỉ dùng building 1/2. Các building và cửa sổ thời tiết được kiểm tra tách biệt; không mở tập test dự phòng hoặc control confirmation.

Hai ca mới chạy B0 bất biến, mỗi ca 1.152 bước; 90.850 mẫu/ca, tổng **181.700 mẫu mới**. Mọi action hợp lệ, không có mẫu cảm biến bị loại. Feature và nhãn vẫn theo căn chỉnh `applied[-2]` trước assimilation của observer. Thời gian thu thập khoảng **509,8 giây** trên local, chưa tính preflight/review.

Cả hai cohort phải giảm MAE trung bình ít nhất 5%, với trọng số bằng nhau theo scenario. Mọi case/mode có từ 100 mẫu phải không thoái lui quá 5%; mỗi mode được kích hoạt phải có ít nhất 100 mẫu trong cả cohort. Nhóm case/mode vắng hoặc quá ít mẫu ghi chưa đo, không được đổi thành pass. Dự báo trên tất cả hàng gate không kích hoạt phải giống hệt vật lý. Đây là tiêu chí v3 được chốt riêng trước khi đo hai ca mới; không sửa gate v2 sau kết quả.

## Kết quả dự báo

| Cohort | Vật lý MAE (K) | MLP v2 không gate | MLP v3 có gate | Gate v3 so với vật lý |
|---|---:|---:|---:|---:|
| 5 ca cũ, building 4 | 0.004786523 | 0.004250536 | 0.004211291 | **-12.02%** |
| 2 ca mới, building 5 | 0.004466435 | 0.004393589 | 0.004648867 | **+4.08%** |

V3 qua cohort cũ, không còn nhóm đủ mẫu nào vượt ngưỡng thoái lui. Trên cohort mới, nó không đạt cả ngưỡng MAE trung bình và kiểm tra theo mode: **idle tại Fairbanks-5 tăng lỗi 18.43%**, từ 0.003007056 lên 0.003561347 K, với 63.696 mẫu. Idle tại Singapore-4 tăng 2.36%. Coil heating tại Fairbanks-5 giảm 43.36% với 606 mẫu; Singapore-4 không có coil heating, được ghi chưa đo. Tất cả hàng gate không kích hoạt đều khớp bit với vật lý, nên lỗi chuyển giao này không phải do residual vẫn bị áp dụng trong cooling.

Các số trên là MAE dự báo nhiệt trên quỹ đạo B0, **không phải điểm điều khiển hoặc Kaggle**. V2 không gate chỉ giảm khoảng 1.63% trên cohort mới, cũng dưới ngưỡng trung bình 5%; không chọn lại v2 làm phương án thắng từ chính hai ca đã mở.

## Quyết định và phần chưa chạy

Quyết định `retain-physics`. Gate đơn giản theo idle/heating chưa chuyển tốt sang hai ca mới của building 5. Kết quả không chứng minh model thất bại ở mọi building hoặc khí hậu; nó bác ứng viên v3 theo cohort và ngưỡng đã chốt.

[Control design](control-design.json) là phương án điều kiện đã chuẩn bị, **chưa có round control được lập thành công, chưa tạo/freeze policy điều khiển và không có rollout control**. Lượt ghi plan ban đầu gặp lỗi quyền đổi tên file Windows trước khi ghi manifest/state; file tạm và thư mục rỗng của lần thử đã được dọn. Nội dung state chính thức vẫn khớp bản sao trước khi thử plan. Lý do không tiếp tục control là ứng viên không đạt gate dự báo trên cohort mới, không phải một kết quả điểm điều khiển kém B0.

B0, starter kit và best_local không thay đổi. Không xuất notebook dự thi và không nộp Kaggle. Không sửa gate hoặc mở thêm scenario để cứu kết quả trong thí nghiệm này. Giả thuyết tiếp theo cần design và dữ liệu đánh giá riêng; lỗi idle trên building mới là vấn đề cần xử lý trước khi áp dụng MLP rộng hơn.

## Bằng chứng và chạy lại

- [Decision](../thermal-v1/outputs/thermal-v3/decision.json), [cached review](../thermal-v1/outputs/thermal-v3/cached-review.json), [prospective review](../thermal-v1/outputs/thermal-v3/prospective-review.json).
- [Datasets và provenance](../thermal-v1/outputs/thermal-v3/datasets.json), [gated artifact](../thermal-v1/outputs/thermal-v3/gated-artifact.json).
- [Kiểm tra replay](../thermal-v1/outputs/thermal-v3/replay-verification.json): tái sử dụng hai dataset, không thêm rollout hoặc fit; artifact và hai report dự báo tái tạo cùng hash.
- 52 unit test qua, gồm 5 test mới cho gate, fallback, parity feature với collector và coverage. Script replay PowerShell đã chạy thành công, tái sử dụng dữ liệu và không thêm rollout. Theo yêu cầu người dùng, file này là báo cáo số liệu tổng hợp duy nhất của lượt v3; không tạo hình hoặc báo cáo trình bày riêng.

Chạy từ gốc Kaggle-B, một worker. Nếu cùng source/design/environment, hai dataset hoàn tất sẽ được xác minh và tái sử dụng:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_thermal_v3.ps1 -Python D:/ML/starter-kit/.venv/Scripts/python.exe
```

Script hoàn tất khi thí nghiệm chạy đúng, kể cả quyết định là loại ứng viên; cần đọc `decision.json` để biết gate đạt hay không. Script không chạy control hoặc xuất notebook.
