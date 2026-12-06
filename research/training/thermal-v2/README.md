# Thiết kế thermal-v2: mở rộng độ phủ dữ liệu

## Kết quả local đã hoàn tất

Ngày 07/12/2026, đã thu thập đủ 15/15 scenario, mỗi ca 1.152 bước, tổng cộng **1.023.500 mẫu**: train 713.000 mẫu trên building 1/2, validation 310.500 mẫu trên building 4. Ridge và MLP dùng cùng 30.000 mẫu fit với seed 42; số mẫu được chọn từ từng scenario nằm trong báo cáo review. Ba dataset trùng v1/v2 giống hệt toàn bộ các mảng dữ liệu. Mọi ca đủ số bước và action contract, không có mẫu cảm biến bị loại.

MAE dưới đây là trung bình có trọng số bằng nhau theo **cùng 5 scenario validation**. Đây là metric dự báo nhiệt, không phải điểm điều khiển hoặc điểm Kaggle.

| Predictor | Mean MAE (K) | Thay đổi so với vật lý B0 |
|---|---:|---:|
| Vật lý B0 | 0.004786523 | Đối chứng dự báo |
| Ridge v1 đóng băng | 0.006367310 | +33.03% |
| Ridge v2 | 0.005017056 | +4.82% |
| MLP v1 đóng băng | 0.009119769 | +90.53% |
| MLP v2 | 0.004250536 | **-11.20%** |

MLP v2 giảm MAE ở cả 5/5 scenario so với vật lý và giảm 53.39% so với MLP v1 trên cùng cohort mới. Ridge v2 giảm 21.21% so với Ridge v1 nhưng vẫn kém vật lý. Điều này ủng hộ việc mở rộng cohort cho cấu hình MLP đã chốt; không chứng minh tăng số mẫu fit hoặc tăng epoch có tác dụng, vì hai yếu tố đó được giữ cố định.

MLP qua gate MAE trung bình 5% nhưng **chưa qua review theo mode**: `air_cooling` ở Denver tăng MAE 7.12% (18.669 mẫu), Fairbanks tăng 12.99% (22.706 mẫu), đều vượt mức thoái lui tối đa 5%. `coil_heating` ở Atlanta và Singapore không xuất hiện, được ghi là chưa đo thay vì pass. Quyết định vận hành là `retain-physics-predictor`; chưa tích hợp model, chưa sinh/mở tập test dự phòng, chưa có rollout control, chưa xuất notebook Kaggle. Đây là bằng chứng cải thiện dự báo có giới hạn, không phải cải thiện điều khiển.

Tổng thời gian thu thập của 15 ca được lưu là khoảng **57.4 phút**; con số này không bao gồm phần chạy dở bị ngắt. Ridge fit 0.043 giây, MLP fit 18.34 giây, bao gồm kiểm tra xuất model. MLP chạm giới hạn 60 epoch với cảnh báo chưa hội tụ; không tự tăng epoch trong thí nghiệm này. Thời gian thực thi là quan sát trên máy local và có giai đoạn chạy kiểm tra song song, không phải benchmark riêng của policy. Cả 47 test cuối đều qua; sai khác giữa model NumPy xuất ra và sklearn bằng 0 trên tập kiểm tra export.

Bằng chứng: [review](../thermal-v1/outputs/thermal-v2/review.json), [kết quả train](../thermal-v1/outputs/thermal-v2/results.json), [hình so sánh](../thermal-v1/outputs/thermal-v2/prediction_comparison.png), [tái lập dataset](../thermal-v1/outputs/thermal-v2/shared-case-reproducibility.json). Artifact MLP có SHA-256 `54e98e793136bb2d7188c14aa442dc27b9cc743aef1ff9bafb3d66b3bb923c0a`; Ridge `1c4f0b068a5b7201676f7aad6d9d4353cb6f6c0b4ee0598b6fa00d87869e7080`.

Hướng tiếp theo cần design riêng: kiểm tra predictor theo chế độ hoặc cơ chế giới hạn correction có thể quan sát được, nhằm giữ cải thiện trung bình và giảm lỗi cooling ở hai ca đã xác định. Dùng số liệu hiện tại để đề xuất giả thuyết; không điều chỉnh model trên tập test dự phòng và không gán việc phối hợp model theo mode là đã xác nhận hiệu quả. Chưa thực hiện thí nghiệm mới.

## Thực thi local ngày 07/12/2026

Nhánh thực thi là `exp/thermal-v2`, một worker. Design được giữ nguyên; các ghi chú “chưa thu thập” ở phần thiết kế bên dưới là trạng thái lúc chốt design, không phải tiến độ hiện tại. Tiến độ thực nằm trong `../thermal-v1/outputs/thermal-v2/progress.json`.

Do quyền đổi tên file của Windows tại thư mục output mặc định, kết quả v2 được lưu trong `../thermal-v1/outputs/thermal-v2/`, cache tại `.research-cache/training/thermal-v1/thermal-v2/`. Đây chỉ là nơi lưu; experiment ID và run key vẫn là thermal-v2, không trộn với dataset v1. `execution-notes.json` ghi lại sự cố và lần tiếp tục đã tái sử dụng ba dataset hoàn tất có provenance khớp.

Chạy hoặc tiếp tục từ gốc repo bằng cùng môi trường đã kiểm tra:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_thermal_v2.ps1 -Python D:/ML/starter-kit/.venv/Scripts/python.exe
```

Lệnh trên kiểm tra và tái sử dụng dataset hoàn tất, chạy tuần tự phần còn thiếu, train hai model, rồi đối chiếu model v1/v2 bằng `research_lab.thermal_review` và tạo hình so sánh. Không chạy thêm lệnh này khi job hiện tại còn hoạt động; khóa thực thi sẽ ngăn hai tiến trình cùng ghi một thí nghiệm. Nếu bị ngắt giữa scenario, chỉ scenario chưa hoàn tất phải chạy lại.

Phần review kiểm tra đúng cohort, hash nguồn/model/input/dataset, số bước và tính duy nhất của các cặp step-zone; đánh giá MAE trung bình với trọng số bằng nhau theo scenario; áp dụng ngưỡng lỗi theo mode và đánh dấu mode thiếu mẫu là chưa đo đủ. Báo cáo tổng hợp là `review.json` và `review.md`; `prediction_comparison.png` thể hiện so sánh dự báo. Chưa có phép đo điều khiển hay notebook dự thi từ thí nghiệm này.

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
