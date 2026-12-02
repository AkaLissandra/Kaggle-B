# Nguồn và phạm vi xác minh

Kiểm tra ngày **02/12/2026**.

| Nguồn | Nội dung đã đối chiếu |
| --- | --- |
| [Kaggle Overview](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview) | Bản công khai do công cụ tìm kiếm lập chỉ mục mô tả MAE quanh 0 của reward trung bình từng scenario, mỗi scenario đủ 8.640 bước. Nộp bằng notebook, tắt Internet và giới hạn 9 giờ trên CPU hoặc GPU. Overview cho phép dữ liệu hoặc model ngoài miễn phí và công khai. |
| [Kaggle Rules](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/rules) và [Data](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/data) | Các trang mở được nhưng công cụ duyệt web không đọc được nội dung. Cần đối chiếu từ tài khoản tham gia trước khi nộp, gồm quota, điều khoản dùng dữ liệu, template hiện hành và artefact mà gateway yêu cầu. |
| [Mô tả của ban tổ chức](https://smart-buildings-2026.github.io/competition/competition.html) | Một policy chung chạy trên các tòa nhà chưa gặp, action lai thay đổi kích thước theo topology, 5 phút mỗi bước và 30 ngày mỗi episode. |
| [Starter kit chính thức](https://github.com/smart-buildings-2026/starter-kit) | Mã simulator, hợp đồng policy, bộ sinh scenario, danh sách 30 cặp training và scorer tham chiếu. Khi đối chiếu kết quả, lấy fingerprint của bản `starter-kit/` đang dùng từ `research/baseline.json`. |
| [Kaggle CLI 2.2.5](https://pypi.org/project/kaggle/2.2.5/) và [tài liệu lệnh competition](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md) | Công cụ chính thức tra submission và nộp từ phiên bản notebook cụ thể khi competition hỗ trợ. Tên output và điều kiện nộp của Smart Buildings vẫn cần xác minh theo Data hoặc template thực tế. |

## Dữ liệu và giấy phép

- Simulator và tài nguyên local của vòng 0 lấy từ bản `starter-kit/` đi cùng repo. `training_set.yaml` định nghĩa 30 cặp tòa nhà và lát cắt thời tiết, còn CSV ghi sẵn nằm ở `smart_buildings/weather/csv/`. Kết quả local gắn với bản dữ liệu này và dùng cho đối chứng. [Starter kit và mô tả dữ liệu](https://github.com/smart-buildings-2026/starter-kit#quickstart)
- Starter kit ghi giấy phép Apache-2.0 và ghi công Google Smart Buildings Simulator. Vòng 0 sử dụng dữ liệu đóng gói và notebook do nhóm cung cấp. Nếu thêm dữ liệu, model hoặc mã bên ngoài, ghi nguồn, điều khoản, phiên bản và bằng chứng tài nguyên được phép sử dụng. [LICENSE](../starter-kit/LICENSE) · [NOTICE](../starter-kit/NOTICE)

## Bằng chứng B0 và gateway

- **0.00953** là public score nhóm báo (`team_reported`) cho bản xuất `control.ipynb`. Hồ sơ B0 lưu hash của bản xuất và notebook mẫu, cùng hash nguyên cell `HeatBalanceDispatchPolicy`. Cần submission ref và phiên bản notebook trên Kaggle để xác minh điểm. [Hồ sơ B0](baseline.json)
- Output có sẵn trong notebook ghi `building_train_1/atlanta_2`, reward tổng `-23.3035542901016`, `8641` bước và `608s` trong lần chạy practice. Ở simulator local, `reset()` gán bộ đếm về 0. `step()` áp action, tính reward rồi so bộ đếm với giới hạn **trước** khi tăng. Với code này, chạy theo cờ terminal có thể tạo bước thứ 8.641. Runner và scorer local lấy đúng 8.640 reward đầu. Cần có gateway chính thức và cùng phiên bản dữ liệu để kiểm tra số bước và reward trên Kaggle. [Environment local](../starter-kit/smart_buildings/smart_control/environment/environment.py) · [Evaluator local](../starter-kit/smart_buildings/evaluate.py) · [Notebook mẫu](../notebook-mau.ipynb)
- Notebook export dùng competition data và gateway theo [notebook mẫu](../notebook-mau.ipynb). Kiểm tra runtime thực đo trên Kaggle, artefact cần nộp, trạng thái tài khoản và public score theo notebook version cần phiên Kaggle có quyền truy cập. [Kaggle Data](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/data)
