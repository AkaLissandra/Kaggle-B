# Vòng round-003-occupancy-confidence

Quyết định `rejected`. Local proxy tăng 0,06976% so với B0. Design yêu cầu giảm ít nhất 1%. [Design](design.json) · [Quyết định](decision.json)

Ứng viên `occupancy-confidence` giữ các điều kiện gán của B0 và yêu cầu tín hiệu nhiệt của từng vùng được gán lệch tối đa 0,25 người so với số người rời vùng ước tính. Một vùng vượt ngưỡng làm loại cả sự kiện.

| Giai đoạn | Cặp hoàn tất | Bước mỗi policy | Trạng thái |
| --- | ---: | ---: | --- |
| Smoke | 2/2 | 288 | Qua hợp đồng action ở mọi bước |
| Development | 20/20 | 8.640 | Đã đối chiếu scorer của starter kit |
| Confirmation | 0/10 | 8.640 | Chưa mở vì trượt ngưỡng development |

## Development

| Policy | Local proxy | Δ so với B0 |
| --- | ---: | ---: |
| B0 | 0.006535843584 | — |
| `occupancy-confidence` | 0.006540403139 | +0.000004559555 |

Ứng viên thắng 1 ca và thua 19 ca. Nhóm thoái lui lớn nhất là `building_train_4` (+0,18195%). Ca thoái lui lớn nhất là `building_train_1/fairbanks_1` (+0.0000568083). Cả hai mức nằm trong giới hạn đã chốt. Tất cả episode có reward hữu hạn, qua hợp đồng action ở mọi bước và có 0 bước dùng action dự phòng do lỗi. Sáu worker chạy 20 ca mới trong 4.940,4 giây và tái sử dụng 20 kết quả B0 khớp fingerprint. Smoke có hai ca chạy mới và hai ca B0 tái sử dụng. [Manifest](manifest.json) · [Kết quả ghép cặp](decision.json)

## Chẩn đoán

Ngưỡng mới bác 855 trong 6.745 sự kiện đã qua các điều kiện gán của B0 trên quỹ đạo của ứng viên. Tổng lượt rời đi được gán giảm từ 12.671 xuống 11.156. Tổng lượt vùng-bước dùng mục tiêu nới lỏng giảm từ 141.809 xuống 119.706 (−15,59%). Số lượt gán và lượt vùng-bước đo mức can thiệp trên hai quỹ đạo nhiệt khác nhau. Độ chính xác gán theo từng vùng vẫn chưa được đo. [Chẩn đoán theo ca](validation.json)

Trên 20 ca, phạt tiện nghi chuẩn hóa giảm 0,89096, chi phí năng lượng tăng 2,87842 và phát thải tăng 3,73391. Tổng reward giảm 1,00027 ở các bước tòa nhà có người và tăng 0,21238 ở các bước tòa nhà trống. Ca thắng duy nhất, `building_train_2/denver_8`, giảm local proxy 0.0000596541 cùng với mức giảm phạt tiện nghi 0,91148. Ở ca thoái lui nhất, `building_train_1/fairbanks_1`, chi phí năng lượng và phát thải chuẩn hóa trong các bước có người tăng lần lượt 0,68542 và 2,18895. [Chẩn đoán theo ca](validation.json)

Ứng viên đóng băng ở SHA-256 `9171723dc05747688cad1570fa836d892e891eacb24e4ad31801650c16b21a03`. B0 tiếp tục là `best_local`. Ứng viên chưa có public score và sổ nộp Kaggle không có mục chờ. [Manifest](manifest.json) · [Trạng thái](../../state.json)
