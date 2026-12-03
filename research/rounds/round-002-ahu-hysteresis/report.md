# Vòng round-002-ahu-hysteresis

Quyết định `rejected`. Local proxy tăng 0,01683% so với B0. Design yêu cầu cải thiện ít nhất 1%. [Design](design.json) · [Quyết định](decision.json)

| Giai đoạn | Cặp hoàn tất | Bước mỗi policy | Trạng thái |
| --- | ---: | ---: | --- |
| Smoke | 2/2 | 288 | Đạt hợp đồng action |
| Development | 20/20 | 8.640 | Đủ dữ liệu và đã đối chiếu scorer gốc |
| Confirmation | 0/10 | 8.640 | Dừng tại ngưỡng development |

## development · 20 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| B0 | 0.006535843584 | — | 20704.1 |
| `ahu-hysteresis` | 0.006536943308 | +0.000001099724 | 21190.2 |

Ứng viên thắng 9 ca và thua 11. Ca thoái lui lớn nhất là `building_train_1/fairbanks_1` (+0.000012403), và nhóm thoái lui lớn nhất là trạm Atlanta (+0,02601%). Cả hai mức đều trong giới hạn của design. Hai policy đều qua kiểm tra action ở mọi bước, với reward hữu hạn và 0 bước dùng action dự phòng do lỗi. Development dùng lại 20 kết quả B0 khớp fingerprint và chạy mới 20 ca trong 5.484,4 giây với bốn worker. [Manifest](manifest.json) · [Kết quả ghép cặp](decision.json)

Biến thể giữ điểm vận hành 14.539 lượt AHU đang bật, trải trên cả 20 ca. Điều kiện giữ trạng thái tắt kích hoạt 0 lần. Trong `building_train_1/atlanta_2`, số lần đổi lệnh bật/tắt tăng từ 212 lên 214 và số lần đổi trong vòng 15 phút kể từ lần trước của cùng AHU tăng từ 21 lên 24. B0 có chuỗi lệnh lưu từ evaluator gốc cho ca Atlanta này. [Chẩn đoán](validation.json)

Tổng reward chênh +0,06698 ở các bước tòa nhà trống và −0,25702 ở các bước có người, theo ứng viên trừ B0. Trên cả tập, chi phí năng lượng chuẩn hóa tăng 0,47671, phát thải chuẩn hóa tăng 0,23157 và độ lớn của phạt tiện nghi chuẩn hóa tăng 0,08063. [Chẩn đoán](validation.json)

Ứng viên có SHA-256 `e54f1e51ba7392bd7e5b506cff449328a84ce68d3cecf2fdbe9816abe4fab698`. B0 tiếp tục là `best_local`. Ứng viên chưa có public score và sổ nộp Kaggle không có mục chờ. [Trạng thái](../../state.json)
