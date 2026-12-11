# Vòng round-022-scorer-weights

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.014996537 | — | 2614.0 |
| `scorer-weights` | 0.015697520 | +0.000700984 | 2795.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Đối chiếu với V1

Ứng viên giữ bộ lệnh V1 với lưới cơ sở 680 điểm và các điểm economizer bổ sung. Hàm mục tiêu dùng giá điện và phát thải mặc định theo giờ, giá gas trung bình năm, công suất chuẩn hóa theo số AHU và giả định chia đều số người giữa các vùng đang giữ tiện nghi. Các đại lượng là ước lượng ở bước chọn lệnh. Phép đo giả định ngày trong tuần thông thường và dùng công suất coil làm đại diện cho gas. Công thức biên khớp thư viện scorer trong 144 điều kiện kiểm tra với cùng giả định. [Mã policy](../../policies/scorer_weighted_dispatch.py) · [Thiết kế](design.json)

Hai ca smoke chuẩn đã qua. Hai ca đó rơi vào Chủ nhật. Phép kiểm tra thêm 576 bước trên Denver-2 đi sang ngày làm việc, có 155 bước kích hoạt trọng số tiện nghi và 0 bước dùng action dự phòng. Bốn episode đủ 8.640 bước mỗi policy qua hợp đồng action và được đối chiếu bằng scorer starter kit. [Smoke có người](occupied-smoke.json) · [Đối chiếu V1](v1-comparison.json)

| Ca | Cải thiện so với V1 |
| --- | ---: |
| Atlanta-2 | +0,250% |
| Denver-2 | +0,052% |
| Fairbanks-1 | −6,357% |
| Fairbanks-2 | −1,837% |

Ứng viên đạt local proxy **0.015697520** so với **0.014996537** của B0 và **0.014979411** của V1, kém lần lượt **4,674%** và **4,794%**. Tổng chi phí năng lượng chuẩn hóa giảm từ 754,131 xuống 735,727 so với V1. Phát thải giảm từ 1.801,840 xuống 1.780,920. Độ lớn phạt tiện nghi tăng từ 10,824 lên 65,295. Ở Fairbanks-1, lượng phạt tương ứng tăng từ 10,090 lên 60,849. Cả trọng số điện và tiện nghi đều thay đổi, nên phép thử chưa tách đóng góp của từng hệ số. Vòng dừng ở development và ứng viên chưa đủ điều kiện xuất notebook. [Quyết định](decision.json)

## Đo tốc độ riêng trên Denver-2

Trên 576 bước, lưới 192 điểm làm reward xấu đi 0,1103%. Sau khi làm nóng thư viện mô phỏng, CPU trong dispatch giảm từ 1,048 xuống 0,564 giây, còn CPU toàn lượt là 47,70 giây với V1 và 51,57 giây với lưới thưa. Bản Numba giữ đủ 680 điểm, trùng SHA-256 của chuỗi action và tổng reward với V1. Sau khi trừ lần gọi biên dịch đầu, CPU trong dispatch giảm khoảng 43%, còn CPU toàn lượt lúc có biên dịch là 48,83 giây. Đây là một phép đo ngắn trên một kịch bản, có chi phí khởi tạo và thứ tự chạy khác nhau. Giữ lưới cơ sở 680 điểm cho nghiên cứu và notebook. [Số đo ban đầu](speed-microbenchmark.json) · [Số đo sau làm nóng](speed-warm-benchmark.json)
