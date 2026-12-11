# Vòng 017 · Đánh giá cách chọn tốc độ sưởi

Đối chứng duy nhất là bản `empty-morning-heat` đã đo ở vòng 016. Mỗi cửa sổ dùng một trạng thái đầu giống nhau, thực hiện can thiệp trong 30 phút và đo thêm 30 phút sau khi trở về baseline. Cả ba phương án chỉ sửa nhịp sưởi khi preheat của baseline đang bật. [Thiết kế](design.json) · [Notebook baseline](../round-016-cloud-empty-morning-heat/exports/empty-morning-heat.ipynb)

Đã fit Ridge trên Codex Cloud từ 27 trạng thái của ba ca train, với 81 nhãn chênh lệch reward. Hai ca kiểm tra tách riêng về tòa nhà và cửa sổ thời tiết. [Dữ liệu train](training-data.json) · [Hệ số](model.json) · [Nhãn holdout](held-out-data.json)

| Ca holdout | Giảm nhịp sưởi | Tăng nhịp sưởi | Ưu tiên vùng lạnh | Ridge |
| --- | ---: | ---: | ---: | ---: |
| Denver-2 | +4,1318% | +0,1297% | +0,5949% | +4,1318% |
| Phoenix-1 | +2,2898% | −2,0341% | −1,2154% | +2,2898% |
| Gộp theo độ lớn reward baseline | **+3,8154%** | −0,2419% | +0,2840% | **+3,8154%** |

Ridge chọn giảm nhịp sưởi ở 18/18 cửa sổ holdout. Vì kết quả giống nhau, chốt quy tắc giảm nhịp sưởi cho đánh giá đầy đủ. Các cửa sổ ngắn có thể chồng lấn khi tạo nhãn, nên bảng này đo hiệu quả trên các cửa sổ đã đăng ký. [Kết quả holdout](screen.json) · [Mã policy](heating_lookahead.py)

## Đánh giá đủ episode

Đã đo đủ 8.640 bước mỗi policy trên Fairbanks-1, Denver-2 và Phoenix-1. Hai episode baseline Fairbanks-1 và Denver-2 khớp fingerprint với vòng 016. Mọi action đều qua kiểm tra và scorer starter kit đối chiếu đủ ba ca. [Kết quả đầy đủ](development.json)

| Ca | Baseline vòng 016 | Ứng viên | Mức cải thiện |
| --- | ---: | ---: | ---: |
| Fairbanks-1 | 0,042338480 | 0,042142174 | +0,464% |
| Denver-2 | 0,004629687 | 0,004970498 | −7,361% |
| Phoenix-1 | 0,001934709 | 0,002000265 | −3,388% |
| Trung bình | 0,016300959 | 0,016370979 | **−0,430%** |

Trên Denver-2, hệ số điều chỉnh thời lượng preheat cuối episode là 4,0 ở ứng viên và 0,65 ở baseline. Phần reward giảm tập trung trước 05:00. Tổng phạt năng lượng và carbon tăng đủ để làm xấu điểm cả ca. Điều này phù hợp với khả năng những lần sưởi chậm làm lịch tự chỉnh kéo dài ở các ngày tiếp theo. Phép đo cửa sổ cần đi kèm đối chứng nhiều ngày để phát hiện tác động này. [Denver-2](results/candidate/building_train_4/denver_2.json)

Vòng dừng với kết quả dưới baseline. Đã đăng ký biến thể chỉ hạ nhịp sưởi ở mốc 90 phút để kiểm tra khả năng giữ lợi ích sớm và giảm tác động lên vòng phản hồi thời lượng sưởi. [Vòng 018](../round-018-cloud-early-heating/design.json)
