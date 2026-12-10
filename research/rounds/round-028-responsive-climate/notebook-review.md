# Responsive Dispatch · Đối chiếu mã nguồn

Nhóm báo public score 0.00939, thấp hơn V1 0.00013 (1,37%). Mốc top 100 0.00912 còn cách 0.00027 (2,88%). SHA-256 của cell policy khớp metadata và toàn bộ phần mã V1 ở đầu cell trùng byte với mã repo. Log gateway trong tệp ghi một lượt Atlanta-2, với reward tổng −22,46733 và 8.641 bước. [Hồ sơ notebook](input-notebook.json)

| Thành phần | V1 | Responsive trong notebook |
| --- | --- | --- |
| Lưới AHU cơ sở | 680 điểm | 680 điểm |
| Biên nhiệt dự báo | 0,06 K + 2,5 × sai số đã lọc, trần 0,50 K | 0,015 K + 1,40 × sai số đã lọc, trần 0,32 K |
| Cập nhật tải theo sai số | 0,50 | 0,84 |
| Điện tương đương gas / phạt thiếu nhiệt | 1,9 / 30.000 W/K | 2,2 / 34.000 W/K |
| Đích nước nóng, tải thường / chờ | 332 K / 310 K | 320 K / 314 K |
| Cho phép hạ điều hòa khi chưa có người | Sau 60 phút | Sau 15 phút |
| Lịch hồi nhiệt | Thời gian dẫn tăng theo thiếu hụt nhiệt | Dùng nhiệt độ ngoài trời lọc với hằng số thời gian khoảng một ngày. Giữ hệ số theo thiếu hụt khi rất lạnh. Ngoài chế độ rất lạnh, thời gian dẫn nằm khoảng 45–48 phút |

Responsive áp dụng nhiều thay đổi đồng thời, nên điểm nhóm báo đo tác động chung. Biên nhỏ hơn giúp giảm vận hành dư. Hệ số phạt và tốc độ hiệu chỉnh tải cao hơn có thể bù một phần rủi ro tiện nghi. Mức nước nóng tải thường thấp hơn có thể thay đổi cân bằng nhiệt coil và điện bơm. Cần so cùng rollout và tách từng hiệu ứng để gán nguyên nhân. [Policy Responsive](../../policies/responsive_dispatch.py) · [Thiết kế vòng 028](design.json)

ClimateAware vòng 023 giữ observer, thời gian dẫn và nước nóng của V1, rồi giảm tối đa 0,10 K phần biên đệm ở các vùng đang ổn định trong giờ có người. Vòng 028 giữ toàn bộ Responsive rồi thêm đúng quy tắc đó. Ngưỡng nhiệt ngoài trời là 8°C để bắt đầu và 16°C để áp mức tối đa, với biên đệm còn lại ít nhất 0,02 K ở vùng được thay đổi. Responsive đã có biên rất thấp ở một số bước, nên mức can thiệp có thể nhỏ. [ClimateAware](../../policies/climate_aware.py) · [Ứng viên kết hợp](../../policies/responsive_climate.py)

Metadata Kaggle của tệp tải lên bật Internet. Mã policy và launcher đã qua kiểm tra cấu trúc sau khi kiểm tra một bản sao có metadata offline. Bất kỳ notebook mới nào được xuất qua runner đều tắt Internet và gắn dữ liệu cuộc thi.

## Kết quả local trên bốn ca đủ 8.640 bước

| Policy | Local proxy ↓ |
| --- | ---: |
| B0 | 0.012928132 |
| ClimateAware 023 | 0.012896758 |
| Responsive gốc | 0.012720484 |
| Responsive + Climate | 0.012719466 |

Responsive gốc vượt ClimateAware 1,367%. Phần ghép thêm chỉ giảm 0,0080% so với Responsive gốc, với hai ca thắng, một ca hòa và một ca thua. Cả bốn policy đạt hợp đồng action trên mọi bước và qua đối chiếu với scorer starter kit. [So sánh ghép cặp](matched-comparisons.json)

Đã xuất hai notebook offline. Bản đối chứng có mã policy trùng với cell người dùng gửi và dùng gateway chuẩn. Bản kết hợp vượt B0 1,614% và đủ điều kiện mở confirmation. [Notebook đối chứng offline](reference-r028-responsive-original-already-submitted.ipynb) · [Notebook kết hợp](kaggle-b-r028-responsive-climate-experimental.ipynb)

Đã đối chiếu với nhánh kết hợp sưởi sớm và biên khí hậu 027 trên bốn ca chung, có cùng dữ liệu, simulator, môi trường và số bước. Proxy của 027 là 0.012876322. Responsive gốc tốt hơn 027 1,210%, thắng cả bốn. Bản kết hợp mới tốt hơn 027 1,218%, cũng thắng cả bốn. [Số liệu đối chiếu](ensemble-comparison.json)

Responsive gốc là notebook của thành viên nhóm đã nộp trên Kaggle. Bản đóng gói offline chỉ để tham chiếu và tái lập. Tên tệp có tiền tố `reference` để phân biệt với ứng viên mới.
