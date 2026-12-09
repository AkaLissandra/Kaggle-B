# Vòng 016 · Giảm sưởi có giới hạn khi tòa nhà chưa có người

**Ứng viên giảm local proxy 0,184% so với B0 và 0,080% so với V1.** Đã xuất notebook offline từ đúng hash đã đo. [Notebook Kaggle](exports/empty-morning-heat.ipynb) · [Kết quả development](development-comparison.json)

Trong giờ đầu của lịch tiện nghi, policy hạ sàn sưởi xuống mức thấp hơn biên danh định 0,40 K khi thời tiết lạnh và cảm biến báo 0 người trong ít nhất 25 phút liên tục. Policy trở về lệnh V1 ngay khi có người hoặc tín hiệu đếm người lỗi. [Thiết kế](design.json) · [Policy](../../policies/empty_morning_heat.py)

Chẩn đoán trên Cloud xác minh nhánh V1 sao chép khớp tuyệt đối với replay gốc ở tám cửa sổ. Reward tăng ở hai cửa sổ vắng 2023-01-02 (9,29%) và 2023-02-20 (6,21%). Cả sáu cửa sổ đi làm giữ cùng action, observation và reward với V1. [Chẩn đoán](snapshot-screen.json)

## Development

Ba policy được đo đủ 8.640 bước trên cùng ba ca. B0, V1 và ứng viên đều qua kiểm tra action ở mọi bước. Scorer starter kit đối chiếu được cả ba ca. Bảng dùng local proxy, giá trị nhỏ hơn là tốt hơn.

| Ca | B0 | V1 | Ứng viên | Bước có hạ sàn sưởi |
| --- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0,042412084583 | 0,042376744445 | 0,042338479809 | 14 |
| `building_train_2/fairbanks_2` | 0,010240592951 | 0,010223274246 | 0,010215838390 | 7 |
| `building_train_4/denver_2` | 0,004636480817 | 0,004629686834 | 0,004629686834 | 0 |
| Trung bình | 0,019096386117 | 0,019076568508 | 0,019061335011 | — |

Ứng viên thắng/hòa/thua **3/0/0** so với B0 và **2/1/0** so với V1. [So sánh đầy đủ](development-comparison.json)

Ở Fairbanks-1, độ lớn phạt tiện nghi chuẩn hóa tăng 0,06423 so với V1. Chi phí năng lượng chuẩn hóa giảm 0,52184 và phát thải chuẩn hóa giảm 1,32387. [Số liệu reward](results/development/empty-morning-heat/building_train_1/fairbanks_1.json)

## Quyết định và notebook

Mức giảm 0,184% so với B0 dưới ngưỡng 1% của quy trình mở confirmation. Vòng dừng ở development với trạng thái `rejected` và đã xuất notebook để chấm Kaggle thủ công. [Quyết định](decision.json) · [Trạng thái](../../state.json)

Bảng development chủ động có ca lạnh với buổi sáng vắng. Điểm public của ứng viên và việc chạy gateway trên Kaggle còn chờ phép chấm trên nền tảng. Notebook đã được kiểm tra hash, dữ liệu cuộc thi, cấu hình offline và mã gateway. [Notebook](exports/empty-morning-heat.ipynb) · [Hồ sơ xuất](exports/empty-morning-heat.json)

## Tái lập kiểm tra

Dùng CPython 3.12 trong `starter-kit/.venv` từ gốc repo. Các lệnh sau chạy lại chẩn đoán hoặc đọc kết quả đã lưu để tái xuất notebook từ policy đóng băng.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
starter-kit/.venv/bin/python research/rounds/round-016-cloud-empty-morning-heat/experiment.py screen
starter-kit/.venv/bin/python research/rounds/round-016-cloud-empty-morning-heat/experiment.py compare-both
```
