# Vòng 017 · Học cách chọn lệnh sưởi từ reward mô phỏng

Baseline là `EmptyMorningHeatPolicy` đã đo ở vòng 016, SHA-256 `908dd6cfbb3f9247bfc5e2de364f3fee4e163c5aef4ad9b6c35fc811102bbc52`. [Notebook của baseline](../round-016-cloud-empty-morning-heat/exports/empty-morning-heat.ipynb) · [Kết quả vòng 016](../round-016-cloud-empty-morning-heat/report.md)

Ba phương án thay đổi tốc độ sưởi khi baseline đã bắt đầu preheat. Mỗi nhãn là chênh lệch reward thật trên cửa sổ 60 phút, gồm 30 phút can thiệp và 30 phút theo dõi sau đó. Phần fit Ridge sử dụng các ca của building 1 và 2. Phần kiểm tra dùng riêng building 4 và 5. Dữ liệu mô phỏng chỉ tạo nhãn. Policy lúc chạy dùng lịch tiện nghi, nhiệt độ quan sát, tải coil gần đây và hệ số đã lưu. [Thiết kế](design.json)

## Chạy trên Codex Cloud

Từ thư mục gốc repo, tạo môi trường CPython 3.12 theo lockfile bằng `uv sync --frozen --no-install-project` trong `starter-kit/` nếu chưa có `.venv`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.research-cache/xdg"
export MPLCONFIGDIR="$PWD/.research-cache/matplotlib"
export NUMBA_CACHE_DIR="$PWD/.research-cache/numba"
mkdir -p "$XDG_CACHE_HOME/fontconfig" "$MPLCONFIGDIR"
starter-kit/.venv/bin/python -m research_lab doctor
starter-kit/.venv/bin/python research/rounds/round-017-cloud-heating-lookahead/train.py
```

`train.py` lưu tập huấn luyện, hệ số, kết quả đánh giá tách tòa nhà và policy tự chứa. Nếu `screen.json` chọn một chiến lược, chạy phép đo đầy đủ sau.

```bash
starter-kit/.venv/bin/python research/rounds/round-017-cloud-heating-lookahead/evaluate.py
```

Trình đánh giá tự tái sử dụng episode baseline vòng 016 khi fingerprint đầu vào, simulator, adapter và môi trường khớp. Mỗi episode mới hoàn tất được lưu riêng. Notebook mới chỉ được xuất khi local proxy trung bình thấp hơn baseline qua đủ các cặp 8.640 bước. Điểm Kaggle là kết quả của lượt chấm riêng trên nền tảng.
