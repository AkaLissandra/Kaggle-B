# Mô hình nhận diện vùng trống khi V1 vẫn giữ tiện nghi

Vòng 014 dùng nhãn occupancy theo vùng từ reward của simulator để fit hồi quy logistic trên CPU. Dữ liệu đến từ các vùng chưa được V1 nới dải trong lúc occupancy đang giảm. Chỉ xét vùng sát hoặc ngoài biên nhiệt tiện nghi. Mã dự báo dùng lịch sử đếm người, tín hiệu nhiệt, trạng thái bộ điều khiển và metadata vùng. Ngưỡng xác suất, cửa sổ dữ liệu và kiểm tra trên hai tòa nhà tách tập fit được ghi trong [design](../../rounds/round-014-cloud-vacancy/design.json).

Chạy từ gốc repo sau khi môi trường CPython 3.12 qua `research_lab doctor`. Cài dependency theo [hướng dẫn Linux của vòng 013](../cloud-occupancy-risk/README.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.research-cache/xdg"
export MPLCONFIGDIR="$PWD/.research-cache/matplotlib"
export NUMBA_CACHE_DIR="$PWD/.research-cache/numba"
mkdir -p "$XDG_CACHE_HOME/fontconfig" "$MPLCONFIGDIR"
starter-kit/.venv/bin/python research/training/cloud-vacancy/train.py
```

Nếu checkout chưa có vòng 014, tạo manifest bằng lệnh sau trước khi train.

```bash
starter-kit/.venv/bin/python -m research_lab plan --id round-014-cloud-vacancy \
  --design research/training/cloud-vacancy/design.json
```

Mỗi ca dùng 1.440 bước và lưu NPZ vào `.research-cache/round-014-cloud-vacancy/`. Collector thu ở chế độ quan sát trên quỹ đạo V1. Script xuất `model.json` cùng chỉ số holdout vào thư mục vòng và tạo policy tự chứa hệ số tại `research/policies/cloud_vacancy.py`. Điểm điều khiển cần được đo trên các episode ghép cặp đủ 8.640 bước.
