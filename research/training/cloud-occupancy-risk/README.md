# Tái lập huấn luyện occupancy trên Codex Cloud

Vòng `round-013-cloud-occupancy-risk` dùng simulator và 7 scenario có sẵn từ starter kit. Kiểm tra [design đã đăng ký](../../rounds/round-013-cloud-occupancy-risk/design.json) để xem cách chia tòa nhà, các đặc trưng, và tiêu chí mở đối chứng điều khiển. Mỗi lượt thu thập chạy 4.320 bước trên quỹ đạo V1. Nhãn là occupancy theo vùng từ reward của bước đã chạy. Policy chỉ dùng các đặc trưng hình thành trước khi gửi action.

Từ thư mục gốc, dùng CPython 3.12 và các package theo lockfile.

```bash
(
  cd starter-kit
  UV_CACHE_DIR=/workspace/.uv-cache uv sync --frozen --no-install-project --python python3
)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.research-cache/xdg"
export MPLCONFIGDIR="$PWD/.research-cache/matplotlib"
export NUMBA_CACHE_DIR="$PWD/.research-cache/numba"
python_path=starter-kit/.venv/bin/python
"$python_path" -m research_lab doctor
"$python_path" research/training/cloud-occupancy-risk/collect.py
"$python_path" research/training/cloud-occupancy-risk/fit.py fit
"$python_path" research/training/cloud-occupancy-risk/fit.py screen
```

Tệp NPZ và bản ghi provenance theo scenario nằm trong `.research-cache/round-013-cloud-occupancy-risk/`. Collector dùng lại tệp đã hoàn tất khi hash của mã, dữ liệu, cấu hình và môi trường khớp. Lệnh fit xuất hệ số thành JSON và tạo policy Python với hệ số nhúng. Lệnh screen chỉ đọc các ca tách khỏi tập fit và lưu kết quả từng ca.

Để tạo vòng trên checkout sạch chưa có manifest, chạy lệnh sau trước khi thu thập.

```bash
"$python_path" -m research_lab plan --id round-013-cloud-occupancy-risk \
  --design research/training/cloud-occupancy-risk/design.json
```

Các kết quả phân loại tóm tắt những lượt vùng-bước đủ điều kiện. Ước lượng tác động lên điểm yêu cầu chủ động chạy policy trên các episode ghép cặp 8.640 bước.
