# Vòng 018 · Giảm nhịp sưởi sớm và dành giờ cuối cho hồi nhiệt

Vòng 017 ghi nhận mức cải thiện ở cửa sổ ngắn nhưng điểm đủ episode tăng 0,430% so với `empty-morning-heat`. Ở Denver-2, hệ số tự chỉnh thời lượng sưởi cuối episode tăng từ 0,65 lên 4,0. Kết quả này dẫn đến thử lại với một cửa sổ sớm duy nhất. [Vòng 017](../round-017-cloud-heating-lookahead/report.md)

Ứng viên dùng 65% mức tăng nhiệt của baseline trong sáu bước, bắt đầu 90 phút trước giờ tiện nghi và chỉ khi baseline đã bật preheat. Từ mốc 60 phút, policy áp dụng đích hồi nhiệt bình thường. Chốt biến thể trước khi chạy đối chứng lại. [Thiết kế](design.json) · [Policy](heating_lookahead.py)

## Tiếp tục đo

Từ thư mục gốc repo với môi trường đã cài theo lockfile, chạy các lệnh sau. Runner tiếp tục từ các kết quả đầy đủ có fingerprint hợp lệ và so sánh với `empty-morning-heat`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
starter-kit/.venv/bin/python research/rounds/round-018-cloud-early-heating/run_full.py
```
