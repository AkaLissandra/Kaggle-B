# Vòng 018 · Giảm nhịp sưởi sớm và dành giờ cuối cho hồi nhiệt

Vòng 017 ghi nhận mức cải thiện ở cửa sổ ngắn nhưng điểm đủ episode tăng 0,430% so với `empty-morning-heat`. Ở Denver-2, hệ số tự chỉnh thời lượng sưởi cuối episode tăng từ 0,65 lên 4,0. Kết quả này dẫn đến thử lại với một cửa sổ sớm duy nhất. [Vòng 017](../round-017-cloud-heating-lookahead/report.md)

Ứng viên dùng 65% mức tăng nhiệt của baseline trong sáu bước, bắt đầu 90 phút trước giờ tiện nghi và chỉ khi baseline đã bật preheat. Từ mốc 60 phút, policy áp dụng đích hồi nhiệt bình thường. Chốt biến thể trước khi chạy đối chứng lại. [Thiết kế](design.json) · [Policy](heating_lookahead.py)

## Kết quả đủ 8.640 bước

Local proxy giảm **0,082%**, từ **0,016300959** xuống **0,016287649**. Ứng viên thắng 2 ca và thoái lui 0,00007% ở Phoenix-1. Scorer starter kit đối chiếu đủ ba ca. [Kết quả](development.json)

| Ca | Baseline | Ứng viên | Mức cải thiện |
| --- | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0,042338480 | 0,042299185 | 0,09281% |
| `building_train_4/denver_2` | 0,004629687 | 0,004629053 | 0,01370% |
| `building_train_5/phoenix_1` | 0,001934709 | 0,001934711 | -0,00007% |

Hệ số tự chỉnh cuối episode Denver-2 là 0,65 ở cả hai policy, so với 4,0 ở ứng viên vòng 017. Đã xuất notebook Kaggle từ đúng mã ứng viên đã đo. [Notebook](heating-lookahead.ipynb)

Vòng tiếp theo có thể tối ưu reward trên nhiều buổi sáng liên tiếp và đưa hệ số tự chỉnh preheat vào trạng thái của mô hình. Phép đo đó kiểm tra trực tiếp việc tiết kiệm ở ngày hiện tại có làm tăng thời gian sưởi và chi phí các ngày sau hay không.

## Tiếp tục đo

Từ thư mục gốc repo với môi trường đã cài theo lockfile, chạy các lệnh sau. Runner tiếp tục từ các kết quả đầy đủ có fingerprint hợp lệ và so sánh với `empty-morning-heat`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
starter-kit/.venv/bin/python research/rounds/round-018-cloud-early-heating/run_full.py
```
