# Vòng round-027-climate-ensemble

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở development.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 20/20 | complete |
| smoke | 8/8 | complete |

## development · 5 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.012390624 | — | 3229.8 |
| `climate-ensemble` | 0.012337847 | -0.000052778 | 4501.3 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

Ứng viên kết hợp sưởi sớm vòng 018 trong điều kiện lạnh với biên tiện nghi theo nhiệt độ ở vòng 023. So trên cả năm ca đủ tháng, local proxy giảm 0.426% so với B0, 0.267% so với V1 và 0.196% so với vòng 023. Đã xuất notebook offline theo tiêu chí vượt B0. [Đối chiếu](matched-comparisons.json) · [Notebook](kaggle-b-r027-climate-ensemble-experimental.ipynb)
