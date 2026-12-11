# Vòng round-052-ml-graph-denoised-win

Quyết định `inconclusive`. Hết ngân sách thử nghiệm khi bằng chứng còn thiếu.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 0/10 | planned |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.015964632 | — | 2878.9 |
| `ml-graph-denoised` | 0.015602627 | -0.000362005 | 3349.6 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer. Đối chiếu ghép cặp đầy đủ với B0 và Responsive nằm trong [validation.json](validation.json).

## Đối chiếu ghép cặp 8.640 bước (Windows, official scorer `verified`)

Vòng chạy trên nhánh `main` với đúng `design.json` và policy đã đóng băng từ `round-052-ml-graph-denoised` (`ResponsiveMLGraphDenoisedPolicy`, SHA-256 `3f3d4e0232a445b10716e8b33b199d6a7c91a7f11ddc479aeaf1f545d14aa8dc`), tái sử dụng 4 episode B0 từ `round-000` và chạy mới 8 episode (`ml-graph-denoised`, `responsive`) trong 1.862,5 giây (4 worker, 0 lỗi, 0 fallback, action contract đạt 100%).

| Scenario | B0 (`control`) | Responsive | R052 (`ml-graph-denoised`) | vs B0 | vs Resp | `dE` (vs Resp) | `dC` (vs Resp) | `dProd` (vs Resp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.042412085 | 0.041964724 | **0.041740660** | +1,5831% | +0,5339% | -6.78 | -15.49 | -4.1967 |
| `building_train_1/phoenix_5` | 0.014112973 | 0.014034699 | **0.013763780** | +2,4743% | +1,9304% | -9.87 | -2.27 | -0.1432 |
| `building_train_4/denver_2` | 0.004636482 | 0.004476064 | **0.004357153** | +6,0246% | +2,6566% | -1.37 | -3.85 | -0.0276 |
| `building_train_1/atlanta_2` | 0.002696989 | 0.002600172 | **0.002548917** | +5,4903% | +1,9712% | -0.84 | -1.53 | -0.0541 |
| **Trung bình 4 ca** | **0.015964632** | **0.015768915** | **0.015602627** | **+2,2675%** | **+1,0545%** | **-18.85** | **-23.15** | **-4.4216** |

- **Đánh giá cổng `stop` của `design.json`:** Đạt `eligible: true` trên ngưỡng máy `>= 2,0%` vs B0 (`+2,2675%`, thắng 4/4, `worst_scenario_regression = 0,0`, `worst_relative_group_regression = 0,0`), nhưng **chưa đạt ngưỡng mở `confirmation` đã chốt trong `stop`** (`>= 2,8%` vs B0 và `>= 1,8%` vs Responsive; thực tế `+2,2675%` vs B0 và `+1,0545%` vs Responsive do phạt tiện nghi tăng `-4.1967` trên `fairbanks_1`). Vì vậy không mở `confirmation` (0/10) và đóng vòng ở trạng thái `inconclusive`, giữ nguyên `best_local = B0`.
- **Notebook offline thử nghiệm (`--better-than-b0`):** [`kaggle-b-r052-ml-graph-denoised-experimental.ipynb`](kaggle-b-r052-ml-graph-denoised-experimental.ipynb) (`notebook_sha256: 5b113a5eec22c07293e04bdc2f4ff96f7bbc2fceb304dbff1dcee07e5883766c`, `internet_enabled: false`).
- **Trạng thái public Kaggle:** chưa có.
