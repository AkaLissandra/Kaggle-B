# Vòng round-028-responsive-climate

Quyết định `rejected`. Chưa đạt tiêu chí đã chốt ở confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 20/20 | complete |
| development | 16/16 | complete |
| smoke | 8/8 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.012928132 | — | 2223.8 |
| `improved` | 0.012719466 | -0.000208666 | 2879.8 |

## confirmation · 10 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006986554 | — | 4581.6 |
| `improved` | 0.006952071 | -0.000034483 | 3332.1 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Kết luận đối chiếu với notebook 0.00939

Trên bốn ca development đủ 8.640 bước, B0 đạt 0.012928132, ClimateAware 023 đạt 0.012896758, ensemble 027 đạt 0.012876322, Responsive gốc đạt 0.012720484 và bản ghép đạt 0.012719466. Cải thiện của bản ghép so với Responsive gốc chỉ **0,0080%**, với 2 thắng, 1 hòa, 1 thua. Responsive gốc thắng cả bốn ca trước ClimateAware 023 và ensemble 027. [So sánh ghép cặp](matched-comparisons.json) · [Đối chiếu 027](ensemble-comparison.json) · [Đánh giá mã notebook](notebook-review.md)

Trên mười ca confirmation đủ 8.640 bước, bản ghép đạt **0.006952071** so với B0 **0.006986554**, giảm **0,494%**, thắng 8 và thua 2. Scorer starter kit đối chiếu đủ mười ca. Ứng viên có 86.400 action hợp lệ, 0 action dự phòng và mức giảm dưới ngưỡng 1%. [Quyết định](decision.json)

Trên ba ca confirmation được chốt riêng để đo với đúng Responsive gốc, bản ghép kém **0,541%**. Atlanta-8 cải thiện 0,015%, Fairbanks-7 kém 0,072% và Phoenix-3 kém 1,752%. Ở Phoenix-3, độ lớn phạt tiện nghi tăng từ 1,973 lên 3,297 trong khi chi phí năng lượng và phát thải hầu như giữ nguyên. Bằng chứng ưu tiên giữ Responsive gốc cho Kaggle. Bản gốc offline giữ nguyên SHA-256 của cell policy. Điểm 0.00939 là số nhóm báo cho notebook tải lên. [Đối chứng trực tiếp](confirmation-vs-responsive.json) · [Responsive gốc offline](reference-r028-responsive-original-already-submitted.ipynb) · [Notebook kết hợp](kaggle-b-r028-responsive-climate-experimental.ipynb)
