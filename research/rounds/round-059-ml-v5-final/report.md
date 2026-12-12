# Vòng round-059-ml-v5-final

Quyết định `accepted`. Đạt tiêu chí ở cả development và confirmation.

| Giai đoạn | Job hợp lệ | Trạng thái |
| --- | ---: | --- |
| confirmation | 30/30 | complete |
| development | 12/12 | complete |
| smoke | 6/6 | complete |

## development · 4 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.015344015 | — | 4737.3 |
| `b0` | 0.015964632 | — | 2878.9 |
| `ml-v5-final` | 0.015338812 | -0.000005203 | 5323.8 |

## confirmation · 10 scenario

| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |
| --- | ---: | ---: | ---: |
| `control` | 0.006677764 | — | 6076.1 |
| `b0` | 0.006986554 | — | 5083.6 |
| `ml-v5-final` | 0.006671986 | -0.000005778 | 4852.5 |

Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.

## Kết quả Public Leaderboard (Bản nộp cuối cùng)

- **Public score:** **0.00914** (cao nhất toàn đội, vượt mục tiêu nhóm **≤ 0.00930** tới **0.00016**, đánh dấu là bản nộp cuối cùng ngày 12/12/2026; nguồn `team_reported`, chưa gắn `submission_ref` / `notebook_version` để đồng bộ CLI).
- **So với các mốc trước:** giảm **0.00039** (**+4,09%**) so với B0 (**0.00953**), giảm **0.00038** (**+3,99%**) so với V1 `flow-matched-dispatch` (**0.00952**), và giảm **0.00025** (**+2,66%**) so với `ResponsiveDispatchPolicy` (**0.00939**).
- **Danh tính bản nộp:** `ResponsiveMLV5FinalPolicy` · policy SHA-256 `8e9878e3f08b8cd1f2bed4b5637ec8095e1d69d58938faa0c04c8ee5d802a497` · notebook SHA-256 `03bb9efc0b15e17041baa8ef359dca399fe1161c4fcafcf45c07f2f56e3a0a7e`.
- **Hồ sơ lưu trữ:** [public-score.json](public-score.json) · [Notebook tham chiếu đã nộp](reference-r059-ml-v5-final-already-submitted.ipynb)

