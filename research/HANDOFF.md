# Bàn giao Kaggle-B

**Chiến dịch đã hoàn tất (12/12/2026).** Bản nộp cuối cùng **Vòng 059 (`ResponsiveMLV5FinalPolicy`)** đã đạt điểm Public Leaderboard cao nhất của nhóm **0.00914** (`team_reported`), vượt xa mục tiêu **≤ 0.00930** (**−0.00016**), cải thiện **−0.00039 (+4,09%)** so với B0 (**0.00953**) và **−0.00025 (+2,66%)** so với Responsive Dispatch (**0.00939**).

- **Bản nộp cuối cùng & `best_local` hiện hành trên `main`:** **Vòng 059 (`round-059-ml-v5-final`, `ResponsiveMLV5FinalPolicy`)** — policy SHA-256 `8e9878e3...`, notebook SHA-256 `03bb9efc...`. Đạt **0.015339** (**+3,920% vs B0**, thắng 4/4) trên `development` 8.640 bước, **0.006672** (**+4,5025% vs B0**, thắng 10/10, nhanh hơn B0) trên `confirmation` 10 ca giữ riêng (`building_train_7`/`_8`), và **0.00914** trên Kaggle Public Leaderboard. [Hồ sơ điểm public](rounds/round-059-ml-v5-final/public-score.json) · [Notebook tham chiếu đã nộp](rounds/round-059-ml-v5-final/reference-r059-ml-v5-final-already-submitted.ipynb) · [Báo cáo R059](rounds/round-059-ml-v5-final/report.md)
- **Các mốc công bố trước đó:** B0 (`0.00953`), V1 `flow-matched-dispatch` (`0.00952`), Responsive Dispatch (`0.00939`, notebook tham chiếu `reference-r028-responsive-original-already-submitted.ipynb`).
- **Tiến trình nhánh ML + vật lý trên `main` (R055 → R059):**
  - R055 (`ResponsiveMLV2HybridPolicy`): hệ 3 mô hình ML V2 Softmax (LOBO 99,94% precision) + điện bơm theo AHU + tinh chỉnh cục bộ 2 lượt; dev `+3,388%` vs B0.
  - R056 (`ResponsiveMLV3UnifiedPolicy`, promoted): gia cố 30 ngày + hạ nhiệt bồn nồi hơi theo cột áp + vector hóa GBDT; dev `+3,762%`, confirm 10 ca `+4,013%` vs B0.
  - R058 (`ResponsiveMLV4CleanBoilerPolicy`, promoted): vá lỗi bỏ đói nồi hơi lúc preheat (`not _cur_now and p_bar >= 0.05`); dev `+3,887%`, confirm 10 ca `+4,420%` vs B0.
  - R059 (`ResponsiveMLV5FinalPolicy`, **final submission — Public 0.00914**): tổng hợp biên Pareto R056 + R058, xả bồn sớm `14:30` thời tiết không đóng băng và nhận diện ngày lễ nhanh; dev `+3,920%`, confirm 10 ca `+4,5025%` vs B0.
- **Các ràng buộc nghiên cứu đã tuân thủ:** giữ lưới 680 điểm, đối chứng B0 và Responsive gốc, dùng cặp đủ 8.640 bước cho quyết định, không đụng `building_train_7`/`_8` khi huấn luyện/chọn biến thể, và gắn nhãn bản đã nộp bằng tiền tố `reference-` và hậu tố `-already-submitted`. [Hướng dẫn làm việc](../AGENTS.md) · [Quy trình nghiên cứu](protocol.md)

## Nhánh nghiên cứu

| Nhánh Git | Nội dung |
| --- | --- |
| `exp/qualify-early-heating` | Vòng 019–022 và notebook sưởi sớm |
| `exp/023-climate-aware` | Biên tiện nghi theo khí hậu |
| `exp/024-residual-ridge` | Dự báo tải nhiệt bằng Ridge |
| `exp/025-horizon-dispatch` | Dispatch dự báo ba bước |
| `exp/026-tariff-dispatch` | Trọng số giá điện |
| `exp/027-climate-ensemble` | Ghép chiến lược khí hậu |
| `exp/028-responsive-climate` | Phân tích Responsive và bản ghép theo khí hậu |
| `exp/029-responsive-cooling-guard` | Biên dự phòng làm mát |
| `exp/030-responsive-ahu-warmup` | Hồi nhiệt theo từng AHU |
| `exp/031-responsive-pressure-reset` | Xếp hạng dispatch theo áp suất đã hạ |
| `exp/032-responsive-pressure-trim` | Hạ áp sau dispatch, giữ lưu lượng |
| `exp/033-responsive-adaptive-observer` | Hồi quy Ridge online để bù trễ cảm biến |
| `exp/034-responsive-measured-actuation` | Dùng cảm biến tái dựng lượng nhiệt cấp |
| `exp/035-responsive-coast-control` | Tích nhiệt để nghỉ quạt bước sau |
| `exp/036-responsive-partial-departures` | Gán một phần lượt rời đi qua tín hiệu nhiệt |
| `exp/037-responsive-vacancy-pressure` | Ghép phát hiện vùng trống và hạ áp |
| `exp/038-deadband-pulse-coast` | Deadband pulse-coast (đóng `inconclusive` ở sàng lọc: `+0,2049%`, Denver `-0,553%`) |
| `exp/039-ml-occupancy-attribution` | GBDT 2-bước gán rời đi + giải phóng dải kép + R032 (`+1,1435%` 4/4 ca sàng lọc) |
| `exp/040-ml-hybrid-dispatch` | GBDT có chặn vật lý + nạp/xả boiler + lead time toàn cục + R032 (`+1,6944%` 6/6 ca sàng lọc) |
| `exp/051-ml-twostage-occupancy` | GBDT 2 tầng (2-step + 3-step ban ngày, 0 FP thêm) + warm-start Ngày 1 + nhả 6 K riêng Responsive + hoãn sưởi vùng ấm (`+1,9347%` 6/6 ca vs Resp, `+0,2444%` vs R040) |
| `exp/052-ml-graph-denoised` | Hệ 3 mô hình ML (Thermal Denoiser `-64%..-72%` MAE + `zone_map` + `eligible-only` 2 tầng, giảm 40% FP) + `lead_scale` p95 (`< 285 K`) + đệm rạng sáng (`+2,9208%` 6/6 ca vs Resp, `+1,0055%` vs R051) |
| `main` (R055–R059) | Hoàn tất nhánh ML V2 Softmax + vá nồi hơi preheat + tổng hợp biên Pareto R059 (`ResponsiveMLV5FinalPolicy`): dev `+3,920%`, confirm 10 ca `+4,5025%` vs B0, **bản nộp cuối cùng đạt Public Leaderboard 0.00914** |

Chiến dịch đã chốt trên nhánh `main` với bản nộp cuối cùng Vòng 059 ([Báo cáo R059](rounds/round-059-ml-v5-final/report.md) · [Hồ sơ điểm public](rounds/round-059-ml-v5-final/public-score.json) · [Notebook tham chiếu đã nộp](rounds/round-059-ml-v5-final/reference-r059-ml-v5-final-already-submitted.ipynb)).


