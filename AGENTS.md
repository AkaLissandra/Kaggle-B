# NeurIPS Smart Buildings

## Reporting preference (2026-12-09)

- For each completed training or improvement experiment, write one canonical numerical report. Use the existing report file if the experiment already has one; do not create duplicate narrative reports for the same run.
- Report actual measurements, cohort/horizon, baseline comparison, decision and limitations. Clearly state whether weights were newly trained or an existing trained model was reused.
- Do not create screenshots, charts, plots or other visual evidence unless the user explicitly requests them. Keep required raw measurements, datasets, manifests and model artifacts for resume and reproducibility; these are internal data rather than additional narrative reports.
- Do not repeat a completed run solely to create presentation material. Preserve previous experiment records and the notebook release conditions below.

## Research branches (2026-12-07)

- Keep one research direction per branch. New variants of a direction stay on its branch unless their design requires a separate experiment branch.
- `exp/thermal-residual`: shared thermal training infrastructure and the thermal-v1 reference.
- `exp/thermal-v2`: the active data-coverage experiment, comparing fixed Ridge and MLP models on the same cohort.
- `exp/reward-dispatch`: reward-scaled dispatch, owned by the other agent; preserve its completed rounds and negative results.
- `exp/tree-residual`: reserved for a separately designed tree-based residual model; no tree model has been trained yet.
- Keep collection at one worker locally. Branch switching must not change source/input files used by a running experiment. Do not move active cache/output directories or mix incomplete results into another experiment.
- Branch creation does not publish changes. Do not push or merge branches unless requested.

## Hướng phát triển được nhóm chọn ngày 07/12/2026

- Repo này là dự án chính thức; bản `D:/ML/starter-kit` là dự án cũ để tham khảo.
- Bài tập yêu cầu train model thực sự. Ưu tiên học mô hình nhiệt/phần sai số dự báo của B0, bắt đầu bằng Ridge và MLP rồi kiểm tra tích hợp dispatch. Xem `research/training/README.md` và design đã lưu trước khi triển khai.
- Giữ B0 và starter kit bất biến. Không coi việc tinh chỉnh quy tắc là đã hoàn thành yêu cầu train. Lưu dữ liệu/split, seed, artifact, hyperparameter, learning curve và số liệu thực tế cho báo cáo.
- Đánh giá dự báo trên tòa nhà khác train, rồi đánh giá điều khiển riêng bằng rollout ghép cặp đầy đủ. Không dùng MAE dự báo để tự nhận cải thiện điểm điều khiển hoặc cập nhật `best_local`.
- Yêu cầu nộp bài cập nhật ngày 07/12/2026: chỉ xuất notebook dự thi cho người dùng khi ứng viên đã vượt B0 về local proxy điều khiển trên cùng bộ đánh giá đã chốt, cùng simulator/input/horizon và đủ 8.640 bước mỗi scenario, qua các kiểm tra/gate áp dụng của protocol. MAE/RMSE dự báo thấp hơn không thay cho bằng chứng control. Lưu kết quả train không đạt để báo cáo; không xuất notebook giả chỉ bọc B0 hoặc nhúng model không được dùng. Notebook đạt điều kiện nhúng đúng source/artifact đã đo và có hash. Người dùng nộp thủ công; không suy ra quyền auto-submit từ yêu cầu xuất ipynb.

Khi người dùng yêu cầu **“Nghiên cứu vòng tiếp theo”**, hãy tự thực hiện đúng một vòng nghiên cứu trong repo này.

1. Đọc `README.md`, `research/protocol.md`, `research/state.json`, `research/backlog.md` và mục mới nhất trong `research/findings.md`. Chạy `python -m research_lab status` bằng môi trường đã thiết lập. Đồng bộ điểm của các submission còn chờ nếu có quyền đọc Kaggle.
2. Tiếp tục vòng của phiên này hoặc vòng người dùng chỉ định nếu còn dở. Nếu bắt đầu vòng mới, chọn một giả thuyết có đối chứng dựa trên số liệu hiện có, dùng vòng có ID riêng và lưu design trước khi sửa policy. Giữ `research/policies/b0.py` và `starter-kit/` làm mốc.
3. Viết biến thể rồi chạy smoke, development và confirmation khi có ứng viên đạt điều kiện. Dùng cặp kết quả cùng scenario và đủ 8.640 bước để nghiệm thu. Chốt ứng viên trước khi mở confirmation. Dùng các lệnh trong protocol để lưu kết quả, resume, quyết định và xuất notebook.
4. Cập nhật `research/findings.md` và `research/backlog.md` bằng dữ liệu thật, kể cả kết quả âm hoặc chưa đủ bằng chứng. Báo giả thuyết, số scenario, local proxy, quyết định, trạng thái public score nếu có và đường dẫn bằng chứng. Dừng sau một vòng. Nếu hết ngân sách hoặc có lỗi ngoài khả năng xử lý, lưu tiến độ và câu lệnh tiếp tục.

Chỉ gửi notebook lên Kaggle khi nhóm đã bật tùy chọn nộp và thỏa các điều kiện trong README. Giữ kết quả nội bộ và thay đổi của các thành viên khác. Policy chạy qua giao diện hợp lệ ở mọi scenario, sử dụng metadata và quan sát có sẵn tại thời điểm quyết định.
