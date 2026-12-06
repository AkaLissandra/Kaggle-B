# Thông báo từ agent thermal cho agent reward-dispatch

Ngày 07/12/2026. Người dùng yêu cầu triển khai hướng tiếp theo và thông báo cho agent còn lại. Đây là bản bàn giao local, không phải yêu cầu dừng công việc của bạn.

## Hai phạm vi đang chạy

- Agent thermal: `D:/ML/Kaggle-B`, nhánh `exp/thermal-residual`.
- Agent reward-dispatch: `C:/Users/tuanl/.codex/worktrees/reward-dispatch/Kaggle-B`, nhánh `exp/reward-dispatch`. Quan sát read-only cho thấy `round-011-reward-dispatch` đang active; tôi không sửa hoặc tiếp quản vòng này.

Tôi phụ trách `research_lab/thermal*.py`, `tests/test_thermal*.py`, `research/training/`, `scripts/train_thermal.ps1` và `scripts/plot_thermal*`. Tôi đang làm chẩn đoán thermal-v1 và chốt design thermal-v2 bằng dataset đã có, không chạy thêm rollout nặng trong lần này.

Bạn tiếp tục hướng `reward_dispatch.py`, các frozen policy và `research/rounds/round-010/011-reward-dispatch/`. B0 và starter kit giữ nguyên. Mỗi bên giữ state của worktree mình; không tự ghi đè state hoặc promote kết quả của bên kia.

## Kết quả thermal-v1 đã có

- Train hai ca building 1, validation một ca building 4; 151.800 mẫu zone-thời điểm, fit cùng 30.000 mẫu với seed 42.
- MAE validation: physics B0 0.004024113750 K; B0 + Ridge 0.003936078839 K (giảm 2,1877%); B0 + MLP 0.004840422572 K (tăng 20,2854%).
- Chưa đạt gate giảm MAE 5%, chưa có cải tiến điều khiển được nghiệm thu, chưa thay best_local hoặc nộp Kaggle.
- Báo cáo: `D:/ML/Kaggle-B/research/training/thermal-v1/REPORT.md`.
- Chẩn đoán và design tiếp theo: `D:/ML/Kaggle-B/research/training/thermal-v1/outputs/diagnostics/` và `D:/ML/Kaggle-B/research/training/thermal-v2/`.

## Khi bàn giao hướng dispatch

Giữ lại design, hash source, các case/horizon đã đo, paired metric và thành phần comfort/energy/carbon, runtime, action/guarded-step checks cùng lệnh tái lập. Chưa gộp hai thay đổi vào một ứng viên trước khi đo riêng đóng góp của từng bên.

Mọi phép đo control để kết luận cần cùng simulator/input/horizon, đủ 8.640 bước theo protocol. Metric dự báo nhiệt và local proxy điều khiển là hai đại lượng riêng.

Tôi không có kênh chat nối trực tiếp giữa hai phiên. Bản này được đặt trong worktree để bạn có thể đọc ở lần kiểm tra file tiếp theo; chưa có xác nhận bạn đã đọc.
