# Đối chiếu hướng thermal và reward-dispatch

Ngày 07/12/2026. Kế hoạch bàn giao; chưa có phép đo kết hợp hoặc thay baseline.

| Nhánh | Phạm vi | Trạng thái quan sát |
|---|---|---|
| exp/thermal-residual | Dataset, model nhiệt, diagnostics và design thermal-v2 | V1 đã train, chưa qua gate dự báo; chưa có thermal control policy |
| exp/reward-dispatch | Hàm chi phí/chọn action và các round riêng | Agent khác phụ trách; không tiếp quản hoặc ghi đè state |

Mỗi bên giữ nguyên B0 và starter kit. Mã nguồn, dataset/artifact, environment và scenario cần có fingerprint. Không dùng metric dự báo nhiệt để thay cho local proxy điều khiển.

## Ma trận ablation control cần đo sau này

| Phiên bản | Điều kiện sẵn sàng | Đóng góp được đo |
|---|---|---|
| B0 | Frozen source gốc | Đối chứng chung |
| B0 + thermal | Predictor được chọn, artifact được khóa, tích hợp trong policy riêng và qua smoke | Học mô hình nhiệt |
| B0 + reward-dispatch | Agent kia bàn giao source/hash và kết quả theo protocol | Hàm chi phí/chọn action |
| B0 + thermal + reward-dispatch | Hai thành phần qua kiểm tra riêng, đóng băng bản kết hợp trước khi mở test | Tương tác giữa hai cải tiến |

Tất cả so sánh để kết luận chất lượng control phải cùng scenario, input, simulator, environment và đủ **8.640 bước**. Chốt design/gate của round tích hợp trước khi chạy. Giữ score theo ca, trung bình bằng trọng số, win/loss, worst case, comfort/energy/carbon, runtime và action/guarded-step checks.

Chỉ tái sử dụng kết quả B0 khi fingerprint tương thích hoàn toàn; không ghép kết quả 1.152 bước với mốc 8.640 bước. Không ghi đè `best_local` khi ghép nhánh; chỉ promote sau các gate control và confirmation trong protocol. Giữ nguyên các kết quả âm.

## Truyền thông

Thông báo phạm vi và kết quả v1 được đặt trong `THERMAL-AGENT-HANDOFF.md` tại worktree reward-dispatch theo yêu cầu người dùng; chưa có xác nhận đọc. Người dùng sẽ gửi prompt thông báo trực tiếp qua phiên kia. Không giả định hai phiên có chung mailbox hoặc tự thông báo cho nhau.
