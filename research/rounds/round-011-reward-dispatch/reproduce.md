# Tái lập vòng 011 · Chi phí dispatch theo reward

Base Git `ab4bda9a0bcc71a29db40422287fc47e5a4f8449`.

| Đầu vào | SHA-256 |
| --- | --- |
| B0 | `43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b` |
| `reward-dispatch` | `cbe19f397df95bc7935c590b1219113d753b694076bd6165e15107695191148c` |
| Design theo định dạng hash JSON của runner | `51878011e3135714050249ab6a5505792d8d081890fb8eb988539072b57f7a9e` |
| Simulator theo định dạng hash của runner | `cf2e54e1fb327a87f2f0320cda37f151fbbf372272e441845644c87f34520a75` |
| Adapter | `ded00053685f4838a8ad5fc706de9d4533d2761f1d1f094284708720dde217a7` |

[Design](design.json) · [Manifest và fingerprint từng scenario](manifest.json) · [Lần smoke bị dừng vì lỗi biểu giá](../round-010-reward-dispatch/report.md)

## Môi trường

Chạy từ gốc worktree Kaggle-B bằng PowerShell. Lần đo dùng CPython 3.12.15 trên Windows AMD64. Đọc danh sách package và biến giới hạn thread trong `stages.smoke.environment` của manifest để tái tạo fingerprint. Trong lần chạy này, `$Python` trỏ tới môi trường đã có ở `D:/ML/starter-kit/.venv/Scripts/python.exe`, còn runner tải simulator và dữ liệu từ chính worktree Kaggle-B. Nếu cần chuẩn bị môi trường, dùng `scripts/bootstrap.ps1` như README.

```powershell
$Python = 'D:/ML/starter-kit/.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NUMBA_CACHE_DIR = Join-Path $PWD '.research-cache/numba'
& $Python -m research_lab doctor
& $Python -m unittest discover -s tests -v
Get-FileHash research/policies/b0.py, research/policies/reward_dispatch.py
```

## Smoke và development

Dùng một ID mới để tái lập. Runner có thể dùng lại các kết quả có cùng run key. Để bắt buộc chạy mô phỏng mới với môi trường gốc, dùng một checkout riêng tại base Git và mang sang hai tệp `research/policies/reward_dispatch.py` và `research/rounds/round-011-reward-dispatch/design.json`. Checkout tại base chỉ chứa các kết quả lịch sử từ CPython 3.12.16.

```powershell
$Round = 'round-011-reward-dispatch-repro'
$Candidate = 'reward-dispatch'
& $Python -m research_lab plan --id $Round --design research/rounds/round-011-reward-dispatch/design.json
& $Python -m research_lab resume $Round smoke --candidate $Candidate --workers 2 --budget-seconds 900
& $Python -m research_lab compare $Round smoke --candidate $Candidate
& $Python -m research_lab resume $Round development --candidate $Candidate --workers 2 --budget-seconds 6300
& $Python -m research_lab compare $Round development --candidate $Candidate
& $Python -m research_lab decide $Round --candidate $Candidate
```

`resume` báo exit code 2 khi giai đoạn còn thiếu. Dùng lại cùng ID, stage và hash để tiếp tục. Kiểm tra `result.policy_diagnostics.occupancy_guarded_steps` trong từng episode. Giá trị thiếu tương ứng với không có bước dự phòng. Báo cáo vòng ghi việc áp dụng ngưỡng development và trạng thái confirmation.

## So sánh thay đổi policy

```powershell
git diff --no-index -- research/policies/b0.py research/policies/reward_dispatch.py
```

Exit code 1 của lệnh trên báo có khác biệt.


Vòng gốc bị ngắt sau khi lưu hai episode B0. Lần chạy tiếp theo dùng hai worker với ngân sách 9.228 giây. Hai ca ứng viên Singapore-3 và Denver-2 được đo bằng worker riêng với run key ghi trong validation.json. Các lệnh chuẩn ở trên cũng chạy đủ hai ca này.
