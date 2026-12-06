# Smart Buildings Research

Từ ngày **07/12/2026**, đây là dự án chính thức của nhóm trong workspace, tại
`D:/ML/Kaggle-B`. Hướng phát triển chính là **huấn luyện mô hình dự báo nhiệt/sai số
của mô hình vật lý và kết hợp với bộ dispatch B0**. Kế hoạch và thiết kế thử nghiệm
nằm trong [research/training](research/training/README.md). B0 và starter kit được
giữ làm đối chứng. Pilot đầu tiên đã train Ridge/MLP và có
[báo cáo kết quả](research/training/thermal-v1/REPORT.md); chưa thay `best_local`.

Bản local được lấy từ `AkaLissandra/Kaggle-B`, commit
`ab4bda9a0bcc71a29db40422287fc47e5a4f8449`. Git đã được kết nối với
`origin = https://github.com/AkaLissandra/Kaggle-B.git`; nhánh `main` theo dõi
`origin/main`. Các thay đổi hướng phát triển ML hiện nằm ở local, chưa commit/push.

Quy trình nghiên cứu cho cuộc thi [NeurIPS Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview). Mục tiêu public score **nhỏ hơn 0.00953**. Nhóm cung cấp mốc này và repo lưu nguồn `team_reported` trong [baseline.json](research/baseline.json).

Sau khi thiết lập, mở Codex tại thư mục gốc và gửi **“Nghiên cứu vòng tiếp theo”**. Codex tra cứu hồ sơ, đặt giả thuyết, sửa policy, chạy đo ghép cặp và cập nhật kết luận. Hướng dẫn nằm ở [AGENTS.md](AGENTS.md) và [protocol](research/protocol.md). Chia sẻ manifest và kết quả nhỏ qua repo nội bộ để phiên Codex mới tiếp tục được.

## Thiết lập Windows

Chạy trong PowerShell tại thư mục gốc. Script ưu tiên môi trường dự án CPython 3.12 có đủ phiên bản package. Nếu cần tạo môi trường mới, script dùng `uv` và lockfile của starter kit. Có thể truyền `-Python` với đường dẫn tới môi trường biệt lập đã chuẩn bị. Nếu chính sách PowerShell chặn việc chạy script, mở shell riêng với `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned` và chạy lại các lệnh trong shell đó.

```powershell
$Python = & .\scripts\bootstrap.ps1 -PassThru
& $Python -m research_lab doctor
& $Python -m research_lab status
& $Python -m unittest discover -s tests -v
```

`doctor` kiểm tra phiên bản CPython và các pin trong `starter-kit/pyproject.toml`. Bootstrap trích nguyên source của B0 từ notebook mẫu và xác thực SHA-256. Giữ starter kit và B0 làm mốc trong suốt quá trình nghiên cứu.

## Chạy và tiếp tục vòng 0

`round-000` đã có manifest. Chỉ chạy `plan --baseline --id round-000` khi thiết lập một bản repo thiếu vòng này. Nếu `status` báo vòng đã đóng, xem lại kết quả bằng `compare` và báo cáo.

```powershell
& $Python -m research_lab status
& $Python -m research_lab resume round-000 smoke
& $Python -m research_lab resume round-000 pilot
& $Python -m research_lab resume round-000 full --workers 2 --budget-seconds 7200
& $Python -m research_lab compare round-000 pilot
& $Python -m research_lab decide round-000
& $Python -m research_lab export round-000
```

`resume` dùng lại các kịch bản có đúng fingerprint và chỉ chạy phần còn thiếu. Một attempt có ngân sách thời gian thực và trả mã `2` khi kết quả còn thiếu. Dùng `--max-new-jobs` để chạy từng đợt nhỏ hoặc lặp lại cùng lệnh `resume` để tiếp tục. `compare` với `full` cần đúng toàn bộ 30 scenario. Xem tiến độ qua `status` và [báo cáo vòng 0](research/rounds/round-000/report.md). Fingerprint của simulator, policy, dữ liệu, cấu hình và môi trường nằm trong manifest. Log của worker nằm ở `.research-cache/logs/`.

## Chạy một vòng mới

Xem [protocol](research/protocol.md) để tạo design với ngưỡng cụ thể trước khi sửa policy. Sử dụng `$Round` và `$Candidate` theo ID thật mà mỗi thành viên đang phụ trách.

```powershell
& $Python -m research_lab plan --design .\design.json
& $Python -m research_lab resume $Round smoke --candidate $Candidate
& $Python -m research_lab resume $Round development --candidate $Candidate
& $Python -m research_lab compare $Round development --candidate $Candidate
& $Python -m research_lab resume $Round confirmation --candidate $Candidate
& $Python -m research_lab compare $Round confirmation --candidate $Candidate
& $Python -m research_lab decide $Round --candidate $Candidate
& $Python -m research_lab export $Round --candidate $Candidate
```

Nếu development không đạt tiêu chí, chạy `decide` để kết thúc vòng. Đặt `--inconclusive` nếu kết thúc khi còn thiếu phép đo. Khi muốn tiếp tục thu thập, dùng `resume` thay vì đóng vòng. Cập nhật [findings](research/findings.md) và [backlog](research/backlog.md) sau mỗi quyết định. Khi các thành viên làm trên nhánh riêng, ghép hồ sơ vòng và đối chiếu candidate với control hiện hành trước khi hợp nhất con trỏ `best_local`.

## Notebook và điểm Kaggle

`export` tạo notebook và hồ sơ kiểm tra hash trong `research/rounds/<id>/exports/`. Có thể chọn tệp đích bằng `--output`. Export gắn competition data, tắt Internet và nhúng mã policy đã đóng băng. Kiểm tra trước khi nộp gồm phiên bản chính xác, giao diện gateway, tên output mà cuộc thi yêu cầu và runtime thực tế trong giới hạn 9 giờ. Xem [Kaggle Overview](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview) và [nguồn đã xác minh](research/sources.md).

Để nộp thủ công, nhập notebook vào Kaggle riêng tư, kiểm tra competition data, lưu một version offline và giữ phiên bản bất biến. Dùng nội dung mà `submission-message` trả về làm mô tả khi nộp để liên kết submission và notebook version. Sau khi Kaggle cấp ref, đăng ký và tra điểm qua CLI Kaggle chính thức đã đăng nhập. Đặt lệnh `kaggle` trong `PATH` của PowerShell và dùng CLI `2.2.5` hoặc bản tương thích với lệnh tra submission và notebook version.

```powershell
& $Python -m research_lab submission-message $Notebook --kernel $Kernel --version $Version
& $Python -m research_lab record-submission $Notebook --ref $SubmissionRef --kernel $Kernel --version $Version
& $Python -m research_lab sync-score --ref $SubmissionRef --wait-seconds 900
```

`sync-score` đọc sổ nộp và cập nhật điểm đã xác minh. Điểm cần gắn với ref, version và hash trước khi đổi `best_public`. Điểm Kaggle đang chờ được giữ lại cho vòng sau. Tiến trình local dùng `local_proxy` từ các episode đầy đủ, với trường riêng cho `public_score`.

Nộp tự động mặc định tắt. Sau khi nhóm đã ủy quyền một đầu mối nộp, có thể cấu hình `research/local.json` với `{"kaggle":{"auto_submit":true,"wait_seconds":900}}`. Dùng tài khoản hợp lệ đã chấp nhận luật và giữ credentials ngoài repo. Lệnh dưới đây yêu cầu version notebook riêng tư đã lưu trên Kaggle, tên output đã đối chiếu với template và quota còn lại. Công cụ kiểm tra lại notebook, output, quota và các lần nộp đang chờ trước khi gửi.

```powershell
& $Python -m research_lab submit $Notebook --kernel $Kernel --version $Version `
  --output-file $OutputFilename --rules-verified --remaining-quota $Quota
```

Nhóm có thể chạy `sync-score` sau khi phiên Codex trước kết thúc. Xem cách công cụ Kaggle xử lý notebook version và submission trong [tài liệu CLI chính thức](https://github.com/Kaggle/kaggle-cli/tree/v2.2.5/docs).
