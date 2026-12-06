# Quy trình một vòng nghiên cứu

Mỗi lần nhận “Nghiên cứu vòng tiếp theo”, Codex dùng trạng thái bền vững của repo để hoàn thành một vòng. Mục tiêu là public score nhỏ hơn **0.00953**, là mốc nhóm báo. Xem cách thiết lập môi trường và thao tác Kaggle trong [README](../README.md). Phép đo public lấy từ Kaggle và gắn với submission ref, notebook version và hash policy. [Kaggle Overview](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview)

## 1. Đọc trạng thái và chọn giả thuyết

Chạy `python -m research_lab status` rồi xem [state.json](state.json), [findings.md](findings.md), [backlog.md](backlog.md) và các báo cáo vòng gần nhất. Nếu có submission đang chờ và có quyền đọc, chạy `python -m research_lab sync-score`. Kiểm tra vòng dở dang trước khi tiếp tục. Chỉ tiếp quản vòng đang dở khi phiên này sở hữu vòng hoặc người dùng chỉ định và thành viên khác đã dừng.

Chọn một giả thuyết có thể kiểm chứng bằng các kịch bản đã được phép xem. Đọc delta theo tòa nhà, khí hậu, giờ, occupancy và các thành phần comfort, energy, carbon khi có. Chọn một thay đổi có cơ chế rõ ràng và số biến thể vừa ngân sách. Sử dụng B0 làm tham chiếu dài hạn và policy tốt nhất đã nghiệm thu local làm đối chứng hiện hành. Khi chưa có policy được promote, đối chứng là B0.

## 2. Chốt design và ngân sách

Lưu design JSON rồi gọi `plan` trước khi viết hoặc sửa biến thể. Ví dụ dưới đây minh họa định dạng. Hãy chọn ngưỡng từ dữ liệu development và yêu cầu của nhóm, ghi rõ căn cứ trong design trước khi xem kết quả.

```json
{
  "hypothesis": "Ổn định điểm đặt khi nhiệt độ trong biên sẽ giảm năng lượng mà vẫn giữ comfort.",
  "mechanism": "Các điểm vận hành có chi phí xấp xỉ nhau có thể gây thay đổi action liên tiếp.",
  "intervention": "Ưu tiên giữ điểm đặt hiện tại khi chênh lệch chi phí đủ nhỏ, với điều kiện comfort vẫn đạt.",
  "stop": "Dừng sau khi đo development và xác nhận tối đa một ứng viên đạt ngưỡng hoặc khi hết ngân sách đã chốt.",
  "min_relative_improvement": 0.01,
  "max_relative_group_regression": 0.05,
  "max_scenario_regression": 0.001,
  "development_split": "development",
  "confirmation_split": "confirmation",
  "candidates": {
    "hysteresis": {
      "path": "research/policies/hysteresis.py",
      "class": "HysteresisPolicy"
    }
  }
}
```

`min_relative_improvement` và `max_relative_group_regression` dùng tỷ lệ thập phân. `max_scenario_regression` dùng mức tăng tuyệt đối của local proxy theo scenario. Ghi `development_split`, `confirmation_split`, giới hạn thời gian và lựa chọn ablation trước khi xem kết quả. Cấu hình mặc định ở [config.json](config.json). Ước lượng chi phí theo pilot và giảm số worker nếu tài nguyên hạn chế. `--budget-seconds` giới hạn mỗi lần gọi `resume`. Khi vòng có trần thời gian chung, dùng thời gian đã ghi của các lần chạy để tính phần còn lại. Mỗi thành viên dùng thư mục vòng riêng và nên làm việc trên nhánh hoặc worktree riêng khi Git cho phép.

```powershell
python -m research_lab plan --design <PATH>
```

Ghi lại ID mà lệnh trả về. Xem `research/rounds/<ID>/design.json` và `manifest.json` để kiểm tra control, danh sách scenario và các tham số đã chốt. Khi cần thay đổi điều kiện đánh giá sau khi có kết quả, tạo design cho vòng mới để giữ lịch sử của vòng gốc. Nếu cần làm lại phép đo vì lỗi kỹ thuật, ghi lỗi và kiểm tra fingerprint trước khi resume.

## 3. Chạy theo giai đoạn

Viết biến thể trong `research/policies/` và giữ mã cần thiết để lúc export có thể đóng gói chung với class policy. Policy trả action theo kích thước, dtype và miền giá trị yêu cầu. Tìm zone, AHU và action slot qua metadata. Runtime policy chỉ đọc metadata, action spec, lịch sử quan sát/action được phép và artefact huấn luyện hợp lệ. Nguồn dữ liệu hay mô hình ngoài cần kèm xuất xứ, giấy phép và bằng chứng phù hợp với luật hiện hành. [Kaggle Rules](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/rules)

Thay `<ROUND>` và `<NAME>` bằng ID thật trong các lệnh sau. Dùng cùng một biến thể cho smoke và development. Nếu có nhiều biến thể, chạy lần lượt theo design và budget đã chốt.

```powershell
python -m research_lab resume <ROUND> smoke --candidate <NAME>
python -m research_lab resume <ROUND> development --candidate <NAME>
python -m research_lab compare <ROUND> development --candidate <NAME>
```

Smoke chẩn đoán lỗi chạy và hợp đồng action. So sánh development dùng các cặp scenario đầy đủ, cùng fingerprint dữ liệu và simulator, cùng phiên bản môi trường, cùng horizon và cùng cấu hình. Kiểm tra số scenario, số bước, action và độ hữu hạn của reward. Chọn tối đa một ứng viên đạt điều kiện từ số đo development rồi đóng băng hash trước khi chạy confirmation. Không dùng điểm hoặc log confirmation để sửa biến thể trong cùng vòng. Ghi lần mở confirmation và ID/hash của ứng viên vào báo cáo.

```powershell
python -m research_lab resume <ROUND> confirmation --candidate <NAME>
python -m research_lab compare <ROUND> confirmation --candidate <NAME>
python -m research_lab decide <ROUND> --candidate <NAME>
```

Nếu development bác bỏ giả thuyết, chạy `decide` với ứng viên đã đo, lưu bằng chứng và kết thúc vòng. Nếu job bị ngắt hoặc hết budget, đọc `manifest.json` và gọi lại đúng `resume` cho vòng và giai đoạn đó. Runner chỉ dùng lại kết quả tương thích với đầu vào đã lưu. Giữ trạng thái `partial` cho phần đánh giá còn thiếu và ghi số scenario hoàn tất, nguyên nhân, lệnh resume. Khi chốt vòng mà bằng chứng vẫn chưa đủ, dùng `python -m research_lab decide <ROUND> --candidate <NAME> --inconclusive`.

## 4. Tập đánh giá và metric

- `full` là đúng 30 cặp từ `starter-kit/smart_buildings/training_set.yaml`, dùng cho mốc B0. `pilot` gồm `building_train_1/atlanta_2` và `building_train_4/denver_2`, đều thuộc development.
- `development` mặc định gồm 20 scenario của `building_train_1`, `_2`, `_4`, `_5`. `confirmation` gồm 10 scenario của `building_train_7` và `_8`. Hai tập tách theo tòa nhà và cửa sổ thời tiết. Năm trạm năm 2023 được dùng chung, nên xác nhận này chỉ đo mức chuyển sang tòa nhà và cửa sổ được giữ lại trong phạm vi dữ liệu local. Tránh đọc số liệu riêng của 10 scenario confirmation trong quá trình lựa chọn biến thể, kể cả số liệu lưu từ các vòng trước.
- Với confirmation mới, dùng seed tòa nhà được giữ riêng và weather strip chính thức chưa dùng cho development. Các strip chưa xuất hiện trong 30 cặp là `atlanta_4`, `atlanta_7`, `denver_1`, `denver_4`, `fairbanks_3`, `fairbanks_6`, `phoenix_2`, `phoenix_7`, `singapore_2`, `singapore_5`. Runner kiểm tra cửa sổ theo trạm và dữ liệu nguồn, kể cả biên giờ dùng để nội suy. [Starter kit](https://github.com/smart-buildings-2026/starter-kit)
- Local proxy là `mean_s(abs(total_reward_s / 8640))`, với trọng số bằng nhau và giá trị thấp tốt hơn. Chỉ chốt theo kết quả đủ số bước và khớp danh sách scenario. Dùng số chưa làm tròn, delta tuyệt đối/tương đối, tỷ lệ ca thắng/thua và mức thoái lui lớn nhất. Ghi riêng chi phí thời gian và comfort, energy, carbon khi đo được. Đối chiếu scorer chính thức trên tập được hỗ trợ. [Kaggle Evaluation](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview/evaluation)

Ví dụ tái lập một scenario với seed 500 và `atlanta_4` từ thư mục gốc repo, sau khi đã thiết lập CPython 3.12 trong `starter-kit/.venv`.

```powershell
Push-Location starter-kit
.\.venv\Scripts\python.exe -m smart_buildings.run_floor_generator --seeds 500 --no-pdf --output-dir ../.research-cache/generated-path-check-v1-buildings
.\.venv\Scripts\python.exe -m smart_buildings.run_scenario_generator --buildings ../.research-cache/generated-path-check-v1-buildings/building_0500.yaml --weathers atlanta_4 --output-dir ../.research-cache/generated-path-check-v1
Pop-Location
.\starter-kit\.venv\Scripts\python.exe -m research_lab normalize-scenario .research-cache/generated-path-check-v1/building_0500/atlanta_4
```

Dùng `--output-dir` tương đối với `starter-kit/` và chuẩn hóa từng `config.gin` sinh trên Windows trước khi lên plan. Lệnh chuẩn hóa giữ các trường mô phỏng gốc, chỉ sửa ký tự phân cách đường dẫn trong các literal liên quan. Planner xác nhận các tệp floor plan, zone map và CSV mà Gin tham chiếu cũng là tệp được ghi fingerprint. Với ví dụ trên, dùng `scenario_config.scenarios_dir` là `../.research-cache/generated-path-check-v1` và khai báo `scenario_config.splits` theo dạng `{"generated_confirmation": ["building_0500/atlanta_4"]}`. Chọn `confirmation_split` tương ứng. Khi dùng để ra quyết định, thiết kế trước một tập gồm nhiều tòa nhà và khí hậu phù hợp với giả thuyết. Ghi lại lệnh, seed và dữ liệu nguồn để thành viên khác có thể tái tạo đầu vào. Các tệp sinh trong `.research-cache` nằm ngoài Git.

## 5. Kết luận và chuyển giao

Chỉ promote nếu ứng viên qua development và confirmation, vượt mức cải thiện đã chốt, đạt ngưỡng thoái lui theo nhóm và khớp hợp đồng action. Khi trạng thái đã tiến xa hơn control ghi trong manifest, tạo phép đối chiếu với policy hiện hành trước khi đề xuất cập nhật. Khi ghép các nhánh của nhóm, giữ lại các bản ghi vòng độc lập và kiểm tra lại con trỏ policy tốt nhất qua `status`. Có thể tái dùng các lần đo đã tồn tại khi đầy đủ và fingerprint khớp.

Lưu quyết định trong báo cáo vòng. Ghi bài học vào `research/findings.md`, cập nhật `research/backlog.md` với ưu tiên và điều kiện thử lại. Ghi cả kết quả âm, giới hạn của dữ liệu và trường hợp xấu nhất. Chỉ thực hiện thêm thí nghiệm thuộc design hiện tại. Khi kết thúc một vòng, báo ngắn gọn giả thuyết, control, số kịch bản đã đo, chênh lệch, quyết định và đường dẫn có thể kiểm tra.

Báo mọi ứng viên giảm `local_proxy` trung bình trên các cặp development đủ 8.640 bước, kể cả khi mức giảm dưới ngưỡng nghiệm thu. Nêu mức giảm, số ca thắng, hòa và thua, kết quả theo ca nổi bật và public score nếu đã xác minh. Mọi mức giảm public score đã xác minh xuống dưới 0.00953 đều đạt mục tiêu điểm của nhóm. Chỉ dùng điểm Kaggle để kết luận đã đạt mục tiêu đó.

Nếu có ứng viên đủ điều kiện, chạy `python -m research_lab export <ROUND> --candidate <NAME>`. Notebook phải offline, dùng đúng competition data và gateway, giữ hash của policy đã đo và nằm trong giới hạn Kaggle công bố. Chỉ thực hiện các thao tác nộp khi nhóm đã bật nộp cho đúng tài khoản và thỏa các điều kiện trong README. Lưu submission ref và version, dùng `sync-score` để tra trạng thái sau khi nộp. Giữ runtime local và Kaggle, `local_proxy` và `public_score` ở các trường độc lập. [Kaggle Code Requirements](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview)
