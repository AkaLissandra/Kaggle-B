# Chẩn đoán thermal-v1

Phân tích từ dataset và model đã đóng băng; không train lại và không chạy rollout mới.

## Kiểm tra dữ liệu

Hash dataset/model khớp báo cáo gốc; MAE/RMSE/P95 tái tạo khớp trong 1e-12 K.
Tổng số mẫu: 151,800. Không có cặp bước-zone trùng hoặc thiếu.

## Khác biệt feature train-validation

6.62% mẫu validation có ít nhất một feature ngoài min/max của toàn bộ train.
Đây là chỉ báo mô tả, không phải xác suất model sai.

| Feature | Chênh trung bình / std train | Ngoài khoảng train |
|---|---:|---:|
| temperature_c | +0.730 | 0.05% |
| supply_minus_zone_k | +0.658 | 0.00% |
| load_w_m2 | +0.585 | 0.86% |
| gain_times_area | +0.538 | 0.00% |
| coil_w_m2 | -0.308 | 0.00% |
| mode_gain_w_m2 | -0.224 | 0.00% |
| observer_noise_k | -0.196 | 0.24% |
| air_conductance_w_m2k | -0.139 | 0.00% |
| mass_gap_k | -0.127 | 0.00% |
| log_area_m2 | -0.009 | 5.56% |
| physics_delta_k | +0.002 | 0.00% |
| mass_coupling_w_m2k | Hằng trên train | 0.00% |
| comfort_mode | +0.000 | 0.00% |

## Lỗi validation theo chế độ HVAC

Chế độ được suy ra từ action đã áp dụng trong feature, không đọc trạng thái ẩn của simulator.
| Mode | Model | Mẫu | MAE (K) | Thay đổi so physics |
|---|---|---:|---:|---:|
| air_cooling | physics | 26441 | 0.0048481 | +0.00% |
| air_cooling | persistence | 26441 | 0.0097024 | +100.13% |
| air_cooling | mlp | 26441 | 0.0042011 | -13.35% |
| air_cooling | ridge | 26441 | 0.0054324 | +12.05% |
| air_warming (ít mẫu) | physics | 19 | 0.0040281 | +0.00% |
| air_warming (ít mẫu) | persistence | 19 | 0.0147336 | +265.77% |
| air_warming (ít mẫu) | mlp | 19 | 0.0051636 | +28.19% |
| air_warming (ít mẫu) | ridge | 19 | 0.0140623 | +249.11% |
| idle | physics | 35640 | 0.0034128 | +0.00% |
| idle | persistence | 35640 | 0.0087956 | +157.72% |
| idle | mlp | 35640 | 0.0053146 | +55.73% |
| idle | ridge | 35640 | 0.0028205 | -17.35% |

## Zone có lỗi MLP lớn nhất trên validation

Zone là chỉ số local để chẩn đoán, không phải feature của model.
| Zone | Mẫu | MAE MLP (K) | Thay đổi so physics |
|---|---:|---:|---:|
| 22 | 1150 | 0.0155534 | +8.88% |
| 4 | 1150 | 0.0122100 | +12.03% |
| 17 | 1150 | 0.0117175 | +16.14% |
| 35 | 1150 | 0.0108088 | +6.82% |
| 41 | 1150 | 0.0105791 | +50.04% |
| 37 | 1150 | 0.0102478 | +44.92% |
| 0 | 1150 | 0.0096310 | +37.09% |
| 9 | 1150 | 0.0082463 | +24.42% |
| 52 | 1150 | 0.0079205 | +7.99% |
| 30 | 1150 | 0.0075882 | +3.24% |

## Thời điểm và chế độ comfort

Bảng đầy đủ theo decision_hour, episode_day, comfort_mode và support nằm trong groups.csv/diagnostics.json.
Giờ được tính từ reset_timestamp + step × 300 giây; không coi đó là timestamp thu nhận cảm biến.

## Giới hạn

- Exploratory analysis of an already inspected development validation scenario.
- Feature shift and group errors are associations, not causal attribution.
- Hourly labels are decision-local wall time, not sensor acquisition timestamps.
- Row counts are correlated zone-time samples; no independence or significance claim.
- Outside-range flags are descriptive and not calibrated uncertainty estimates.

Không thay B0, model, best_local hoặc kết quả control. Mọi design mới được ghi riêng ở thermal-v2.
