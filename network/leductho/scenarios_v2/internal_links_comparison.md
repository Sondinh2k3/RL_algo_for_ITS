# leductho — `sumo.internal_links`: tắt (R1) so với bật (v2)

Đo ngày 2026-12-01 theo mục 4.3 của `HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md`. Cả hai lần dùng cùng
thiết lập v2 (`time_to_teleport: 300`, warm-up eval 300 s, fixed-time ở chu kỳ gốc 128/156/142 s),
chỉ khác `internal_links`.

## Khả năng thông qua (stage `calibrate`, flat / balanced, trung bình 2 seed)

| | tắt (`--no-internal-links true`) | bật |
|---|---:|---:|
| D_cap (veh/h) | 4805 | 4838 |
| delay tại ρ = 0,5 (s) | 81,8 | 82,2 |
| ngưỡng delay free/moderate, ρ = 0,55 (s) | 85,9 | 88,0 |
| ngưỡng delay moderate/heavy, ρ = 0,85 (s) | 142,8 | 141,0 |
| D_cap/2 đạt, 2·D_cap trượt | có / có | có / có |

D_cap gần như không đổi (+0,7%, nhỏ hơn độ nhiễu của tiêu chí quanh ngưỡng chèn 0,97). Khi bật,
ở tải vượt khả năng thông qua tỷ lệ chèn cao hơn một chút và delay cao hơn (ví dụ 2·D_cap:
chèn 0,707 so với 0,660, delay 332 s so với 306 s): xe kẹt lại trong nút giao và hàng chờ tràn
ngược, đúng hiện tượng mà `--no-internal-links` loại bỏ.

## Thời gian chạy một episode (fixed-time, 300 s warm-up + 3600 s, máy 16 luồng, không tải khác)

| kịch bản | tắt | bật | chậm thêm |
|---|---:|---:|---:|
| real_base (4703 veh/h) | 23,2 s | 39,6 s | +71% |
| test-000 (heavy, ρ = 0,96, double_peak) | 76,7 s | 91,1 s | +19% |

Thời gian calibrate (cả stage): 415 s (tắt) và 769 s (bật); số sau bị đo khi máy đang chạy việc
khác nên chỉ mang tính tham khảo.

## Detector và feature

Làn internal (id bắt đầu bằng `:`) không thuộc `controlled_lanes` nên không vào feature. Test
`tests/test_scenarios_v2.py::test_internal_links_same_feature_shapes` chạy một episode với mỗi
thiết lập, kiểm tra observation có cùng shape, giá trị hữu hạn và không có làn internal trong
`TrafficSignal.lanes`. Test hồi quy legacy (`--no-internal-links`) vẫn pass.

## Kết luận

Giữ `sumo.internal_links: true` cho các run R2 (chậm thêm 20–70% mỗi episode). Kết quả chạy với
`internal_links: false` (R1) **không so trực tiếp** được với kết quả mới; R1 phải được eval lại
với thiết lập mới.
