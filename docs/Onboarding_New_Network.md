# Đưa một mạng mới vào huấn luyện (bộ kịch bản v2)

Tài liệu này mô tả các bước để huấn luyện MGMQ-PPO trên một mạng SUMO mới, từ file mạng tới
bộ kịch bản đã hiệu chỉnh và model. Mọi mức tải được tính **tương đối theo khả năng thông qua
của chính mạng đó** (ρ = D / D_cap), nên cùng một spec mặc định cho ra các tình huống tương
đương trên mọi mạng. Không cần viết code riêng cho từng mạng. Chi tiết thiết kế:
`HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md`.

## 1. Chuẩn bị `network/<net>/`

| File | Bắt buộc | Ghi chú |
|---|---|---|
| `<net>.net.xml` | có | Mạng SUMO, có các nút đèn (`tlLogic`). Nên build kèm làn internal (mặc định của netconvert), vì v2 chạy với `sumo.internal_links: true`. |
| `<net>.rou.xml` | có | Định nghĩa vType. Hỗn hợp xe lấy từ `vTypeDistribution` đầu tiên trong file này. Nếu không có distribution, khai báo `vehicle_mix` trong file ghi đè spec (mục 4). |
| `detector.add.xml` | có | Detector E2 (`laneAreaDetector`) trên các làn đi vào nút đèn. Nên dài ít nhất `min(chiều dài làn, 100 m)`: khi hàng chờ dài hơn detector, giá trị đo bị bão hòa và agent không phân biệt được tắc vừa với tắc nặng. Pipeline chỉ cảnh báo, không tự sửa detector. |
| `<net>.sumocfg` | không | Chỉ để mở bằng sumo-gui. |
| file nhu cầu thật | không | Ví dụ `<net>-base.rou.xml`. Dùng làm kịch bản `real_base` (val/test) và để tính `base_ratio`. |

Mạng cần có cạnh ở mép mạng: cạnh đi ra từ một nút biên (nguồn) và cạnh đi vào một nút biên
(đích). Pipeline tự tìm các cạnh này.

## 2. Tiền xử lý nút giao

```bash
python scripts/preprocess_network.py --network <net>
```

Sinh `network/<net>/intersection_config.json` (làn theo hướng, detector, pha). Nút đèn không có
detector E2 sẽ bị môi trường bỏ qua.

## 3. (Tùy chọn) Nhu cầu thật

Nếu chỉ có trip từ OD thật với vType trừu tượng, chuyển thành file route dùng vType cụ thể:

```bash
python tools/fix_demand_vtypes.py --network <net> --input <od>.rou.xml --output <net>-base.rou.xml
```

## 4. Sinh bộ kịch bản

```bash
python scripts/build_scenarios.py --network <net> --jobs 8
```

Kết quả nằm trong `network/<net>/scenarios_v2/`:

| File | Nội dung |
|---|---|
| `network_profile.json` | nguồn/đích ở mép mạng, trục chính (PCA), nút đèn đầu tiên của mỗi nguồn, độ phủ detector, hỗn hợp xe |
| `calibration.json` | **D_cap**, các điểm đã thử, ngưỡng delay dùng để gán nhãn regime, `base_ratio` |
| `<split>/<id>.rou.xml` | các kịch bản (train 160, val 24, test 48, ood 16 theo mặc định) |
| `manifest.json` | schema v2: tham số đã bốc, chỉ số fixed-time, `regime_actual`, `status`, reward fixed-time theo seed |
| `report.md` | bảng tóm tắt; **đọc file này trước khi train** |

Trong `report.md`, kiểm tra:

- D_cap và bảng calibration: tỷ lệ chèn giảm dần, delay tăng dần theo ρ. Dòng *Monotonicity*
  phải là `True`/`True`.
- `base_ratio` (nếu có nhu cầu thật): giá trị gần 1 nghĩa là nhu cầu thực tế đã sát giới hạn.
- Số kịch bản theo split × regime thực tế. Mỗi regime (free, moderate, heavy, oversat) nên có đủ
  chỉ tiêu. Pipeline tự sinh bù tối đa 3 vòng và in cảnh báo nếu vẫn thiếu.
- Danh sách kịch bản `broken`: chỉ gồm lỗi SUMO / *not allowed* / *No route*, kẹt chết
  (không xe nào tới đích suốt ≥ 600 s khi mạng còn > 50 xe), hoặc tỷ lệ chèn < 0,5. Kịch bản
  ùn tắc nặng **không** bị loại.
- Độ phủ detector và độ bão hòa theo regime.

Ghi đè spec (chỉ khi cần) bằng `network/<net>/scenario_spec_v2.yml`. File này chỉ chứa phần khác
với `src/config/scenario_spec_default.yml`, và được gộp sâu vào spec mặc định. Ví dụ leductho:

```yaml
base_file: leductho-base.rou.xml
```

Các tùy chọn hay dùng:

- `--stages analyze,calibrate`: chỉ phân tích và hiệu chỉnh. Mỗi giai đoạn có cache theo hash
  đầu vào; `--force` để chạy lại toàn bộ.
- `--splits val`: chỉ sinh/kiểm định một split.
- `--n-scale 0.1`: thu nhỏ mọi split để thử nhanh.
- `--config <yaml>`: YAML chứa hàm reward, môi trường và khối `sumo:` (mặc định
  `src/config/model_config.yml`). Kịch bản phải được kiểm định với **đúng** thiết lập SUMO và
  reward dùng khi train, vì nhãn regime và reward fixed-time phụ thuộc vào chúng.

Thời gian tham khảo (16 luồng, `--jobs 8`): calibration leductho khoảng 7 phút; toàn bộ pipeline
xem bảng *Build* trong `report.md`.

## 5. Train

Trong `src/config/model_config.yml`, đặt `network.name: <net>` (hoặc truyền `--network <net>`),
`net_file`, `route_files` (file vType). Khối `network.scenarios` mặc định đã trỏ tới
`scenarios_v2/manifest.json` với `sampling: by_regime`.

```bash
python scripts/train_mgmq_ppo.py --network <net>
```

Script in số kịch bản theo regime và cảnh báo nếu manifest được build với thiết lập SUMO khác.
Trong lúc train, cứ `val_every` iteration thì chạy val (24 kịch bản + `real_base`, 2 seed). Điểm
chọn checkpoint là mức cải thiện so với fixed-time, lấy trung bình theo regime. Kết quả từng
kịch bản được ghi vào `val_history.csv` trong thư mục trial. Dừng sớm sau 8 lần val không cải
thiện quá 0,003.

## 6. Eval

```bash
# fixed-time và AI trên cùng một lưới: {test, ood, real_base} × {chu kỳ gốc, chu kỳ lẫn lộn} × 3 seed
python tools/eval_baseline_reward.py --network <net> --scenario-split test,ood,base \
    --cycle-grid "native;mixed:<C_1>,<C_2>,..." --sumo-seeds 0,1,2 --out-prefix eval_results/ft_<net>
python scripts/eval_mgmq_ppo.py --checkpoint <ckpt> --network <net> --scenario-split test,ood,base \
    --cycle-grid "native;mixed:<C_1>,<C_2>,..." --sumo-seeds 0,1,2 --out-prefix eval_results/ai_<net>
python tools/compare_evals.py --ai eval_results/ai_<net>.csv --baseline eval_results/ft_<net>.csv
```

`mixed:` nhận một chu kỳ cho mỗi nút đèn theo thứ tự `ts_ids`. `compare_evals.py` xuất bảng theo
regime (cải thiện trung bình và trung vị, tỷ lệ thắng) và 5 kịch bản tệ nhất.

## Kiểm tra tính khả chuyển

Pipeline phải chạy được trên mạng bất kỳ mà **không cần file ghi đè**. Mạng `grid4x4` trong repo
được dùng để kiểm tra điều này:

```bash
python scripts/build_scenarios.py --network grid4x4 --jobs 8
```

Nếu một mạng mới cần sửa gì riêng thì sửa ở pipeline, không thêm trường hợp riêng cho mạng.
