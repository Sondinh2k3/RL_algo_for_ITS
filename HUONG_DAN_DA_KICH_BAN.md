# Hướng dẫn triển khai: Huấn luyện đa kịch bản giao thông (Domain Randomization) cho MGMQ‑PPO

> **Dành cho Claude Code.** Tài liệu này mô tả cách thêm cơ chế "mỗi episode một kịch bản giao thông" vào repo `RL_algo_for_ITS`. Mục tiêu là để policy học được nhiều trạng thái giao thông khác nhau thay vì chỉ học thuộc một file route.
>
> **Điều kiện tiên quyết:** repo đã có thay đổi của `HUONG_DAN_CHU_KY_KHAC_NHAU.md` (chu kỳ riêng từng nút: `CycleScheduler`, `selection_score`, `compat_legacy`, discount SMDP…). Mọi thay đổi trong tài liệu này phải **tương thích và độc lập** với phần đó.
>
> Ý tưởng được tham khảo từ repo `Toan1610/RL_For_ITS` (`scripts/generate_traffic.py`, `Sumo_sim._start_simulation`, `config_loader` mục `dr_scenarios`), nhưng **sửa các lỗi liệt kê ở mục 1.2**. Không sao chép nguyên trạng.
>
> Nếu code thực tế khác mô tả (tên hàm, số dòng…), hãy bám theo **ý định** của từng mục và ghi lại sự khác biệt trong báo cáo cuối.

---

## 1. Bối cảnh

### 1.1 Hiện trạng repo
- `model_config.yml` → `network.route_files: [leductho.rou.xml, leductho-demo.rou.xml]`, nghĩa là mọi episode đều dùng **cùng một nhu cầu giao thông**.
- `leductho-demo.rou.xml` chứa 4703 `<trip>` (from/to, chưa có route), tất cả đều `type="td_0"`. Trong `leductho.rou.xml`, `td_0` là một `vTypeDistribution` gồm `DEFAULT_BIKETYPE bus motorbike car truck` với xác suất `0.10 0.10 0.40 0.30 0.10`.
- Log train `mgmq_leductho_native_v1` cho thấy trung bình mỗi episode có khoảng 64 xe *not allowed to depart*, khoảng 90 xe *not allowed on destination edge / No route*, khoảng 72 xe teleport vì *wrong lane*, và khoảng 12 va chạm. Nguyên nhân nhiều khả năng là chuyện sau: SUMO bốc loại xe từ `td_0` **sau khi** điểm đi và điểm đến đã được chọn mà không quan tâm loại xe. Một xe đạp hay xe buýt có thể nhận điểm đi hoặc điểm đến là cạnh không cho phép loại xe đó. Mục 3 sửa lỗi này trước tiên.

### 1.2 Các lỗi trong cách làm của `RL_For_ITS` cần tránh

| # | Vấn đề | Hậu quả |
|---|---|---|
| 1 | Tài liệu `QuyTrinh_HuanLuyen_KichBan.md` mô tả `generate_dr_scenarios.py` và `generate_congestion_scenario.py`, nhưng repo **không có** hai file này. Các file `leductho-normal-s*.rou.xml` / `congestion-s*` được sinh từ script đã mất, trong khi `generate_traffic.py` hiện tại lại sinh 7 kịch bản khác (`low/high/saturated/bell/shock/skew_ew/skew_ns`). | Không tái tạo được dữ liệu |
| 2 | Lưu lượng không được hiệu chỉnh theo khả năng thông qua của mạng. `rates × N_tls` cho leductho ra 3000 / 9000 / 15000 xe/h. File "normal" có 17.403 xe/h, khoảng 3,7 lần nhu cầu hiện tại, với khoảng 21.600 xe/h trong 30 phút đầu. File "congestion" chỉ có 4581 xe/h, tức là **ít hơn** file "normal". | Phần lớn kịch bản bị kẹt cứng; khi đó điều khiển đèn gần như vô nghĩa, và tên kịch bản không phản ánh mức tải |
| 3 | Vẫn dùng `type="td_0"` (trộn nhiều vClass) và không lọc cạnh theo loại xe. | Cùng lỗi với mục 1.1 |
| 4 | Điểm sinh xe là **mọi cạnh có đầu cuối là nút đèn**, kể cả cạnh nằm giữa hai nút đèn, kèm `departPos="random"` và `departSpeed="max"`. | Xe xuất hiện ngay giữa hàng chờ, gây phanh gấp và va chạm, đồng thời làm sai dữ liệu detector |
| 5 | Mỗi loại kịch bản chỉ có một bản. Không chia tập train / val / test. Eval chạy trên chính các kịch bản đã train. | Có thể học thuộc lòng; không đo được khả năng tổng quát hóa |
| 6 | Chọn kịch bản kiểu round‑robin, bắt đầu từ một chỉ số `random.randint` không có seed. Không ghi lại id kịch bản. | Không tái lập được; không theo dõi được kết quả theo từng kịch bản |
| 7 | `update_model_config()` sửa YAML bằng thao tác chuỗi. | Dễ làm hỏng file cấu hình |
| 8 | Chọn checkpoint theo reward lúc train, trong khi reward này bị trộn giữa các kịch bản có độ khó rất khác nhau. | Chọn nhầm checkpoint |

### 1.3 Mục tiêu
1. Sinh một **tập kịch bản đã hiệu chỉnh**, gồm các trục: mức tải × biến thiên theo thời gian × lệch hướng × seed. Tập này chia rõ **train / val / test / OOD**, và mọi file được kiểm tra trên SUMO trước khi dùng.
2. Mỗi episode bốc một kịch bản thuộc tập train (có seed, tái lập được) và ghi lại id của kịch bản đó.
3. Chọn checkpoint bằng **eval định kỳ trên tập val** (chính sách deterministic, chu kỳ cố định), không dựa vào reward lúc train.
4. Eval và baseline cho kết quả theo từng kịch bản và từng nhóm kịch bản, trên tập test và OOD.
5. Chạy độc lập với cơ chế ngẫu nhiên hóa chu kỳ: chu kỳ và kịch bản được bốc từ hai luồng ngẫu nhiên riêng.

---

## 2. Bất biến (KHÔNG được thay đổi)

- Observation space, action space và công thức reward giữ nguyên như mục 2 của `HUONG_DAN_CHU_KY_KHAC_NHAU.md`. Kiến trúc model và input/output ONNX cũng giữ nguyên.
- Đặc biệt **không** đưa id hay loại kịch bản vào observation. Agent phải tự nhận ra bối cảnh từ dữ liệu detector.
- Không có khối `network.scenarios` trong YAML thì hành vi phải giống hệt hiện tại (dùng `route_files`).
- Mọi hành vi mới nằm sau cờ cấu hình.

---

## 3. Giai đoạn 0: Sửa file nhu cầu gốc (làm trước tiên)

### 3.1 Công cụ mới `tools/fix_demand_vtypes.py`
Mục đích: biến `leductho-demo.rou.xml` thành `leductho-base.rou.xml` mà mọi xe đều có **vType cụ thể** và **route hợp lệ với vClass của nó**, đồng thời giữ nguyên các cặp OD và thời điểm xuất phát.

Thuật toán:
1. Đọc `leductho.rou.xml` để lấy các `vType` (id → vClass) và `vTypeDistribution td_0` (id thành phần → xác suất).
2. Dùng `sumolib.net.readNet(net_file)` để đọc mạng. Với mỗi `<trip>`:
   - Bốc vType theo xác suất của `td_0` bằng `numpy.random.default_rng(seed)`.
   - Nếu cạnh `from` hoặc `to` không cho phép vClass của vType vừa bốc (`edge.allows(vclass)`), bốc lại trong số các vType mà **cả hai cạnh đều cho phép**, theo xác suất đã chuẩn hóa lại. Nếu không vType nào hợp lệ thì loại trip và đếm lại.
   - Ghi `type="<vtype cụ thể>"`, `departLane="best"`, `departSpeed="max"`, `departPos="base"`. Bỏ `departPos="random"`.
3. Chạy `duarouter` để tính route theo đúng vClass: `-n net -r <vtypes>,<trips_đã_gán_type> -o leductho-base.rou.xml --ignore-errors --no-warnings false`. Ghi lại số trip bị loại.
4. **File đầu ra không được chứa định nghĩa `vType` trùng id** với `leductho.rou.xml`. Duarouter có thể chép vType vào output; nếu có thì xóa đi, vì SUMO sẽ báo lỗi trùng id khi nạp `leductho.rou.xml,leductho-base.rou.xml`.
5. In thống kê: số trip vào, số route ra, số bị loại, phân bố vType thực tế so với xác suất mục tiêu.

Ghi chú:
- Giữ tham số `--exclude-vclass bicycle` (mặc định **tắt**). Bật nếu người dùng xác nhận mạng không có làn cho xe đạp.
- Kiểm tra lại tên option bằng `randomTrips.py --help` / `duarouter --help` của SUMO đang cài.

### 3.2 Kiểm chứng
Tạo `tools/check_demand_quality.py`. Script này chạy SUMO headless 3600s với chương trình đèn gốc (fixed‑time, không có RL) trên một file route, rồi đếm:
- `loaded`, `inserted`, `arrived`;
- số xe còn chờ được chèn vào mạng ở cuối mô phỏng;
- teleport, chia theo lý do: jam, wrong lane, collision;
- số cảnh báo *not allowed* / *No route*;
- thời gian chờ trung bình.

Có hai cách lấy số liệu: dùng `--statistic-output` và `--tripinfo-output`, hoặc đếm qua TraCI.

**Điều kiện chấp nhận:** với `leductho-base.rou.xml`, số cảnh báo *not allowed* / *No route* bằng 0, và tổng teleport giảm rõ so với `leductho-demo.rou.xml`. Báo cáo cả hai bộ số để so sánh.

Sau bước này, đổi `route_files` mặc định trong YAML sang `leductho-base.rou.xml`. Giữ `leductho-demo.rou.xml` để có thể so sánh lại.

---

## 4. Giai đoạn 1: Sinh tập kịch bản đã hiệu chỉnh

### 4.1 File đặc tả `network/<net>/scenario_spec.yml` (mới)

```yaml
base_demand:
  source: leductho-base.rou.xml   # đo lưu lượng gốc (xe/h) và tỷ lệ vType từ file này
  # hoặc chỉ định trực tiếp: veh_per_hour: 4700

vehicle_mix: from_base            # from_base | {car: 0.33, motorbike: 0.45, bus: 0.11, truck: 0.11}
exclude_vclass: []                # ví dụ [bicycle]

time_slice_s: 300                 # 12 lát 5 phút trong 3600s
duration_s: 3600

# Mỗi trục là một danh sách tên → tham số. Kịch bản = tích Descartes (hoặc lấy mẫu) các trục.
levels:        {L060: 0.6, L080: 0.8, L100: 1.0, L120: 1.2}
profiles:                         # hệ số theo lát thời gian, được chuẩn hóa về trung bình = 1
  flat:  [1,1,1,1,1,1,1,1,1,1,1,1]
  peak:  [0.6,0.7,0.9,1.1,1.3,1.4,1.4,1.3,1.1,0.9,0.7,0.6]
  ramp:  [0.6,0.7,0.8,0.9,1.0,1.0,1.1,1.1,1.2,1.2,1.2,1.2]
  shock: {base: 0.85, spike: 1.8, spike_slices: 2}   # vị trí spike bốc theo seed
skews:                            # tỷ lệ nguồn theo trục hướng (theo mép mạng, mục 4.2)
  bal:  {mode: by_lanes}
  ew70: {EW: 0.70, NS: 0.30}
  ns70: {EW: 0.30, NS: 0.70}

splits:
  train: {seeds: [0, 1], combos: all}            # 4×4×3 = 48 tổ hợp × 2 seed = 96 file
  val:   {seeds: [100], combos: sample, n: 12}   # 12 tổ hợp ngẫu nhiên, seed chưa từng dùng
  test:  {seeds: [200], combos: all}             # 48 file, seed chưa từng dùng
  ood:                                           # tổ hợp NẰM NGOÀI phạm vi train
    seeds: [300]
    extra_levels: {L140: 1.4}
    extra_skews:  {ew90: {EW: 0.9, NS: 0.1}, ns90: {EW: 0.1, NS: 0.9}}
    combos: sample
    n: 12
  include_base_in: [val, test]                   # thêm file nhu cầu gốc (real_base) vào val và test

validation:                       # điều kiện chấp nhận mỗi file (mục 4.4)
  min_insertion_ratio: 0.95       # inserted / loaded khi chạy fixed-time
  max_jam_teleports: 20
  max_not_allowed_warnings: 0
  allow_overload_in: [ood]        # tập OOD được phép vượt ngưỡng tải, nhưng phải gắn cờ
```

Các giá trị trên là mặc định ban đầu. Mức tải phải được **hiệu chỉnh** theo mục 4.4 trước khi chốt.

### 4.2 Script sinh `scripts/generate_scenarios.py` (mới, thay cho `generate_traffic.py` của RL_For_ITS)

**a) Xác định nguồn và đích ở mép mạng.** Không dùng mọi cạnh đi vào nút đèn như `RL_For_ITS`.
- Dùng sumolib. *Cạnh nguồn* là cạnh không phải internal, đi **từ một nút biên vào trong mạng**. Nút biên là nút mà ngoài chiều ngược lại của chính cạnh đó thì không có cạnh nào khác đi vào (dead‑end hoặc fringe; có thể tham khảo `edge.is_fringe()` của sumolib). *Cạnh đích* định nghĩa đối xứng: đi ra tới nút biên.
- Gán hướng cho mỗi cạnh nguồn theo **vị trí của nút biên so với tâm các nút đèn**: tính góc atan2 rồi phân vào N/S/E/W. Không dùng hướng hình học của bản thân cạnh, vì cách đó dễ sai với đường cong hay đường chéo.
- In bảng: cạnh nguồn và cạnh đích theo từng hướng, kèm số làn. Nếu một hướng không có cạnh nào thì cảnh báo.
- Cho phép ghi đè thủ công qua `scenario_spec.yml` (`sources: {N: [...], ...}`).

**b) Trọng số nguồn theo trục lệch hướng.**
- `by_lanes`: trọng số tỷ lệ với số làn.
- `{EW: a, NS: b}`: nhóm E+W nhận tổng trọng số a, nhóm N+S nhận b; trong mỗi nhóm chia theo số làn. Nếu một trục không có cạnh thì dồn hết trọng số cho trục còn lại và cảnh báo.
- Trọng số đích chia theo số làn, đồng thời loại chính cạnh ngược chiều của cạnh nguồn để tránh quay đầu.
- Ghi file trọng số cho `--weights-prefix` và **liệt kê mọi cạnh**; cạnh không phải nguồn/đích có trọng số 0. Giữ cách làm đúng này từ `RL_For_ITS`.

**c) Sinh trip theo từng loại xe và từng lát thời gian.**
Với mỗi kịch bản (level, profile, skew, seed), mỗi vType v (tỷ lệ p_v) và mỗi lát thời gian k:

```
rate_k = base_veh_per_hour × level × profile_k × p_v
randomTrips.py -n <net> -o <tmp>/<sid>_<v>_<k>.trips.xml
  --begin <k*slice> --end <(k+1)*slice>
  --insertion-rate <rate_k> --random-depart
  --seed <hash(sid, v, k, seed)>
  --prefix "<sid>_<v>_<k>_"
  --vclass <vClass của v>                # chỉ chọn cạnh cho phép loại xe này
  --weights-prefix <tmp>/<sid>_<skew>    # file .src.xml / .dst.xml đã ghi ở bước b
  --fringe-factor 1
  --trip-attributes 'type="<v>" departLane="best" departSpeed="max" departPos="base"'
```

- Bỏ qua lát nào có `rate_k × slice/3600 < 0.5`.
- Gộp mọi trip của kịch bản rồi sắp theo `depart`.
- Chạy `duarouter` với vtypes cộng trips, `--ignore-errors`, ghi số trip bị loại.
- Xóa vType trùng trong output như mục 3.1.
- Chỉ dùng **một** RNG gốc cho cả lần sinh, và ghi seed của từng file vào manifest.
- Kịch bản `shock`: bốc vị trí spike bằng RNG của chính kịch bản đó.

**d) Đặt tên và lưu file.**
- Id kịch bản: `<split>-<level>-<profile>-<skew>-s<seed>`, ví dụ `train-L100-peak-ew70-s0`.
- File lưu ở `network/<net>/scenarios/<split>/<id>.rou.xml`.
- File nhu cầu gốc được đưa vào val/test với id `real_base`. Dùng **đường dẫn tham chiếu**, không chép file.

**e) Manifest `network/<net>/scenarios/manifest.json`.**

```json
{
  "spec_hash": "...", "generated_at": "...", "sumo_version": "...",
  "base_veh_per_hour": 4703,
  "scenarios": [
    {"id": "train-L100-peak-ew70-s0", "split": "train", "file": "scenarios/train/train-L100-peak-ew70-s0.rou.xml",
     "level": 1.0, "profile": "peak", "skew": "ew70", "seed": 0, "family": "L100|peak|ew70",
     "veh_loaded": 4650, "veh_per_hour": 4650, "dropped_by_duarouter": 3,
     "validation": {"insertion_ratio": 0.99, "jam_teleports": 0, "wrong_lane_teleports": 2,
                    "not_allowed": 0, "mean_waiting_s": 41.2, "ft_raw_reward_tw": 0.48, "passed": true},
     "sha256": "..."}
  ]
}
```

- **Không** sửa `model_config.yml` bằng thao tác chuỗi. YAML chỉ trỏ tới manifest (mục 5.1).
- CLI gợi ý: `--network`, `--spec`, `--splits train,val,test,ood`, `--only-validate`, `--force`, `--jobs N` (sinh song song).

### 4.3 Thứ tự chạy
1. `python scripts/generate_scenarios.py --network leductho --calibrate` (mục 4.4)
2. Chỉnh `levels` trong spec theo kết quả hiệu chỉnh.
3. `python scripts/generate_scenarios.py --network leductho --splits train,val,test,ood --jobs 8`

### 4.4 Hiệu chỉnh mức tải và kiểm định
- `--calibrate`: sinh các kịch bản `flat-bal` ở các mức 0.4, 0.6, …, 1.8 (1 seed mỗi mức), chạy fixed‑time với chu kỳ gốc qua `tools/check_demand_quality.py`, rồi in bảng theo mức: `insertion_ratio`, số teleport do kẹt, thời gian chờ trung bình. Từ đó đề xuất `L_max` là mức cao nhất còn thỏa `insertion_ratio ≥ 0.95` và teleport do kẹt ≤ 20.
- Mức cao nhất của tập **train** không vượt `L_max`. Tập OOD được phép vượt nhưng phải gắn `overload: true` trong manifest.
- **Mọi file** sinh ra đều phải chạy kiểm định như mục 3.2. File không đạt thì đánh `passed: false` và **không** được nạp khi train; script in danh sách các file này.
- Lưu `ft_raw_reward_tw`, tức reward có trọng số thời gian của fixed‑time trên kịch bản đó, tính bằng đúng các hàm reward của môi trường. Giá trị này dùng cho chỉ số "cải thiện so với fixed‑time" ở mục 6. Cách lấy: chạy `SumoMultiAgentEnv` với `fixed_ts=True` và chu kỳ gốc, hoặc dùng lại `tools/eval_baseline_reward.py`.

---

## 5. Giai đoạn 2: Tích hợp vào huấn luyện

### 5.1 Cấu hình (`model_config.yml`, `config_loader.py`)

```yaml
network:
  route_files: [leductho.rou.xml, leductho-base.rou.xml]   # dùng khi không có khối scenarios
  scenarios:
    enabled: true
    manifest: scenarios/manifest.json
    vtype_files: [leductho.rou.xml]   # luôn ghép vào trước file kịch bản
    train_split: train
    val_split: val
    sampling: uniform                 # uniform | by_family | round_robin
    family_weights: {}                # dùng khi sampling = by_family, ví dụ {"L120|*|*": 1.5}
    include_base_prob: 0.1            # xác suất một episode train dùng file nhu cầu gốc
    sumo_seed_mode: per_episode       # per_episode (tất định theo episode) | fixed | random
```

- `config_loader.get_scenario_config(config)` đọc manifest, **chỉ giữ** các kịch bản `passed: true` thuộc split cần dùng, và resolve đường dẫn tuyệt đối. Nếu thiếu file thì báo lỗi rõ ràng, không bỏ qua lặng lẽ.
- Không có `scenarios.enabled` thì giữ hành vi `route_files` hiện tại.
- **Không** nhồi kịch bản vào chuỗi `route_file` ngăn cách bằng `;` như `RL_For_ITS`. Truyền một danh sách có cấu trúc `[{id, family, files: [...], meta}]` qua `env_config["scenario_pool"]`. Danh sách này phải serialize được ra JSON, vì `mgmq_training_config.json` có lưu `env_config`.

### 5.2 `ScenarioSampler` (file mới `src/environment/drl_algo/scenario_sampler.py`)
Thiết kế tương tự `CycleScheduler` và không phụ thuộc SUMO:

```python
class ScenarioSampler:
    def __init__(self, pool: list[dict], cfg: dict, seed):
        ...
    def reseed(self, seed) -> None: ...
    def next(self) -> dict:   # trả {"id", "family", "files", "meta", "sumo_seed"}
        ...
```

- `uniform`: bốc đều trong pool. `by_family`: bốc nhóm theo trọng số trước, rồi bốc file trong nhóm. `round_robin`: đi lần lượt, bắt đầu từ `(worker_index × số_kịch_bản / số_worker)` để các worker lệch pha nhau. Với xác suất `include_base_prob`, trả về file nhu cầu gốc.
- RNG được seed theo `(train_seed, worker_index, vector_index, "scenario")`. Đây là luồng **riêng** với luồng chu kỳ `(…, "cycle")`, để thay đổi phía kịch bản không làm xê dịch chuỗi chu kỳ và ngược lại.
- `sumo_seed`: ở mode `per_episode` thì lấy `hash((train_seed, worker_index, vector_index, episode_counter)) % 2**31`. Như vậy cùng một file kịch bản vẫn cho hành vi xe khác nhau giữa các lần, mà vẫn tái lập được.
- Test: cùng seed thì cùng chuỗi kịch bản; các worker khác nhau thì chuỗi khác nhau; tần suất thực tế khớp với `family_weights` (kiểm định thống kê lỏng).

### 5.3 Simulator và env
- `SumoSimulator` nhận `scenario_pool`, `scenario_cfg` và `vtype_files`. Trong `_start_simulation()` (được gọi ở mỗi lần reset, kể cả với `libsumo.load`):
  1. Nếu có pool: `sc = self.scenario_sampler.next()`, sau đó `self.current_route_file = ",".join(vtype_files + sc["files"])` và `self.current_scenario = sc`; còn SUMO seed lấy từ `sc["sumo_seed"]` khi `sumo_seed_mode` khác `random`.
  2. In một dòng log ngắn: `[Scenario] id=... family=... sumo_seed=...`, có cờ để tắt.
- `get_per_agent_info()` thêm `info[f"{ts}_scenario_idx"]` (int, chỉ số trong pool) cho mọi agent. Chuỗi `family` thì lưu trong env, callback đọc qua `base_env` (mục 5.5); không đưa chuỗi vào info nếu RLlib không chịu được kiểu dữ liệu đó.
- `SumoMultiAgentEnv` thêm `get_current_scenario() -> dict`.
- Ngẫu nhiên hóa chu kỳ (`CycleScheduler`) vẫn chạy như cũ. Thứ tự trong reset: bốc kịch bản, bốc chu kỳ, rồi dựng `TrafficSignal`.
- `fixed_ts` (baseline) phải dùng **đúng cùng cơ chế chọn kịch bản**.

### 5.4 Script train (`scripts/train_mgmq_ppo.py`)
- Nạp `scenario_pool` (split train) và `val_pool` (split val). In ra số kịch bản theo từng nhóm.
- `derive_runtime_scaling`: giữ công thức theo số quyết định kỳ vọng (từ phần chu kỳ), nhưng đảm bảo `episodes_per_iter ≥ max(16, 2 × num_workers)` khi bật kịch bản, để mỗi iteration phủ được nhiều kịch bản. **Không** dùng quy tắc LCM của `RL_For_ITS`: RLlib không đảm bảo số episode mỗi worker chạy trong một iteration, nên quy tắc đó không cân bằng được như nó giả định.
- Cờ CLI: `--no-scenarios` (tắt nhanh), `--scenario-sampling`, `--val-every N`.

### 5.5 Đánh giá định kỳ trên tập val và chọn checkpoint
Đây là phần quan trọng nhất của giai đoạn này. Khi cả chu kỳ lẫn kịch bản đều ngẫu nhiên, reward lúc train dao động mạnh theo kịch bản bốc trúng, nên không dùng để chọn checkpoint được.

- Dùng cơ chế evaluation của RLlib (API stack cũ). Kiểm tra chữ ký hàm trên đúng phiên bản Ray đang cài:

```python
config.evaluation(
    evaluation_interval=val_every,                # ví dụ 10
    evaluation_duration=len(val_pool),            # mỗi kịch bản val chạy 1 episode
    evaluation_duration_unit="episodes",
    evaluation_num_env_runners=min(len(val_pool), k),
    evaluation_config={
        "explore": False,
        "env_config": {
            **env_config,
            "scenario_pool": val_pool,
            "scenario_cfg": {**scenario_cfg, "sampling": "round_robin", "include_base_prob": 0.0},
            "cycle_config": {"mode": "native"},   # hoặc một tập per_ts cố định
            "sumo_seed_mode": "fixed",
        },
    },
)
```

  Phải đảm bảo mỗi kịch bản val được chạy **đúng một lần** mỗi đợt eval. Nếu RLlib không đảm bảo được, viết một vòng eval riêng trong callback `on_train_result`, chạy tuần tự bằng `env` và `algorithm.compute_single_action(explore=False)` mỗi `val_every` iteration.
- Chỉ số val:
  - `val_rtw_mean`: trung bình reward có trọng số thời gian trên các kịch bản val.
  - `val_gain_vs_ft_mean`: trung bình của `(R_ai − R_ft) / |R_ft|`, với `R_ft` lấy từ manifest. Chỉ số này loại bỏ được chênh lệch độ khó giữa các kịch bản. Lưu ý: `R_ft` trong manifest tính với chu kỳ gốc, nên **eval val cũng phải chạy với chu kỳ gốc**.
- `selection_score` = `val_gain_vs_ft_mean` khi có kết quả eval. Ở các iteration không có eval, **giữ giá trị của lần eval gần nhất**, để Tune luôn có khóa này. Lần eval đầu tiên chưa có thì dùng giá trị fallback hiện tại.
- `MGMQStopper` và `checkpoint_score_attribute` đã trỏ vào `selection_score` từ trước, chỉ cần xác nhận lại. Đặt chu kỳ lưu checkpoint bằng bội số của `val_every`.

### 5.6 Log theo nhóm kịch bản trong lúc train
Trong `DiagnosticCallback.on_episode_end`, lấy kịch bản hiện tại qua `base_env.get_sub_environments()[env_index].get_current_scenario()` (hoặc từ `scenario_idx` trong info), rồi ghi:
- `custom_metrics["rtw/level=<L>"]`, `["rtw/profile=<P>"]`, `["rtw/skew=<S>"]`: reward có trọng số thời gian, gom theo từng trục;
- `custom_metrics["teleports/level=<L>"]`.

Không ghi theo từng id kịch bản riêng lẻ, vì quá nhiều khóa. Trong báo cáo chẩn đoán in một bảng nhỏ theo `level`.

### 5.7 Chuẩn hóa reward theo nhóm (tùy chọn, mặc định tắt)
Dùng lại hạ tầng nhóm đã làm cho chu kỳ (`group_reward_norm`, `group_adv_norm`) với khóa nhóm `level`. Chỉ bật khi log ở 5.6 cho thấy một mức tải lấn át `adv_std`. Cờ: `scenarios.group_key: level | none` (mặc định `none`).

---

## 6. Giai đoạn 3: Eval và baseline theo kịch bản

### 6.1 `scripts/eval_mgmq_ppo.py`
- Thêm `--scenario-split {val,test,ood,all}`, `--scenario-ids a,b,c`, `--episodes-per-scenario K` (mặc định 1) và `--sumo-seeds 0,1,2`.
- Giữ các tùy chọn chu kỳ đã có (`--cycle-mode`, `--cycle-per-ts`…). Eval chạy trên **lưới đầy đủ**: kịch bản × tập chu kỳ × seed SUMO.
- Đầu ra:
  - `eval_<tag>.csv`: mỗi dòng là một tổ hợp (scenario_id, family, level, profile, skew, split, cycles, sumo_seed) cùng các chỉ số: thời gian chờ trung bình, hàng chờ, throughput, thời gian di chuyển, `rtw`, teleport;
  - `eval_<tag>_summary.json`: gom theo split, level, profile, skew.
- Không có kịch bản thì giữ hành vi cũ.

### 6.2 `tools/eval_baseline_reward.py`
Dùng cùng tùy chọn kịch bản, chu kỳ và seed như eval, và cùng định dạng CSV.

### 6.3 `tools/compare_evals.py` (mới hoặc mở rộng)
Ghép CSV của AI với CSV của fixed‑time theo khóa (scenario_id, cycles, sumo_seed), rồi in:
- mức cải thiện trung bình và trung vị theo từng split và từng trục;
- **tỷ lệ thắng** (phần trăm tổ hợp mà AI hơn fixed‑time);
- 5 kịch bản tệ nhất.

Xuất thêm file markdown để đọc nhanh.

---

## 7. Test

Thêm `tests/test_scenarios.py`:
1. `ScenarioSampler`: tái lập theo seed; các worker khác nhau cho chuỗi khác nhau; trọng số nhóm được tôn trọng; `include_base_prob = 0` thì không bao giờ trả file gốc.
2. Đọc manifest: chỉ giữ `passed: true` đúng split; thiếu file thì báo lỗi.
3. (Cần SUMO) `fix_demand_vtypes.py` trên leductho: output không còn `type="td_0"`, không trùng vType, và SUMO nạp `leductho.rou.xml,leductho-base.rou.xml` mà không báo lỗi.
4. (Cần SUMO) `generate_scenarios.py` với spec thu nhỏ (1 mức, 1 profile, 1 skew, 1 seed): file sinh ra hợp lệ; tổng số xe khớp `base × level` trong khoảng ±10%; phân bố hướng nguồn khớp skew trong khoảng ±5 điểm phần trăm; không có cảnh báo *not allowed*.
5. (Cần SUMO) Env reset 4 lần với pool gồm 2 kịch bản: route nạp vào SUMO đúng với kịch bản được bốc; `scenario_idx` có trong info; chu kỳ vẫn bốc độc lập.
6. (Cần SUMO và Ray) Smoke train 2 iteration, `val_every=1`, val pool 2 kịch bản, episode 900s: có `selection_score` lấy từ eval, có checkpoint.
7. Hồi quy: YAML không có `scenarios` thì obs/reward 3 bước đầu trùng với trước khi sửa (dùng lại test hồi quy đã có).

---

## 8. Kế hoạch thực nghiệm (người dùng tự chạy)

| Run | Kịch bản | Chu kỳ | Mục đích |
|---|---|---|---|
| R0 | Chỉ `leductho-base` | random 80–150 | Mốc: chưa có đa kịch bản |
| R1 | Train split (uniform) | random 80–150 | Cấu hình đề xuất |
| R2 | Train split, `by_family` tăng trọng số cho L100–L120 | random 80–150 | Chỉ chạy nếu R1 yếu ở tải cao |

Eval R0, R1 và fixed‑time trên:
- **test**: seed chưa từng thấy, cùng phân bố với train → đo mức độ học thuộc;
- **ood**: mức tải và độ lệch hướng ngoài phạm vi train → đo khả năng tổng quát hóa;
- **real_base**: nhu cầu gốc → điểm gần thực tế nhất.

Mỗi tập chạy với chu kỳ gốc và một tổ hợp chu kỳ lẫn lộn, ví dụ {90, 120, 145}.

Kỳ vọng: R1 ≥ R0 trên test và ood, và không kém R0 quá vài phần trăm trên real_base.

Lưu ý: đa kịch bản cộng với chu kỳ ngẫu nhiên làm tăng phương sai, nên cần nhiều iteration hơn lần chạy native (ước tính 1,5–3 lần). Cứ để chạy tới khi `val_gain_vs_ft_mean` ngừng tăng khoảng 30–50 iteration thì dừng.

---

## 9. Checklist hoàn thành (Claude Code báo cáo theo danh sách này)

- [ ] 3.1 `tools/fix_demand_vtypes.py` và `leductho-base.rou.xml`; 3.2 `tools/check_demand_quality.py`, kèm bảng so sánh với `leductho-demo.rou.xml`.
- [ ] 4.1 `scenario_spec.yml`; 4.2 `generate_scenarios.py` (nguồn/đích ở mép mạng, sinh theo vType và lát thời gian, manifest); 4.4 `--calibrate` cùng bảng đề xuất `L_max`; mọi file đã kiểm định.
- [ ] 5.1 Cấu hình và loader (dùng danh sách có cấu trúc, không dùng chuỗi `;`).
- [ ] 5.2 `ScenarioSampler` (luồng RNG riêng, SUMO seed theo từng episode).
- [ ] 5.3 Tích hợp vào simulator và env; `scenario_idx` trong info; baseline dùng chung cơ chế.
- [ ] 5.4 Script train: pool, `episodes_per_iter`, CLI.
- [ ] 5.5 Eval val định kỳ; `selection_score` = `val_gain_vs_ft_mean` (giữ giá trị lần eval gần nhất giữa các đợt).
- [ ] 5.6 Log theo nhóm; 5.7 chuẩn hóa theo nhóm (tắt mặc định).
- [ ] 6.1–6.3 Eval, baseline, so sánh theo kịch bản.
- [ ] 7 Test 1–2 và 7 pass; test 3–6 pass, hoặc ghi rõ lý do chưa chạy.
- [ ] Không vi phạm mục 2. Báo cáo các file đã sửa, những chỗ khác với mô tả, và thời gian sinh cùng dung lượng của tập kịch bản.
