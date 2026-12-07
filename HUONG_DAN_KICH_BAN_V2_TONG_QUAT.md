# Hướng dẫn triển khai: Bộ kịch bản tổng quát cho mọi mạng và học được cả khi ùn tắc (Scenario Pipeline v2)

> **Dành cho Claude Code.** Tài liệu này nâng cấp phần đa kịch bản đã làm theo `HUONG_DAN_DA_KICH_BAN.md` (manifest, `ScenarioSampler`, eval val định kỳ, `selection_score`). Ba mục tiêu:
> 1. **Áp dụng cho mạng bất kỳ:** chỉ cần tên mạng là sinh được bộ kịch bản đa dạng, đã hiệu chỉnh và kiểm định, không phải chỉnh tay theo từng mạng.
> 2. **Học được cả khi ùn tắc:** kịch bản tải cao và quá tải trở thành một phần chính của dữ liệu train, thay vì bị loại.
> 3. **Huấn luyện ổn định hơn:** sửa hiện tượng policy kém dần sau khi đạt đỉnh (quan sát ở run R1).
>
> Phải tương thích với mọi thay đổi trước đó: chu kỳ riêng từng nút (`CycleScheduler`, SMDP, `compat_legacy`) và đa kịch bản v1. Khi code thực tế khác với mô tả, bám theo **ý định** của từng mục và ghi lại sự khác biệt.

---

## 0. Cơ sở: những gì R1 cho thấy

| Quan sát (log `train_R1.log`) | Hệ quả | Mục xử lý |
|---|---|---|
| 16/96 kịch bản train và 3/13 kịch bản val bị loại ở bước kiểm định, phần lớn là các tổ hợp L100 (chỉ còn 11/24) | Chỉ 12% episode chạy ở mức tải bằng thực tế; hơn 80% chạy nhẹ hơn thực tế. Ngưỡng kiểm định loại đúng những trường hợp ùn tắc, là nơi điều khiển thích ứng có giá trị nhất | 2.4, 3 |
| Mức tải tính theo "lần nhu cầu gốc" | Không dùng lại được cho mạng khác: mạng mới thường không có file nhu cầu gốc, hoặc có nhưng mức tải khác hẳn | 2.2 |
| Cải thiện so với fixed‑time trên val: +1% → **+8,8% (iteration 60)** → +3,7% (iteration 120). Reward lúc train đi ngang từ iteration 50; entropy giảm về 5,18 rồi tăng lại 5,30; `vf_explained_var` ≈ 0,996 | Advantage sau chuẩn hóa chủ yếu là nhiễu, entropy bonus lấn át tín hiệu học, policy trôi dạt | 5 |
| Tập val chỉ có 10 kịch bản, 1 seed | Chọn checkpoint qua 13 lần eval bị thiên lệch lạc quan | 4.4 |
| Episode bắt đầu khi mạng **rỗng** | Khoảng 10 phút đầu của mỗi episode gần như không có thông tin; agent hiếm khi thấy trạng thái "đang tắc sẵn" | 4.1 |
| SUMO chạy với `--no-internal-links` | Xe "nhảy" qua nút giao, nên hiện tượng xe kẹt lại giữa nút (junction blocking / spillback) không xảy ra. Động học ùn tắc vì vậy không thực tế | 4.3 |
| Khoảng 12 va chạm/episode, gần như đều do xe máy chuyển làn ở mô hình làn phụ (`--lateral-resolution 0.5`) | Nhiễu mô phỏng (mọi phương pháp chịu như nhau); chỉ cần theo dõi | 4.3 |
| Tham số SUMO viết cứng và lặp lại ở script train lẫn eval | Dễ lệch thiết lập giữa train, eval và baseline | 4.3 |

---

## 1. Bất biến (KHÔNG được thay đổi)

- Observation space, action space, công thức reward trong `rewards.py`, kiến trúc model và input/output ONNX: giữ nguyên như các hướng dẫn trước. Không đưa id, regime hay mức tải vào observation.
- Reward `teleport-penalty` đã có sẵn trong code nhưng **giữ tắt mặc định**. Chỉ người dùng mới được quyết định bật.
- YAML không bật v2 thì hành vi của pipeline v1 giữ nguyên. Manifest v1 vẫn đọc được.
- Mọi ngưỡng trong pipeline đều tính **tương đối theo khả năng thông qua của từng mạng**, không có ngưỡng tuyệt đối gắn với leductho.

---

## 2. Pipeline sinh kịch bản tổng quát: `scripts/build_scenarios.py`

### 2.1 Một lệnh cho mọi mạng

```bash
python scripts/build_scenarios.py --network <tên_mạng> [--spec <file>] [--stages analyze,calibrate,generate,validate,report] [--jobs N] [--force]
```

| Giai đoạn | Đầu vào | Đầu ra (trong `network/<net>/scenarios/`) |
|---|---|---|
| `analyze` | `.net.xml`, `intersection_config.json`, các file vType | `network_profile.json`: danh sách nút đèn, cạnh nguồn và cạnh đích ở mép mạng, nhóm hướng, trục chính, độ phủ của detector |
| `calibrate` | `network_profile.json` | `calibration.json`: D_cap (định nghĩa ở 2.2), đường cong hiệu chỉnh |
| `generate` | spec cùng hai file trên | `<split>/<id>.rou.xml` |
| `validate` | các file route | Chỉ số fixed‑time cho từng file, nhãn `regime_actual`, trạng thái `status` |
| `report` | mọi file trên | `manifest.json` (schema v2), `report.md` |

- Mỗi giai đoạn có cache theo hash của đầu vào; đầu vào không đổi thì bỏ qua. `--force` để chạy lại.
- Spec mặc định nằm ở `src/config/scenario_spec_default.yml`. File `network/<net>/scenario_spec.yml` (nếu có) chỉ chứa **phần ghi đè**, được gộp sâu vào spec mặc định.
- **Không cần ghi đè gì** vẫn phải chạy được trên mọi mạng có cạnh ở mép mạng. Kiểm tra tính khả chuyển ở mục 7.

### 2.2 `analyze`: hiểu cấu trúc mạng một cách tự động

1. **Cạnh nguồn và cạnh đích ở mép mạng.** Giữ cách xác định như v1 (nút biên, sumolib). Thêm hai việc:
   - Mỗi cạnh được gắn danh sách vClass cho phép (`allows`).
   - Bỏ các cạnh mà không vType nào trong hỗn hợp xe được phép đi.
2. **Nhóm hướng.** Gắn mỗi cạnh nguồn với một hướng theo góc của nút biên so với tâm các nút đèn.
   - **Trục chính** được tính tự động: chạy PCA trên tọa độ các nút đèn, vector riêng lớn nhất là trục chính. Với mạng hành lang như leductho, đó là trục dọc hành lang.
   - Phân các cạnh nguồn thành `major` (gần trục chính, sai khác ≤ 45°) và `minor` (còn lại).
   - Mạng có ít hơn 3 nút đèn, hoặc PCA không rõ trục (tỉ số trị riêng < 1,5), thì dùng hệ trục EW/NS.
3. **Nút đèn lân cận của từng cạnh nguồn.** Lấy nút đèn đầu tiên trên đường ngắn nhất từ cạnh nguồn vào mạng. Thông tin này dùng cho mẫu `hotspot` ở 2.3.
4. **Độ phủ của detector.** Với mỗi làn đi vào mà nút đèn điều khiển, ghi chiều dài làn, chiều dài detector E2 và tỉ lệ phủ. Cảnh báo khi detector ngắn hơn `min(chiều dài làn, 100 m)`. Ghi chú vì sao: khi ùn tắc, hàng chờ dài hơn detector thì giá trị đo **bão hòa**, và agent không phân biệt được "tắc vừa" với "tắc nặng". Pipeline chỉ cảnh báo, không tự sửa detector. Người dùng xử lý bằng công cụ sinh detector của mạng.
5. **Hỗn hợp loại xe.** Ưu tiên lấy từ `vTypeDistribution` trong file vType của mạng. Không có thì dùng `vehicle_mix` trong spec. Áp dụng `exclude_vclass` nếu spec có khai báo.

### 2.3 `calibrate`: xác định khả năng thông qua D_cap

Định nghĩa **D_cap** (xe/h) là mức nhu cầu cao nhất, với phân bố đều theo thời gian và theo hướng (`flat` + `balanced`), mà **fixed‑time ở chu kỳ gốc** còn chạy được bền vững. Hai điều kiện, tính trung bình trên 2 seed:
- tỷ lệ xe được chèn vào mạng `insertion_ratio ≥ 0,97`;
- số xe trong mạng không tăng liên tục: hệ số góc hồi quy tuyến tính của số xe đang chạy trong 30 phút cuối ≤ `slope_tol`. Mặc định `slope_tol` bằng 2% số xe trung bình mỗi phút.

Thuật toán:
1. **Ước lượng ban đầu:** D0 = Σ(số làn của cạnh nguồn) × 300 xe/h/làn × 0,5.
2. **Quét nhân đôi** (×1, ×2, ×4…) cho đến khi điều kiện bị vi phạm. Sau đó **chặt nhị phân** 6 vòng giữa mức đạt cuối cùng và mức trượt đầu tiên.
3. Lưu D_cap, toàn bộ các điểm đã thử (mức nhu cầu, insertion, slope, thời gian chờ, teleport) và đường cong vào `calibration.json`. In bảng tóm tắt.
4. Nếu có file nhu cầu thật (`base_file`), ghi thêm `base_ratio = D_base / D_cap`. Ví dụ leductho: nếu D_base ≈ 4.700 xe/h và D_cap ≈ 4.900 xe/h thì `base_ratio` ≈ 0,96, tức nhu cầu thực tế đã sát giới hạn. Đây là thông tin quan trọng cho người dùng.

Mọi mức tải ở các bước sau được biểu diễn bằng **ρ = D / D_cap**. Nhờ vậy cùng một spec cho ra các tình huống tương đương nhau trên mọi mạng.

### 2.4 `generate`: lấy mẫu kịch bản theo quy trình, không dùng tích Descartes

Mỗi kịch bản là một bộ tham số được **lấy mẫu** từ các phân phối trong spec. Cách này phủ được không gian liên tục và mở rộng được cho mạng lớn.

```yaml
# src/config/scenario_spec_default.yml  (trích)
horizon_s: 3600                 # thời gian agent điều khiển
warmup_max_s: 900               # route phải phủ được horizon + warmup tối đa (mục 4.1)

regimes:                        # ρ = D / D_cap
  free:     {rho: [0.30, 0.55]}
  moderate: {rho: [0.55, 0.85]}
  heavy:    {rho: [0.85, 1.05]}
  oversat:  {rho: [1.05, 1.35]}

profiles:                       # hệ số theo lát thời gian, chuẩn hóa về trung bình = 1
  flat:        {weight: 1}
  am_peak:     {weight: 1}      # đỉnh ở khoảng 1/3 thời gian
  pm_peak:     {weight: 1}      # đỉnh ở khoảng 2/3 thời gian
  double_peak: {weight: 1}
  ramp_up:     {weight: 1}
  recovery:    {weight: 1}      # nửa đầu cao (khoảng 1,4), nửa sau thấp (khoảng 0,6): học cách giải tỏa hàng chờ
  shock:       {weight: 1, spike: [1.6, 2.2], spike_len_slices: [1, 3]}
  # với mỗi profile: biên độ bốc ngẫu nhiên trong [0.7, 1.3] lần biên độ chuẩn, vị trí đỉnh lệch ± 1 lát

spatial:                        # phân bố nguồn
  balanced:    {weight: 2}                            # theo số làn
  axis_major:  {weight: 1, share: [0.60, 0.80]}       # phần cho nhóm major
  axis_minor:  {weight: 1, share: [0.60, 0.80]}       # phần cho nhóm minor
  hotspot:     {weight: 1, boost: [1.5, 2.5]}         # nhân trọng số các nguồn dẫn vào 1 nút đèn chọn ngẫu nhiên
  random_od:   {weight: 1, dirichlet_alpha: 2.0}      # trọng số nguồn ~ Dirichlet

destinations:
  dirichlet_alpha: 3.0          # trọng số đích ~ Dirichlet × số làn → đa dạng tỷ lệ rẽ
  forbid_u_turn: true

splits:
  train: {n: 160, regime_weights: {free: 0.15, moderate: 0.30, heavy: 0.35, oversat: 0.20}}
  val:   {n: 24,  stratify: regime, seeds_per_scenario: 1}
  test:  {n: 48,  stratify: regime}
  ood:                                   # nằm ngoài phân phối train
    n: 16
    regimes: {extreme: {rho: [1.35, 1.6]}, free: {rho: [0.15, 0.30]}}
    spatial_extra: {axis_major_extreme: {share: [0.85, 0.95]}}
    profiles_extra: {double_shock: {}}
  include_base: {val: true, test: true, train_prob: 0.1}   # chỉ khi có base_file
```

Yêu cầu khi lấy mẫu:
- Cho mỗi kịch bản, sinh `scenario_seed` từ một RNG gốc (seed toàn cục cộng tên split). Từ seed đó suy ra mọi tham số con. Ghi toàn bộ tham số đã bốc vào manifest để có thể sinh lại đúng file đó.
- Các tổ hợp ở val, test và OOD **không trùng** tham số với train, vì seed khác nhau và lấy mẫu độc lập. Tập OOD thêm cả mức tải và mẫu hình nằm ngoài phạm vi train.
- Phần sinh trip giữ cách làm đúng của v1: chia theo loại xe và theo lát thời gian, dùng `--vclass`, xuất phát ở mép mạng với `departPos="base"`, sau đó chạy `duarouter` và xóa vType trùng. Độ dài route phải bằng `horizon_s + warmup_max_s`.
- Sinh song song (`--jobs`). In thời gian sinh và dung lượng tập kịch bản.

### 2.5 `validate`: gắn nhãn regime thực tế, không loại kịch bản ùn tắc

Chạy fixed‑time ở chu kỳ gốc, với cùng thiết lập SUMO lúc train (mục 4.3) và cùng warm‑up cố định `warmup_eval_s` (mặc định 300s), 1 seed. Đo các chỉ số:
- `insertion_ratio`, `arrived`, `mean_delay`, `max_vehicles_in_net`, `slope_vehicles`;
- teleport chia theo lý do;
- `detector_saturation`: tỷ lệ thời gian mà occupancy của detector > 0,9, tính trung bình trên các làn;
- `ft_rtw`: reward có trọng số thời gian của fixed‑time, tính bằng **đúng các hàm reward của môi trường**.

**Gắn nhãn `regime_actual`** theo chỉ số đo được, không theo ρ dự định:
- `free` / `moderate`: `slope ≤ slope_tol` và `insertion_ratio ≥ 0,97`; phân hai loại theo `mean_delay` so với `delay_ref` (thời gian chờ ở ρ = 0,5, lấy từ calibration);
- `heavy`: hàng chờ tăng nhưng vẫn giải tỏa được trước khi hết episode, hoặc `insertion_ratio` trong [0,85; 0,97);
- `oversat`: hàng chờ tăng tới cuối episode, hoặc `insertion_ratio` trong [0,5; 0,85).

**`status`:**
- `ok`: dùng được.
- `broken`: chỉ trong ba trường hợp. (a) Có lỗi SUMO, hoặc có cảnh báo *not allowed / No route*. (b) **Kẹt chết**: không xe nào đến đích suốt ≥ 600s trong khi trong mạng còn > 50 xe. (c) `insertion_ratio < 0,5`.

Kịch bản heavy và oversat **không bị loại**. Đây là thay đổi cốt lõi so với v1. Nếu thực tế không đủ số kịch bản cho một regime, sinh bù cho đủ chỉ tiêu của split (tối đa 3 vòng). In cảnh báo nếu vẫn thiếu.

### 2.6 Manifest v2 và báo cáo

- `manifest.json` thêm `schema_version: 2`, `d_cap`, `base_ratio`, và cho mỗi kịch bản: `rho`, `regime_intended`, `regime_actual`, `profile`, `spatial`, mọi tham số đã bốc, mọi chỉ số kiểm định, `status`, `sha256`.
- Code đọc manifest phải chấp nhận cả v1 (không có `regime_actual` thì suy từ `level`).
- `report.md` gồm:
  - D_cap, `base_ratio` và bảng calibration;
  - số kịch bản theo split × regime (cả dự định lẫn thực tế);
  - danh sách kịch bản `broken` kèm lý do;
  - cảnh báo về độ phủ detector và tỷ lệ bão hòa theo regime.

---

## 3. Lấy mẫu kịch bản khi train: ưu tiên regime khó và có kiểm soát

Mở rộng `ScenarioSampler` với ba chế độ:

**`by_regime` (mặc định cho v2).** Bốc regime theo `regime_weights` (dùng `regime_actual`), rồi bốc đều trong regime đó. Mặc định free 0,15 / moderate 0,30 / heavy 0,35 / oversat 0,20, cộng `include_base.train_prob`.

**`plr` (tùy chọn, P2): Prioritized Level Replay (Jiang và cộng sự, 2021).** Ưu tiên những kịch bản mà agent còn đang học được nhiều:
- Điểm của mỗi kịch bản là trung bình advantage dương (GAE, chưa chuẩn hóa) trên các trajectory gần nhất của kịch bản đó.
  - Tính trong callback `on_postprocess_trajectory` ở phía worker. Lấy `scenario_idx` từ `infos` của batch.
  - Cập nhật bộ lấy mẫu của chính worker đó qua `worker.foreach_env(...)`.
- Xác suất bốc: `P = (1 − λ_s)·P_score + λ_s·P_stale`, với `P_score ∝ rank(score)^(−1/β)`; mặc định λ_s = 0,3, β = 0,3.
- **Sàn theo regime:** mỗi regime giữ tối thiểu 10% số lần bốc.
- Ghi log entropy của phân phối `P` và tỷ lệ bốc theo từng regime.

**`uniform` / `round_robin`:** giữ nguyên như v1.

Thứ tự bốc trong `reset`: kịch bản → warm‑up (4.1) → chu kỳ. Mỗi bước dùng một luồng RNG riêng.

---

## 4. Môi trường: cho agent thấy trạng thái ùn tắc thật

### 4.1 Warm‑up ngẫu nhiên (cấu hình `warmup`)
```yaml
environment:
  warmup:
    enabled: true
    train_s: [0, 900]      # bốc đều mỗi episode khi train
    eval_s: 300            # cố định khi val, test và baseline
    controller: native     # chạy chương trình đèn gốc của SUMO trong lúc warm-up
```
- Trong `SumoSimulator._start_simulation()` (hoặc ngay sau khi SUMO được nạp, trước khi dựng `TrafficSignal`):
  1. Chạy `simulationStep()` với chương trình gốc cho tới `t_w`. Trong lúc đó **vẫn gọi `update_detectors_history`**, để observation đầu tiên đã có dữ liệu của cửa sổ chu kỳ.
  2. Rồi mới áp chương trình RL: `set_traffic_light_phase` với kế hoạch khởi tạo và `setPhase(0)`; đặt `next_action_time = t_w`.
  3. `sim_max_time = t_w + num_seconds`. Agent luôn điều khiển đúng `num_seconds`.
- Mọi bộ đếm theo episode (reward, teleport, thống kê) chỉ tính sau warm‑up. Bỏ qua các xe đã đến đích trong lúc warm‑up.
- Baseline fixed‑time và eval phải dùng **đúng cùng** warm‑up `eval_s`.
- Lý do: episode không còn bắt đầu từ mạng rỗng. Agent gặp cả những thời điểm hàng chờ đã có sẵn, nhất là ở profile `recovery` và `shock`.

### 4.2 Cắt ngắn episode khi kẹt chết (`gridlock_truncate`)
```yaml
environment:
  gridlock_truncate: {enabled: true, no_arrival_s: 600, min_vehicles: 50}
```
- Khi điều kiện kẹt chết xảy ra (như định nghĩa ở 2.5b), kết thúc episode bằng **`truncated=True`**, không dùng `terminated`, để giá trị vẫn được bootstrap, và trả obs/reward cho mọi agent. Ghi lại `custom_metrics["gridlock_truncations"]`.
- Lý do: không phí thời gian mô phỏng vào trạng thái không còn tín hiệu học, mà vẫn giữ được các trải nghiệm dẫn tới kẹt.

### 4.3 Thiết lập SUMO cho ùn tắc thực tế (cấu hình `sumo`)
**Hiện trạng:** các tham số SUMO đang được **viết cứng** thành chuỗi `additional_sumo_cmd` ở `scripts/train_mgmq_ppo.py` (khoảng dòng 554–564) và lặp lại ở `scripts/eval_mgmq_ppo.py` (khoảng dòng 189–199, 250). Chuỗi đó gồm `--step-length 1 --lateral-resolution 0.5 --ignore-route-errors --tls.actuated.jam-threshold 30 --no-internal-links true --device.rerouting.adaptation-steps 18 --device.rerouting.adaptation-interval 10`.

**Yêu cầu:** chuyển toàn bộ vào khối `sumo:` trong YAML, và viết một hàm duy nhất `build_sumo_args(sumo_cfg, detector_file) -> str` (ví dụ trong `src/config/config_loader.py`). Train, eval, baseline và pipeline kịch bản **đều gọi hàm này**. Mặc định phải tái tạo **đúng chuỗi cũ**, để các lần chạy cũ vẫn tái lập được.

```yaml
sumo:
  step_length: 1
  lateral_resolution: 0.5     # đã bật mô hình làn phụ (giữ nguyên)
  internal_links: false       # mặc định giữ như cũ; ĐỀ XUẤT bật (true) cho v2, xem bên dưới
  time_to_teleport: 300       # thống nhất cho train, val, test và baseline
  ignore_route_errors: true
  extra_args: "--tls.actuated.jam-threshold 30 --device.rerouting.adaptation-steps 18 --device.rerouting.adaptation-interval 10"
```
- Bật `internal_links` (bỏ `--no-internal-links`) là **thay đổi động học mô phỏng**: xe có thể kẹt lại giữa nút và hàng chờ có thể tràn ngược về nút phía trước (spillback). Đây là phần cốt lõi của ùn tắc đô thị. Trước khi dùng thì đo và báo cáo trên leductho, so với khi tắt:
  - thời gian chạy một episode;
  - D_cap (phải hiệu chỉnh lại);
  - việc detector và các metric vẫn hoạt động: các làn internal không thuộc `controlled_lanes` nên không ảnh hưởng tới feature. Xác nhận lại bằng test.
- Mọi kết quả cũ chạy với `internal_links: false` thì **không so trực tiếp** được với kết quả mới. Ghi rõ trong `report.md` và trong `mgmq_training_config.json`.
- Các thiết lập này nằm trong `env_config` và được dùng thống nhất ở mọi nơi gọi SUMO: train, val, eval, baseline và pipeline kịch bản.

---

## 5. Công thức huấn luyện ổn định (R2)

### 5.1 Siêu tham số
```yaml
ppo:
  episodes_per_iter: 32          # trước đây 16; nếu derive_runtime_scaling tự tính thì đặt giá trị tối thiểu 32
  num_sgd_iter: 4                # trước đây 6
  lr_schedule: [[0, 3.0e-4], [0.6, 1.0e-4], [1.0, 1.0e-4]]   # theo tỷ lệ số iteration đã chạy
  entropy_coeff_schedule: [[0, 0.01], [0.6, 0.003], [1.0, 0.003]]
  group_reward_norm: true        # nhóm theo regime_actual (5.2)
  group_adv_norm: true
  group_key: regime
```
- Chuyển lịch theo tỷ lệ iteration sang lịch theo timestep (`lr_schedule` và `entropy_coeff_schedule` của RLlib tính theo `num_env_steps_sampled`), với tổng timestep = `num_iterations × train_batch_size`. Kiểm tra tên tham số trên phiên bản Ray đang cài. Nếu `MGMQPPO` ghi đè entropy, cập nhật cả ở đó.
- Giữ `smdp_discount` và `time_weighted_loss` như đã có.

### 5.2 Chuẩn hóa theo regime
- Dùng hạ tầng nhóm đã có (`group_reward_norm` và `group_adv_norm`), với khóa nhóm là `regime_actual` của kịch bản đang chạy. Truyền qua info thành `regime_idx` (int), giống cách làm với `scenario_idx`.
- Lý do: return ở oversat và ở free chênh nhau rất xa. Nếu không chuẩn hóa riêng, nhóm có biên độ lớn sẽ chi phối gradient.

### 5.3 Ghi log chẩn đoán theo regime
Trong `DiagnosticCallback`, in bảng theo regime: `rtw`, teleport, `gridlock_truncations`, `adv_std` của nhóm và số episode. Thêm `custom_metrics` tương ứng.

### 5.4 Val, chọn checkpoint và dừng sớm
- Tập val gồm **24 kịch bản phân tầng theo regime, cộng `real_base` nếu có**, mỗi kịch bản chạy 2 seed SUMO cố định. Dùng warm‑up `eval_s` và chu kỳ gốc.
- `val_gain_vs_ft_mean` = trung bình **theo regime** (lấy trung bình trong từng regime trước, rồi lấy trung bình giữa các regime), để mọi regime có trọng số ngang nhau. Log thêm chỉ số theo từng regime và `win_rate`.
- `selection_score` = `val_gain_vs_ft_mean`, giữ giá trị lần gần nhất giữa các đợt eval như đang làm.
- Dừng sớm khi `patience` = 8 lần eval liên tiếp không cải thiện quá `min_delta` = 0,003; `max_iterations` = 400.
- Ghi điểm val của từng kịch bản ra `val_history.csv` trong thư mục trial để phân tích sau.

---

## 6. Eval và báo cáo

- `eval_mgmq_ppo.py`, `eval_baseline_reward.py` và `compare_evals.py`: thêm các cột `regime_actual`, `rho`, `profile`, `spatial`. Tổng hợp theo regime và theo profile. Áp dụng thống nhất warm‑up `eval_s` và thiết lập `sumo`.
- Lưới eval mặc định: {test, ood, real_base} × {chu kỳ gốc, một tổ hợp chu kỳ lẫn lộn} × 3 seed SUMO.
- `compare_evals.py` xuất bảng **theo regime**: mức cải thiện trung bình và trung vị so với fixed‑time, tỷ lệ thắng, và 5 kịch bản tệ nhất.

---

## 7. Quy trình đưa một mạng mới vào (tài liệu `docs/Onboarding_New_Network.md`)

1. Chuẩn bị `network/<net>/`: `.net.xml`, file vType, detector (E2 phủ được hàng chờ, xem 2.2 mục 4), `.sumocfg`.
2. `python scripts/preprocess_network.py --network <net>` (đã có sẵn) để sinh `intersection_config.json`.
3. Nếu chỉ có trip từ OD thật, chạy `tools/fix_demand_vtypes.py` để sinh `base_file`.
4. `python scripts/build_scenarios.py --network <net> --jobs 8`, rồi đọc `report.md`.
5. Train và eval theo mục 5 và 6.

**Kiểm tra tính khả chuyển (bắt buộc):** chạy toàn bộ bước 4 trên **`grid4x4`**, một mạng sẵn có trong repo, **không có file ghi đè spec**. Cộng thêm smoke train 2 iteration trên `grid4x4`. Báo cáo D_cap, số kịch bản theo regime và thời gian chạy. Nếu phải sửa gì riêng cho grid4x4 thì đó là dấu hiệu pipeline chưa đủ tổng quát: sửa ở pipeline, không thêm trường hợp riêng cho mạng.

---

## 8. Test

Thêm `tests/test_scenarios_v2.py`. Các test chạy được không cần SUMO:
1. Gộp spec (mặc định + ghi đè) đúng.
2. Lấy mẫu tham số tái lập theo seed; train, val và test không trùng `scenario_seed`.
3. Gán `regime_actual` từ các chỉ số giả lập đúng ngưỡng.
4. `by_regime`: tần suất bốc khớp trọng số (kiểm định lỏng). `plr`: sàn regime được tôn trọng; kịch bản có điểm cao được bốc nhiều hơn.
5. Đọc được manifest v1 và v2.
6. Lịch `lr` và `entropy` chuyển đổi đúng sang timestep.

Cần SUMO:

7. `analyze` trên leductho và grid4x4: có cạnh nguồn và cạnh đích, trục chính hợp lý, báo cáo độ phủ detector.
8. `calibrate` với số vòng thu nhỏ: D_cap được tìm, và tính đơn điệu được thỏa (D_cap/2 đạt, 2×D_cap trượt).
9. Warm‑up: observation đầu tiên sau `t_w` khác 0 khi có xe; agent điều khiển đúng `num_seconds`; thời điểm quyết định = `t_w + k·C_i`. Chạy lại test chu kỳ thực ở chế độ RL (đã có) kèm warm‑up.
10. `gridlock_truncate`: dựng tình huống kẹt (ρ rất cao, `time_to_teleport` = −1) và kiểm tra episode kết thúc với `truncated` cho mọi agent.
11. `internal_links: true`: env chạy 1 episode không lỗi; feature có cùng shape; test hồi quy legacy vẫn pass khi `internal_links: false`.

Cần SUMO và Ray:

12. Smoke train 2 iteration trên leductho và trên grid4x4 với cấu hình v2.

---

## 9. Kế hoạch thực nghiệm (người dùng tự chạy)

| Run | Kịch bản | Chu kỳ | Mục đích |
|---|---|---|---|
| R1 (đã có) | v1 | native | Mốc |
| R2a | v2 (`by_regime`) cùng công thức ở mục 5 | native | Đo hiệu quả của v2 |
| R2b | như R2a nhưng sampler `plr` | native | Chỉ chạy nếu R2a yếu ở heavy/oversat |
| R2‑final | cấu hình tốt nhất | random 80–150 | Model để triển khai |

Các run R2 dùng `sumo.internal_links: true`. Nếu báo cáo ở mục 4.3 cho thấy mô phỏng chậm quá mức chấp nhận được, giữ `false` và ghi chú lại.

So sánh trên **cùng bộ test v2** với cùng thiết lập SUMO mới. R1 phải được eval lại dưới thiết lập mới (`internal_links`, warm‑up) thì mới so được.

Kỳ vọng:
- R2a hơn R1 ở heavy và oversat, và không kém R1 ở free và moderate;
- val không còn giảm sau đỉnh, hoặc giảm rất ít;
- trên tập OOD, R2a vẫn thắng fixed‑time ở phần lớn kịch bản.

---

## 10. Checklist hoàn thành (Claude Code báo cáo theo danh sách này)

- [ ] 2.1 `build_scenarios.py` với 5 giai đoạn có cache; spec mặc định và cơ chế gộp ghi đè.
- [ ] 2.2 `analyze`: mép mạng, trục chính PCA, nút đèn lân cận, độ phủ detector, hỗn hợp loại xe.
- [ ] 2.3 `calibrate`: D_cap (quét nhân đôi rồi chặt nhị phân, 2 seed), `base_ratio`.
- [ ] 2.4 `generate`: lấy mẫu theo regime/profile/spatial/OD, phủ được horizon + warm‑up.
- [ ] 2.5 `validate`: `regime_actual`, `status` (chỉ loại `broken`), sinh bù cho đủ chỉ tiêu.
- [ ] 2.6 Manifest v2 (đọc được v1), `report.md`.
- [ ] 3 Sampler `by_regime` (mặc định) và `plr` (tùy chọn), với luồng RNG riêng.
- [ ] 4.1 Warm‑up; 4.2 `gridlock_truncate`; 4.3 khối `sumo` cùng `build_sumo_args()` dùng chung (mặc định tái tạo đúng chuỗi cũ), kèm báo cáo so sánh khi bật `internal_links`.
- [ ] 5.1 Lịch `lr` và `entropy`, `episodes_per_iter`, `num_sgd_iter`; 5.2 chuẩn hóa theo regime; 5.3 log theo regime; 5.4 val phân tầng 24 kịch bản × 2 seed, dừng sớm, `val_history.csv`.
- [ ] 6 Eval và so sánh theo regime.
- [ ] 7 `docs/Onboarding_New_Network.md`; pipeline chạy trên grid4x4 **không có file ghi đè**.
- [ ] 8 Test 1–6 pass; test 7–12 pass hoặc ghi rõ lý do chưa chạy.
- [ ] Không vi phạm mục 1. Báo cáo: các file đã sửa, những chỗ khác với mô tả, D_cap và `base_ratio` của leductho và grid4x4, thời gian build kịch bản, mức chậm thêm khi bật `internal_links`.
