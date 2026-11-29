# Chu kỳ đèn khác nhau cho từng nút giao (MGMQ-PPO)

Mỗi nút giao `i` chạy một **chu kỳ cố định riêng** `C_i` (giây, số nguyên) trong suốt một episode.
Mọi nút vẫn dùng **chung một policy** (`default_policy`, model `local_mgmq_model`).
Observation space, action space, công thức reward và input/output ONNX **không đổi**.

## 1. Cấu hình

Trong `src/config/model_config.yml`, mục `environment`:

```yaml
environment:
  cycle_time: 150              # LEGACY: chỉ dùng khi không có khối `cycle`
  cycle:
    mode: random               # fixed | native | per_ts | random
    default: 120
    reference: 120             # C_ref
    per_ts: {}                 # {"A0": 90, "A1": 120}
    random:
      choices: [60, 75, 90, 100, 105, 120, 135, 145, 150]   # hoặc min / max / step
      homogeneous_prob: 0.2
      native_prob: 0.1
      length_weighted: false
    max_retention_s: 400       # ≥ chu kỳ lớn nhất
  per_ts_constraints: {}       # {"A0": {"min_green": 10, "max_green": 80}}
  green_time_norm: 90
  aggregation:
    sampling_interval_s: 10
  compat_legacy: false
  init_green: equal            # equal | native_scaled
  fixed_plan: null             # baseline fixed-time: native | scaled_native
```

| Mode | C_i |
|---|---|
| `fixed` | `default` cho mọi nút (hành vi cũ) |
| `native` | tổng duration của tlLogic gốc trong `.net.xml` |
| `per_ts` | `per_ts[ts_id]`, nút thiếu dùng `default` |
| `random` | bốc lại mỗi episode (dùng khi train) |

Mode `random`: với xác suất `native_prob` mọi nút dùng chu kỳ gốc; nếu không, với xác suất
`homogeneous_prob` mọi nút dùng chung một C khả thi với tất cả; còn lại mỗi nút bốc độc lập một C
**khả thi với chính nút đó**. Nếu chu kỳ gốc không khả thi với một nút, nhánh `native_prob` chuyển sang bốc độc lập.

Một chu kỳ C khả thi với nút có `n` pha xanh khi
`transition + n·min_green ≤ C ≤ transition + n·max_green`.
Chu kỳ không khả thi ở các mode `fixed` / `native` / `per_ts` gây `ValueError` (không tự kẹp).

Seed của bộ lập lịch là `(seed, worker_index, vector_index)`, nên các worker bốc chu kỳ khác nhau
nhưng chạy lại thì tái lập được. `env.reset(seed=s)` reseed bằng `(s, worker_index, vector_index)`.

Mục `ppo`:

```yaml
ppo:
  smdp_discount: true          # γ_i = γ^(C_i / C_ref)
  smdp_scale_lambda: false     # λ_i = λ^(C_i / C_ref)
  time_weighted_loss: true     # trọng số mẫu w_i = C_i / C_ref (mean = 1 trong minibatch)
  group_adv_norm: false        # chuẩn hóa advantage theo nhóm chu kỳ
  group_reward_norm: false     # RMS reward riêng theo nhóm chu kỳ
  cycle_group_edges: [80, 115]
```

Mặc định ở tầng code đều là giá trị legacy (tắt). YAML **không có** khối `cycle` thì
`compat_legacy` tự bật và hành vi trùng với trước khi sửa (đã kiểm bằng
`tests/test_heterogeneous_cycles.py::test_sumo_legacy_regression`).

## 2. Cơ chế bất đồng bộ

- Nút `i` quyết định ở cuối mỗi chu kỳ của chính nó: `next_action_time = now + C_i`.
  `SumoSimulator.step()` chạy mô phỏng đến khi *bất kỳ* nút nào đến lượt và chỉ trả obs/reward cho nút đó.
- Ở bước cuối episode, **mọi** nút đều trả obs/reward (chu kỳ dở dang) để RLlib bootstrap được giá trị.
- Feature của nút = trung bình các mẫu detector trong `(now − C_i, now]` (lấy mẫu mỗi 10s).
- Feature lân cận được tính lại tại thời điểm nút đang quyết định, trên **cùng cửa sổ** `(now − C_i, now]`
  (`NeighborProvider.get_neighbor_snapshot`), nên luôn mới. Một danh sách lân cận đã sort duy nhất được dùng
  cho `neighbor_features`, `neighbor_mask` và `neighbor_directions`.
- Tỷ lệ xanh = `green / green_time_norm` (hằng số toàn cục), nên feature mang thời gian xanh tuyệt đối và
  policy suy ra được ngân sách xanh (tức chu kỳ) mà không cần thêm chiều state.
- `infos[agent]["cycle_time"] = C_i` có trong mọi bước.

## 3. Discount SMDP

Một bước của nút `i` kéo dài `C_i` giây. Để horizon tính theo thời gian thực giống nhau giữa các nút,
`MGMQPPOTorchPolicy.postprocess_trajectory` tính GAE với `γ_i = γ^(C_i / C_ref)`
(và `λ_i = λ^(C_i / C_ref)` nếu bật `smdp_scale_lambda`). `C_i` đọc từ `SampleBatch.INFOS`.
Một trajectory chỉ thuộc một nút trong một episode nên `γ_i` là hằng số trên trajectory.
`ReturnNormalizer` của env dùng cùng `γ_i` khi `smdp_discount` bật (`reward_norm_smdp`).

Tắt cả `smdp_discount` và `time_weighted_loss` thì kết quả postprocess trùng với
`PPOTorchPolicy.postprocess_trajectory` gốc.

## 4. Trọng số loss theo thời gian

Trong 3600s, nút chu kỳ 60s sinh số mẫu gấp 2,5 lần nút 150s. Với `time_weighted_loss`,
mỗi mẫu có trọng số `w = C_i / C_ref` (cột `cycle_weight`), chuẩn hóa mean = 1 trong minibatch,
áp cho surrogate, entropy và value loss. KL và các thống kê log giữ trung bình thường.
Log thêm `cycle_weight_mean`, `cycle_weight_std`. (Cách thay thế: `random.length_weighted: true`
để bốc C với xác suất ∝ C; không bật cả hai.)

Metric `raw_reward_time_weighted = Σ(r · C_i) / num_seconds / N_agents` so sánh được giữa các chu kỳ.

## 5. Train / eval / baseline

```bash
# Train (random cycles theo YAML); --num-seconds để smoke test nhanh
python scripts/train_mgmq_ppo.py --network leductho --iterations 1 --workers 1 --num-seconds 900

# Eval ở chu kỳ do người dùng chọn
python scripts/eval_mgmq_ppo.py --checkpoint <ckpt> --network leductho --cycle-mode fixed --cycle-default 120
python scripts/eval_mgmq_ppo.py --checkpoint <ckpt> --network leductho \
    --cycle-mode per_ts --cycle-per-ts '{"A0": 90, "A1": 120}'

# Baseline fixed-time ở cùng các chu kỳ (greens gốc scale về C_i − transition)
python tools/eval_baseline_reward.py --network leductho --cycle-mode fixed --cycle-default 120 --fixed-plan scaled_native
```

Checkpoint cũ (env_config không có `cycle_config`) được eval tự động với `compat_legacy=True` ở chu kỳ lúc train.
Kết quả eval ghi `cycle_times` của từng nút.

Baseline `fixed_ts`: `scaled_native` đặt một lần các pha xanh = greens gốc scale về `C_i − transition`
(kẹp [min, max], cân lại đúng tổng); sau đó SUMO tự lặp chương trình. `native` giữ chương trình gốc và
chỉ hợp lệ khi `C_i` bằng chu kỳ gốc (mode `native`).

## 6. Hợp đồng runtime cho dịch vụ chạy đèn thật

`policy_meta.json` có khối `cycle_contract` (ví dụ `trained_cycle_range_s`, `green_time_norm`,
`cycle_reference_s`, `discrete_deltas_s`, `compat_legacy`). Dịch vụ inference cần:

1. Gọi inference cho từng nút **ở cuối chu kỳ của chính nút đó**, sớm hơn thời điểm bắt đầu chu kỳ mới
   một khoảng nhỏ hơn thời gian transition cuối chu kỳ, để kế hoạch có sẵn cho đồng hồ đếm lùi.
2. Tổng hợp feature detector (trung bình các mẫu 10s) trên chu kỳ vừa qua của nút; feature lân cận lấy trên
   **cùng cửa sổ thời gian** đó.
3. Tỷ lệ xanh = green / `green_time_norm` (lấy từ `policy_meta.json`).
4. Áp delta (`discrete_deltas_s`) lên kế hoạch hiện hành của nút, cân về tổng 0, kẹp [min_green, max_green]
   của nút rồi cân lại đúng tổng. Chu kỳ của nút không đổi; thứ tự pha không đổi.
5. Chu kỳ thật nằm ngoài `trained_cycle_range_s` thì cảnh báo; tùy chính sách vận hành mà vẫn chạy
   hoặc quay về fixed-time.

Nếu `compat_legacy: true` (model train trước khi có chu kỳ riêng): feature là trung bình 5 mẫu cuối
và model chỉ được train ở một chu kỳ duy nhất.
