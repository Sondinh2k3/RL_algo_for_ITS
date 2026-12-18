# Hướng Dẫn Quy Trình: Tạo Kịch Bản → Training → Chọn Checkpoint → Inference Đánh Giá

Tài liệu này hướng dẫn từng bước toàn bộ quy trình vận hành hệ thống điều khiển đèn giao thông thích ứng **MGMQ-PPO** trên mô phỏng **SUMO** (áp dụng cho `leductho` và mọi mạng lưới mới).

---

## Tổng Quan Luồng Thực Hiện

```mermaid
flowchart LR
    A["0. Chuẩn bị môi trường & Preprocess mạng"] --> B["1. Tạo kịch bản v2 (build_scenarios.py)"]
    B --> C["1b. Trích bộ 8 kịch bản gọn (build_compact_manifest.py)"]
    C --> D["2. Training MGMQ-PPO (train.py)"]
    D --> E["3. Chọn checkpoint cuối trên tập val (select_checkpoint.py)"]
    E --> F["4. Inference & Đánh giá trên tập test / GUI (run_inference.py)"]
```

---

## Bước 0: Kích Hoạt Môi Trường & Tiền Xử Lý Mạng

Mỗi khi mở terminal mới, kích hoạt môi trường ảo và biến `SUMO_HOME`:

```bash
cd /home/sondinh2k3/Documents/ITS_VTS_Working/MGMQ_done/RL_algo_for_ITS
source env.sh
```

> **Chỉ cần chạy 1 lần cho mỗi mạng mới** (mạng `leductho` đã có sẵn `intersection_config.json` và `leductho-base.rou.xml`, có thể bỏ qua nếu không sửa file `.net.xml`):

```bash
# Tạo file chuẩn hóa pha intersection_config.json từ .net.xml và detector.add.xml
python scripts/preprocess_network.py --network leductho

# (Tùy chọn) Nếu file demand gốc cần chuẩn hóa vTypes / route trước khi tạo kịch bản:
python scripts/fix_demand_vtypes.py --network leductho
python scripts/check_demand_quality.py --network leductho
```

---

## Bước 1: Tạo Bộ Kịch Bản Giao Thông

### 1.1. Sinh bộ kịch bản đầy đủ v2 (tự hiệu chỉnh theo `D_cap`)

Chạy một lệnh duy nhất để phân tích mạng, hiệu chỉnh năng lực thông qua `D_cap`, sinh các tập `train / val / test / ood`, gắn nhãn regime thực tế (`free / moderate / heavy / oversat`) và xuất `manifest.json`:

```bash
python scripts/build_scenarios.py --network leductho --jobs 8
```

- **Đầu ra:** `network/leductho/scenarios_v2/` gồm `manifest.json`, `report.md`, `calibration.json`, `network_profile.json` và các file `.rou.xml` theo từng split (`train`, `val`, `test`, `ood`).
- **Cache thông minh:** các stage đều có cache theo hash đầu vào; chỉ chạy lại khi thêm `--force`.
- **Chạy thử nhanh với mạng mới (thu nhỏ số lượng kịch bản):** thêm `--n-scale 0.25`.

### 1.2. Tạo bộ 8 kịch bản train gọn (khuyến nghị)

Trích chọn **8 kịch bản train tương phản cao** (`low`, `moderate`, `high`, `real_base`, `bell`, `shock`, `skew_major`, `skew_minor`) giúp gradient mượt, critic hội tụ nhanh, đồng thời **giữ nguyên toàn bộ split `val / test / ood` độc lập** để đánh giá khách quan:

```bash
python scripts/build_compact_manifest.py --network leductho
```

- **Đầu ra:** `network/leductho/scenarios_v2/manifest_compact8.json`.

---

## Bước 2: Cấu Hình & Chạy Training

### 2.1. Kiểm tra nhanh cấu hình trong `src/config/model_config.yml`

Các mục quan trọng cần khớp với mạng và mục tiêu chạy:

```yaml
network:
  name: leductho
  scenarios:
    enabled: true
    manifest: scenarios_v2/manifest_compact8.json   # hoặc scenarios_v2/manifest.json (274 kịch bản)
    sampling: round_robin                           # mỗi iter phủ đều cả 8 kịch bản
    include_base_prob: 0.0                          # real_base đã nằm trong 8 kịch bản
    val_every: 0                                    # 0 = tắt val lúc train (đánh giá cuối bằng select_checkpoint.py)

ppo:
  learning_rate: 3.0e-4
  vf_clip_param: 100.0
  num_sgd_iter: 8
  grad_clip: 5.0
  kl_target: 0.03
  entropy_coeff: 0.01
  episodes_per_iter: 24                             # 24 = 3 × 8 kịch bản trên 8 workers

training:
  checkpoint_interval: 10
  num_to_keep: null                                 # giữ tất cả checkpoint để chọn sau

environment:
  warmup: {enabled: true, train_s: [300, 300], eval_s: 300, controller: native}
  gridlock_truncate: {enabled: false, no_arrival_s: 600, min_vehicles: 50}
  cycle:
    mode: native                                    # dùng đúng chu kỳ thực tế của từng nút trong .net.xml
```

### 2.2. Chạy Training

```bash
python scripts/train.py \
  --network leductho \
  --iterations 50 \
  --experiment-name leductho_compact8_50it
```

- **Chạy dài hơn (100–150 iter) để tối ưu sâu hơn:** đổi `--iterations 120`.
- **Chạy tiếp từ checkpoint dở dang:** thêm `--resume results_mgmq/leductho_compact8_50it`.
- **Nếu muốn bật lại val xoay vòng ngay trong lúc train:** thêm `--val-every 10`.
- **Đầu ra:** lưu tại `results_mgmq/<experiment_name>/` gồm `mgmq_training_config.json`, `result.json`, và các thư mục `checkpoint_000000`, `checkpoint_000001`, ...

### 2.3. Cách theo dõi sức khỏe trong lúc train

Trong bảng `GESA-MGMQ-PPO DIAGNOSTIC REPORT` in sau mỗi iteration, kiểm tra nhanh 4 chỉ số:
- `RAW per-agent` / `raw_reward_time_weighted`: tăng đều dần qua các iteration.
- `vf_explained_var`: nên vượt `0.80` trong 10–15 iteration đầu và ổn định `0.90–0.98`.
- `clip_fraction`: vùng lành mạnh khoảng `0.05 – 0.25`; `kl_divergence` quanh `0.005 – 0.02`.
- `TIMING`: hiển thị thời gian từng pha `sampling`, `learning`, `val`, `checkpoint`.

---

## Bước 3: Chọn Checkpoint Tốt Nhất (Độc Lập Trên Tập `val`)

Sau khi train xong, chạy đánh giá ngoại tuyến top-k checkpoint trên **đủ kho val cố định** (24 kịch bản phân tầng theo regime × 3 seeds = 72 lượt; với `leductho` hiện có 23 × 3 = 69 lượt vì `moderate` có 5/6 kịch bản):

```bash
python scripts/select_checkpoint.py \
  --trial-dir results_mgmq/leductho_compact8_50it \
  --top-k 4
```

- **Baseline cache:** lần chạy đầu tiên sẽ tính và lưu cache `fixed-time` + `zero-action` (mọi delta = 0) vào `network/<net>/val_baseline_cache_<hash>.json`. Các lần chạy sau tự động **cache hit** (`0s` cho baseline).
- **Đầu ra:**
  - Bảng tổng hợp theo từng regime (`free`, `moderate`, `heavy`, `oversat`) kèm **Mean**, **Median**, **90% Bootstrap CI**, **Win Rate**, và **`vsZero`** (đóng góp thực sự của RL vượt lên trên hành động giữ nguyên `delta = 0`).
  - Lưu chi tiết tại `results_mgmq/<experiment_name>/final_selection.json` và `final_selection.md`.

> **Mẹo chọn checkpoint triển khai:** ngoài `RegMean` (trung bình theo regime so với `fixed-time`), ưu tiên checkpoint có **`vsZero` dương rõ rệt** (90% CI > 0), **Win Rate cao**, và không làm xấu nhóm `free` / `moderate`.

---

## Bước 4: Chạy Inference & Đánh Giá Trên Mô Phỏng SUMO

Đặt biến đường dẫn tới checkpoint đã chọn ở Bước 3 để tiện copy-paste:

```bash
CKPT="results_mgmq/leductho_compact8_50it/MGMQPPO_.../checkpoint_000004"
```

### 4.1. Chế độ Single: Xem trực tiếp bằng SUMO-GUI hoặc chạy nhanh trên lưu lượng thực tế (`base`)

```bash
# 1. Xem trực quan AI điều khiển đèn trên SUMO-GUI (1 episode)
python scripts/run_inference.py \
  --controller ai \
  --checkpoint "$CKPT" \
  --network leductho \
  --gui \
  --episodes 1

# 2. Chạy đối chứng AI vs Max-Pressure (mp) vs Fixed-Time (ft) trên cùng lưu lượng base (3 seeds)
python scripts/run_inference.py \
  --controller ai,mp,ft \
  --checkpoint "$CKPT" \
  --network leductho \
  --episodes 3 \
  --seed 42 \
  --output eval_results/leductho_base_compare.json
```

### 4.2. Chế độ Grid: Đánh giá chính thức trên tập `test`, `ood`, `base` (khuyến nghị cho báo cáo)

Chạy **cùng một cấu hình môi trường, cùng kịch bản, cùng SUMO seed và cùng chu kỳ** cho cả `ai`, `mp` (Max-Pressure) và `ft` (Fixed-Time):

```bash
python scripts/run_inference.py \
  --controller ai,mp,ft \
  --checkpoint "$CKPT" \
  --network leductho \
  --scenario-split test,ood,base \
  --sumo-seeds 42,43,44 \
  --cycle-grid native \
  --out-prefix eval_results/leductho_final
```

- **Đầu ra trong `eval_results/`:**
  - `leductho_final_ai.csv`, `leductho_final_max_pressure.csv`, `leductho_final_fixed_time.csv`: kết quả từng lượt (reward `rtw`, `mean_waiting_s`, `mean_queue`, `throughput`, `mean_travel_time_s`, `teleports`...).
  - Khi danh sách `--controller` có `ft` (`fixed_time`), script **tự động tạo báo cáo so sánh** của từng controller so với `fixed_time` (theo từng split, regime, profile, spatial và 5 kịch bản kém nhất).

### 4.3. So sánh thủ công giữa 2 file CSV bất kỳ

Nếu bạn chạy riêng lẻ từng controller ở các thời điểm khác nhau (ví dụ so 2 checkpoint hoặc so AI với Max-Pressure), dùng `scripts/compare_evals.py`:

```bash
python scripts/compare_evals.py \
  --ai eval_results/leductho_final_ai.csv \
  --baseline eval_results/leductho_final_fixed_time.csv \
  --out eval_results/compare_ai_vs_ft.md \
  --title "MGMQ-PPO vs Fixed-Time (leductho test/ood/base)"
```

---

## Bảng Tóm Tắt Lệnh Nhanh (Từ Đầu Đến Cuối)

```bash
source env.sh

# 1. Tạo kịch bản (chạy 1 lần cho mỗi mạng)
python scripts/build_scenarios.py --network leductho --jobs 8
python scripts/build_compact_manifest.py --network leductho

# 2. Training
python scripts/train.py --network leductho --iterations 50 --experiment-name leductho_compact8_50it

# 3. Chọn checkpoint tốt nhất trên tập val độc lập
python scripts/select_checkpoint.py --trial-dir results_mgmq/leductho_compact8_50it --top-k 4

# 4. Đánh giá chính thức AI vs Max-Pressure vs Fixed-Time trên tập test / ood / base
python scripts/run_inference.py \
  --controller ai,mp,ft \
  --checkpoint results_mgmq/leductho_compact8_50it/MGMQPPO_.../checkpoint_000004 \
  --network leductho \
  --scenario-split test,ood,base \
  --sumo-seeds 42,43,44 \
  --cycle-grid native \
  --out-prefix eval_results/leductho_final
```

---

## Lưu Ý & Xử Lý Sự Cố Thường Gặp

- **Lỗi `Please declare the environment variable 'SUMO_HOME'`:** chưa chạy `source env.sh` trong terminal hiện tại.
- **Lệch cấu hình giữa train và eval:** `run_inference.py` tự đọc cấu hình quan sát từ checkpoint + `model_config.yml`; đảm bảo không đổi `sumo:` (`internal_links`, `time_to_teleport`) hoặc `reward:` giữa lúc train và lúc eval.
- **Thử nghiệm nhanh `select_checkpoint.py` (không chờ đủ 69 lượt):** thêm `--max-per-regime 2 --max-seeds 1`.
- **Thử nghiệm nhanh `run_inference.py` trên 1–2 kịch bản cụ thể:** dùng `--scenario-ids test-000,test-001 --sumo-seeds 42` thay cho `--scenario-split test`.
