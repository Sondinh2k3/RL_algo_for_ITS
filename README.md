# MGMQ-PPO: Điều Khiển Đèn Giao Thông Thích Ứng

[![Python](https://img.shields.io/badge/Python-3.10--3.12-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.24+-green.svg)](https://sumo.dlr.de/docs/index.html)
[![RLlib](https://img.shields.io/badge/Ray%2FRLlib-2.31+-orange.svg)](https://docs.ray.io/en/latest/rllib/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Dự án này triển khai hệ thống **Điều khiển đèn giao thông thích ứng (Adaptive Traffic Signal Control - ATSC)** sử dụng kiến trúc **MGMQ (Multi-Layer Graph Masking Q-Learning)** kết hợp với thuật toán **PPO (Proximal Policy Optimization)**.

**Tác giả:** Son Dinh  
**Email:** ledinhsonx1td@gmail.com

---

## Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc MGMQ](#-kiến-trúc-mgmq)
- [Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [Cài đặt](#-cài-đặt)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
- [Cấu hình](#-cấu-hình)
- [Tham số huấn luyện](#-tham-số-huấn-luyện)
- [Tài liệu](#-tài-liệu)
- [Đóng góp](#-đóng-góp)
- [Giấy phép](#-giấy-phép)

---

## Tổng quan

Dự án bao gồm các thành phần chính:

1. **Module Tiền xử lý (GPI + FRAP):** Chuẩn hóa mạng lưới giao thông SUMO
   - **GPI (General Plug-In):** Chuẩn hóa làn đường với lane aggregation
   - **FRAP (Fine-grained Relation Attention Processing):** Chuẩn hóa pha đèn giao thông

2. **Kiến trúc MGMQ:** Mạng học sâu dựa trên đồ thị
   - **GAT (Graph Attention Network):** Nhúng thông tin giao lộ
   - **GraphSAGE + Bi-GRU:** Nhúng thông tin mạng lưới theo không gian-thời gian

3. **Thuật toán PPO:** Huấn luyện Reinforcement Learning với Actor-Critic

4. **Môi trường SUMO:** Tích hợp với trình mô phỏng giao thông SUMO

---

## Kiến trúc MGMQ

```
State (Observations)                                  
       │                                             
       ▼                                             
┌────────────────────────────────────────────────────┐
│                     MGMQ                           │
│  ┌─────────────┐     ┌──────────────────────────┐  │
│  │     GAT     │────▶│  GraphSAGE + Bi-GRU      │  │
│  │ (Intersection)    │     (Network)            │  │
│  └─────────────┘     └──────────────────────────┘  │
│         │                       │                  │
│         └──────────┬────────────┘                  │
│                    ▼                               │
│            Joint Embedding                         │
│                    │                               │
│         ┌─────────┴─────────┐                      │
│         ▼                   ▼                      │
│    Policy Head         Value Head                  │
│    (Actor)             (Critic)                    │
└────────────────────────────────────────────────────┘
       │                                             
       ▼                                             
Action (Traffic Signal Phase)                        
```

### Các thành phần chính:

| Thành phần | Mô tả | File |
|------------|-------|------|
| **GAT Layer** | Xử lý tương tác giữa các làn xe (Cooperation + Conflict graphs) | `src/models/gat_layer.py` |
| **GraphSAGE + Bi-GRU** | Directional/Topology-aware Spatio-Temporal Aggregation | `src/models/graphsage_bigru.py` |
| **MGMQ Model** | Mô hình hoàn chỉnh với RLlib integration | `src/models/mgmq_model.py` |

---

## Yêu cầu hệ thống

### Phần mềm bắt buộc

| Phần mềm | Phiên bản | Ghi chú |
|----------|-----------|---------|
| Python | 3.10 - 3.12 | Khuyến nghị 3.11 |
| SUMO | 1.24.0+ | Cài đặt từ [sumo.dlr.de](https://sumo.dlr.de/) |
| Git | Mới nhất | Quản lý source code |

### Thư viện Python chính

| Thư viện | Phiên bản | Mô tả |
|----------|-----------|-------|
| `ray[rllib]` | ≥ 2.31.0 | Framework Reinforcement Learning |
| `torch` | ≥ 2.0.0 | Deep Learning backend |
| `gymnasium` | ≥ 1.1.1 | Gym environment API |
| `pettingzoo` | ≥ 1.25.0 | Multi-agent environments |
| `traci` | ≥ 1.24.0 | SUMO Python API |
| `numpy` | ≥ 1.24.0 | Numerical computing |
| `pandas` | ≥ 2.3.3 | Data analysis |

---

## Cài đặt

### 1. Clone dự án

```bash
git clone https://github.com/Sondinh2k3/MGMQ_for_ITS.git
cd MGMQ_for_ITS
```

### 2. Cài đặt SUMO

**Linux (Ubuntu/Debian):**
```bash
sudo add-apt-repository ppa:sumo/stable
sudo apt-get update
sudo apt-get install sumo sumo-tools sumo-doc
```

**macOS:**
```bash
brew install sumo
```

**Windows:**
Tải từ [SUMO Downloads](https://sumo.dlr.de/docs/Downloads.php) và cài đặt.

**Thiết lập biến môi trường:**
```bash
export SUMO_HOME="/usr/share/sumo"  # Linux
export SUMO_HOME="/usr/local/opt/sumo/share/sumo"  # macOS
```

### 3. Cài đặt Poetry (Package Manager)

**Linux/macOS/WSL:**
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

**Windows (PowerShell):**
```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
```

### 4. Cài đặt dependencies

```bash
# Tạo môi trường ảo và cài đặt thư viện
poetry install

# Kích hoạt môi trường ảo
poetry shell
```

### 5. Biến môi trường

```bash
source env.sh   # kích hoạt .venv, đặt SUMO_HOME và PYTHONPATH
```

---

## Cấu trúc thư mục

```
RL_algo_for_ITS/
├── scripts/                     # Điểm chạy (CLI); mọi lệnh chạy từ thư mục gốc
│   ├── preprocess_network.py       # Tạo intersection_config.json (GPI + FRAP)
│   ├── build_scenarios.py          # Sinh bộ kịch bản nhu cầu v2 (scenarios_v2/manifest.json)
│   ├── build_compact_manifest.py   # Rút gọn tập train thành 8 kịch bản đại diện
│   ├── check_demand_quality.py     # Kiểm tra chất lượng file route
│   ├── train.py                    # Huấn luyện MGMQ-PPO
│   ├── select_checkpoint.py        # Chọn checkpoint tốt nhất (offline, trên tập val)
│   ├── run_inference.py            # Chạy AI / max-pressure / fixed-time trên mô phỏng
│   └── compare_evals.py            # So sánh hai CSV đánh giá → báo cáo markdown
│
├── src/
│   ├── config/                  # model_config.yml (cấu hình chính) + loader
│   ├── sim/                     # SumoSimulator: TraCI, đèn, detector, warm-up, kịch bản
│   ├── environment/             # Môi trường RL
│   │   ├── env.py                  # SumoEnvironment (gym)
│   │   ├── rllib_env.py            # SumoMultiAgentEnv cho RLlib
│   │   ├── traffic_signal.py       # Agent một nút: quan sát, hành động, reward
│   │   ├── observations.py         # Hàm quan sát (bản thân + lân cận)
│   │   ├── rewards.py              # Các hàm reward
│   │   ├── reward_normalizer.py    # Chuẩn hóa return
│   │   ├── cycle_schedule.py       # Chu kỳ theo từng nút
│   │   └── scenario_sampler.py     # Bốc kịch bản / warm-up mỗi episode
│   ├── preprocessing/           # GPI (standardizer.py) + FRAP (frap.py)
│   ├── models/                  # MGMQ (GAT + GraphSAGE/Bi-GRU), MLP, phân phối hành động có mask
│   ├── algorithm/               # MGMQ-PPO (SMDP discount, group advantage norm)
│   ├── callbacks/               # Callback RLlib: chẩn đoán, validation, selection score
│   ├── controllers/             # Bộ điều khiển khi inference: AI, max-pressure, fixed-time
│   ├── evaluation/              # Đánh giá theo lưới kịch bản + validation định kỳ
│   └── scenarios/               # Pipeline kịch bản v2: profile mạng, sinh nhu cầu, gán nhãn, FT tham chiếu
│
├── network/<tên>/               # Mạng SUMO: .net.xml, detector.add.xml, intersection_config.json,
│                                #   scenarios_v2/ (manifest, report; file .rou.xml sinh lại được)
├── tests/                       # pytest
├── deploy/                      # Đóng gói triển khai (traffic_rl_features, bundle_tooling, export ONNX)
├── docs/                        # Tài liệu
└── results_mgmq/                # Kết quả huấn luyện (không commit)
```

---

## Hướng dẫn sử dụng

### Bước 1: Tiền xử lý mạng lưới

```bash
python scripts/preprocess_network.py --network leductho
```

Tạo `network/leductho/intersection_config.json` (ánh xạ hướng, pha chuẩn, detector theo hướng).

### Bước 2: Sinh kịch bản nhu cầu

```bash
python scripts/build_scenarios.py --network leductho --jobs 8
python scripts/build_compact_manifest.py --network leductho   # tùy chọn: 8 kịch bản train
```

Chi tiết: [docs/HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md](docs/HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md).

### Bước 3: Huấn luyện

```bash
python scripts/train.py --network leductho --iterations 50 --workers 8
tensorboard --logdir results_mgmq/
```

### Bước 4: Chọn checkpoint

```bash
python scripts/select_checkpoint.py --trial-dir results_mgmq/<thí nghiệm>
```

### Bước 5: Chạy / đánh giá trên mô phỏng

```bash
CK=results_mgmq/<thí nghiệm>/MGMQPPO_.../checkpoint_00000N

# AI, max-pressure và fixed-time trên cùng điều kiện
python scripts/run_inference.py --controller ai,mp,ft --checkpoint $CK --episodes 3

# Đánh giá đầy đủ trên tập test, 3 seed, kèm báo cáo so sánh với fixed-time
python scripts/run_inference.py --controller ai,mp,ft --checkpoint $CK \
    --scenario-split test --sumo-seeds 42,43,44 --cycle-grid native --out-prefix eval_results/test

# Xem trên sumo-gui
python scripts/run_inference.py --controller mp --gui
```

Chi tiết: [docs/Inference_Controllers.md](docs/Inference_Controllers.md).

---

## Tiếp tục training từ lần training trước đó:

```bash
# Tiếp tục training từ experiment trước đó
python scripts/train.py \
    --resume results_mgmq/mgmq_ppo_grid4x4_20260127_003407 \
    --iterations 500

# Resume với GPU và thay đổi learning rate
python scripts/train.py \
    --resume results_mgmq/mgmq_ppo_grid4x4_20260127_003407 \
    --iterations 1000 \
    --gpu \
    --learning-rate 1e-4
```

## Cấu hình

### File cấu hình chính: `src/config/model_config.yml`

```yaml
# Cấu hình mạng lưới
network:
  name: grid4x4
  net_file: network/grid4x4/grid4x4.net.xml
  route_file: network/grid4x4/grid4x4.rou.xml

# Cấu hình tiền xử lý
preprocessing:
  # GPI: Map incoming edges to standard directions (N/E/S/W)
  gpi:
    enabled: true
  # FRAP: Map actual phases to 8 standard phases  
  frap:
    enabled: true

# Cấu hình mô phỏng SUMO
environment:
  num_seconds: 8000       # Thời gian mô phỏng (giây)
  cycle_time: 90          # Chu kỳ đèn (giây)
  yellow_time: 3          # Thời gian đèn vàng
  min_green: 15           # Thời gian đèn xanh tối thiểu
  max_green: 60           # Thời gian đèn xanh tối đa
  use_gui: false          # Sử dụng SUMO GUI

# Danh sách nút giao được điều khiển
networks:
  grid4x4:
    ts_ids: [A0, A1, A2, A3, B0, B1, B2, B3, C0, C1, C2, C3, D0, D1, D2, D3]
```

> **NOTE:** Hệ thống sử dụng cố định 12 làn/giao lộ (3 làn × 4 hướng) làm đầu vào cho GAT.
> Mỗi làn có 4 features: density, queue, occupancy, average_speed.
> Tổng observation dimension: 12 × 4 = 48 features.

---

## Tham số huấn luyện

### Tham số MGMQ Model

| Tham số | Giá trị mặc định | Mô tả |
|---------|------------------|-------|
| `--gat-hidden-dim` | 256 | Kích thước ẩn của GAT |
| `--gat-output-dim` | 128 | Kích thước output của mỗi head GAT |
| `--gat-num-heads` | 4 | Số attention heads |
| `--graphsage-hidden-dim` | 256 | Kích thước ẩn của GraphSAGE |
| `--gru-hidden-dim` | 128 | Kích thước ẩn của Bi-GRU |
| `--dropout` | 0.3 | Dropout rate |

### Tham số PPO

| Tham số | Giá trị mặc định | Mô tả |
|---------|------------------|-------|
| `--learning-rate` | 3e-4 | Learning rate |
| `--gamma` | 0.99 | Discount factor |
| `--lambda` | 0.95 | GAE lambda |
| `--entropy-coeff` | 0.01 | Entropy coefficient |
| `--clip-param` | 0.2 | PPO clip parameter |

### Tham số Training

| Tham số | Giá trị mặc định | Mô tả |
|---------|------------------|-------|
| `--iterations` | 200 | Số iterations huấn luyện |
| `--workers` | 4 | Số parallel workers |
| `--patience` | 50 | Early stopping patience |
| `--reward-threshold` | None | Ngưỡng reward để dừng |
| `--gpu` | false | Sử dụng GPU |
| `--history-length` | 4 | Độ dài window lịch sử quan sát |

### Ví dụ lệnh huấn luyện đầy đủ

```bash
python scripts/train.py \
    --network grid4x4 \
    --iterations 500 \
    --workers 8 \
    --gpu \
    --gat-hidden-dim 128 \
    --gat-num-heads 8 \
    --graphsage-hidden-dim 128 \
    --gru-hidden-dim 64 \
    --learning-rate 1e-4 \
    --gamma 0.99 \
    --entropy-coeff 0.02 \
    --patience 100 \
    --history-length 5 \
    --reward-fn diff-waiting-time
```

---

## Tài liệu

| Tài liệu | Nội dung |
|----------|----------|
| [MGMQ_Algorithm_Documentation.md](docs/MGMQ_Algorithm_Documentation.md) | Kiến trúc MGMQ |
| [MGMQ_Model.md](docs/MGMQ_Model.md) | Chi tiết mô hình trong `src/models` |
| [Preprocessing_Module_Documentation.md](docs/Preprocessing_Module_Documentation.md) | GPI và FRAP |
| [Heterogeneous_Cycles.md](docs/Heterogeneous_Cycles.md), [HUONG_DAN_CHU_KY_KHAC_NHAU.md](docs/HUONG_DAN_CHU_KY_KHAC_NHAU.md) | Chu kỳ khác nhau giữa các nút |
| [HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md](docs/HUONG_DAN_KICH_BAN_V2_TONG_QUAT.md) | Pipeline kịch bản v2 |
| [Onboarding_New_Network.md](docs/Onboarding_New_Network.md) | Đưa một mạng lưới mới vào |
| [Training_Testing_Pipeline.md](docs/Training_Testing_Pipeline.md) | Quy trình huấn luyện và đánh giá |
| [Inference_Controllers.md](docs/Inference_Controllers.md) | Chạy AI / max-pressure / fixed-time |
| [Parameter_Tuning_Guide.md](docs/Parameter_Tuning_Guide.md) | Tinh chỉnh tham số |
| [Model_Bundle_Packaging_Guide.md](docs/Model_Bundle_Packaging_Guide.md) | Đóng gói triển khai (`deploy/`) |

---

## Chạy tests

```bash
source env.sh
pytest tests/                          # toàn bộ
pytest tests/test_controllers.py -v    # một file
RUN_SLOW=1 pytest tests/test_scenario_pool.py   # gồm cả smoke train (Ray, vài phút)
```

---

## Đóng góp

Đây là dự án mã nguồn mở. Mọi đóng góp đều được chào đón!

1. Fork dự án
2. Tạo branch mới (`git checkout -b feature/AmazingFeature`)
3. Commit thay đổi (`git commit -m 'Add some AmazingFeature'`)
4. Push lên branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

---

## Giấy phép

Dự án này được cấp phép theo **MIT License** - xem file [LICENSE](LICENSE) để biết thêm chi tiết.

---

## Tài liệu tham khảo

- **MGMQ Paper:** Multi-agent Graph-based Multi-scale Q-learning
- **Graph Attention Networks:** Veličković et al., ICLR 2018
- **GraphSAGE:** Hamilton et al., NeurIPS 2017  
- **PPO:** Proximal Policy Optimization, Schulman et al., 2017
- **SUMO:** https://sumo.dlr.de/docs/
- **RLlib:** https://docs.ray.io/en/latest/rllib/

---

## Liên hệ

- **Tác giả:** Son Dinh
- **Email:** ledinhsonx1td@gmail.com
- **GitHub:** [Sondinh2k3](https://github.com/Sondinh2k3)

---

## Lưu ý khi sử dụng traci và libsumo

Bạn có thể chọn giữa hai backend để điều khiển mô phỏng SUMO:

### 1. Sử dụng traci (mặc định)
- Không cần thiết lập gì thêm, chỉ cần cài đúng SUMO và thư viện `traci`.
- Phù hợp khi chạy nhiều worker song song hoặc cần khởi tạo/đóng mô phỏng nhiều lần.
- Chạy các lệnh huấn luyện/eval như bình thường:

```bash
python scripts/train.py --network grid4x4 --iterations 200
```

### 2. Sử dụng libsumo (nhanh hơn, single-process)
- Cần thiết lập biến môi trường `LIBSUMO_AS_TRACI=1` trước khi chạy script.
- Phù hợp khi muốn tăng tốc, giảm overhead IPC, hoặc chạy trên môi trường single-process.
- Thiết lập biến môi trường:

```bash
export LIBSUMO_AS_TRACI=1
python scripts/train.py --network grid4x4 --iterations 200
```

#### Lưu ý:
- Không nên dùng libsumo khi cần chạy nhiều worker Ray song song (multi-process), hãy dùng traci.
- Nếu gặp lỗi khởi tạo lại mô phỏng hoặc ActorDiedError, hãy kiểm tra biến môi trường và chỉ dùng libsumo cho single worker.
- Nếu không thiết lập biến môi trường, hệ thống sẽ tự động dùng traci.

---