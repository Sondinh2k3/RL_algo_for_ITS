# Hướng dẫn triển khai: Hỗ trợ chu kỳ đèn khác nhau cho từng nút giao (MGMQ‑PPO)

> **Dành cho Claude Code.** File này mô tả chính xác những gì cần sửa trong repo `RL_algo_for_ITS` để mỗi nút giao chạy một **chu kỳ cố định riêng**, trong khi các đèn vẫn **dùng chung một policy**. Làm lần lượt theo giai đoạn, chạy test sau mỗi giai đoạn, và **không** thay đổi những thứ nằm trong mục 2 ("Bất biến").
>
> Khi gặp chỗ code thực tế khác với mô tả ở đây (số dòng lệch, tên hàm đã đổi…), hãy bám theo **ý định** của mục đó và ghi lại sự khác biệt trong báo cáo cuối.

---

## 1. Bối cảnh và mục tiêu

### 1.1 Hiện trạng
- Hành động ở **cấp chu kỳ**. Ở cuối mỗi chu kỳ, agent quyết định thời gian xanh cho *toàn bộ* chu kỳ kế tiếp. Chế độ đang dùng là `discrete_adjustment`: 8 pha chuẩn × 7 mức {−15, −10, −5, 0, +5, +10, +15}s, các delta được cân để tổng bằng 0 nên tổng chu kỳ không đổi. Đây là điều kiện bắt buộc để đèn thật hiển thị **đồng hồ đếm lùi**.
- `environment.cycle_time` là **một giá trị chung** cho mọi agent. Nó bị ép thành `delta_time` ở `src/environment/drl_algo/env.py` (khoảng dòng 126–135), rồi truyền xuống mọi `TrafficSignal` ở `src/sim/Sumo_sim.py` (khoảng dòng 1203).
- Policy dùng chung: một `default_policy`, model `local_mgmq_model` (Local GNN, K = 4 nút lân cận), xuất ONNX gồm 5 input (`self_features`, `neighbor_features`, `neighbor_mask`, `neighbor_directions`, `action_mask`) và output `logits`.

### 1.2 Mục tiêu
1. Mỗi nút giao có chu kỳ **cố định riêng** C_i. Nút quyết định ở cuối mỗi chu kỳ của chính nó, nên các nút quyết định **bất đồng bộ**.
2. Policy vẫn dùng chung và học đúng khi các nút có chu kỳ khác nhau.
3. Khi train, chu kỳ được **ngẫu nhiên hóa** theo từng nút và từng episode, để file ONNX tổng quát hóa được cho các chu kỳ thật (90, 100, 120, 145s…).
4. Giữ tương thích ngược: với cấu hình cũ (mọi đèn cùng một chu kỳ, bật chế độ legacy), hành vi phải **giống hệt** trước khi sửa.

### 1.3 Vì sao làm được (để hiểu đúng thiết kế)
- `TrafficSignal` đã là đối tượng riêng của từng nút, đã có `delta_time` và `fixed_transition_time` riêng.
- `SumoSimulator.step()` đã chạy theo sự kiện: mô phỏng đến khi *bất kỳ* agent nào đến lượt, và chỉ trả obs/reward cho agent đó.
- PPO dùng chung tham số cập nhật **tập trung, đồng bộ** sau mỗi iteration, còn GAE được RLlib tính **theo từng agent_id**. Việc các nút quyết định lệch thời điểm không làm sai thuật toán học.
- Những gì việc "đồng bộ chu kỳ" từng mang lại được khôi phục bằng các thay đổi trong tài liệu này:
  - feature của nút lân cận luôn mới, nhờ đồng bộ feature lân cận ở mục 5.4;
  - số mẫu cân bằng giữa các nút, nhờ trọng số loss theo thời gian ở mục 6.3;
  - thang reward và horizon thống nhất, nhờ cửa sổ tổng hợp theo chu kỳ (mục 5.3) và discount theo thời gian thực (mục 6.2).

---

## 2. Bất biến (KHÔNG được thay đổi)

| Hạng mục | Giữ nguyên |
|---|---|
| Observation space | `features` [56] = 12 làn × 4 metric + 8 tỷ lệ xanh; `action_mask` [8]. Local GNN: `self_features` [T,56], `neighbor_features` [K,T,56], `neighbor_mask` [K], `neighbor_directions` [K], `action_mask` [8]. Không thêm, bớt hay đổi thứ tự chiều nào. |
| Action space | `MultiDiscrete([7]*8)` (discrete_adjustment), `Box[0,1]^8` (ratio / cycle_level_continuous). Mặc định các delta vẫn là {−15…+15}s. |
| Hàm reward | Không đổi công thức trong `src/environment/drl_algo/rewards.py`. Chỉ được đổi **cửa sổ thời gian** dùng để tổng hợp các metric đầu vào (mục 5.3). |
| Model và ONNX | Không đổi kiến trúc trong `src/models/*`, không đổi tên hay shape input/output của ONNX. |
| Nguyên tắc chu kỳ | Mỗi lần quyết định: Σ(green) + transition_time == C_i (đúng từng giây, kiểu int). Thứ tự pha không đổi. Mọi pha xanh nằm trong [min_green_i, max_green_i]. |

Mọi hành vi mới đều phải nằm sau **cờ cấu hình**. Giá trị mặc định ở tầng code là giá trị *legacy*, tức hành vi cũ.

---

## 3. Tổng quan thay đổi

| # | Thành phần | File | Giai đoạn |
|---|---|---|---|
| 5.1 | Schema cấu hình chu kỳ | `src/config/model_config.yml`, `src/config/config_loader.py` | P0 |
| 5.2 | Bộ lập lịch chu kỳ `CycleScheduler` (mới) | `src/environment/drl_algo/cycle_schedule.py` | P0 |
| 5.3 | `TrafficSignal`: cửa sổ tổng hợp theo chu kỳ, ràng buộc riêng từng nút, chuẩn hóa tỷ lệ xanh toàn cục | `src/environment/drl_algo/traffic_signal.py` | P0 |
| 5.4 | Đồng bộ feature nút lân cận | `src/environment/drl_algo/observations.py`, `NeighborProvider` trong `Sumo_sim.py` | P0 |
| 5.5 | Simulator: chu kỳ từng nút, cuối episode, info `cycle_time`, baseline fixed‑time | `src/sim/Sumo_sim.py` | P0 |
| 5.6 | Env và wrapper RLlib | `src/environment/drl_algo/env.py`, `src/environment/rllib_utils.py` | P0 |
| 5.7 | Script train: tính batch, truyền cấu hình | `scripts/train_mgmq_ppo.py` | P0 |
| 5.8 | Eval, baseline, callback | `scripts/eval_mgmq_ppo.py`, `tools/eval_baseline_reward.py`, `src/callbacks/diagnostic_callback.py` | P0 |
| 5.9 | Test và smoke test | `tests/` | P0 |
| 6.x | Discount SMDP, loss có trọng số theo thời gian, normalizer theo γ của từng agent, khởi tạo xanh từ chương trình gốc | `src/algorithm/mgmq_ppo.py`, `src/preprocessing/observation_normalizer.py`, `traffic_signal.py` | P1 |
| 7.x | Chuẩn hóa advantage / reward theo nhóm chu kỳ | `mgmq_ppo.py`, `observation_normalizer.py` | P2 (tùy chọn) |
| 8 | Ghi hợp đồng chu kỳ vào `policy_meta.json`, cập nhật tài liệu | `scripts/export_mgmq_policy.py`, `docs/` | P3 |

---

## 4. Giai đoạn 0: Chuẩn bị

1. Chạy `pytest tests/ -q` và ghi lại kết quả hiện tại. Có thể có test cần SUMO; test nào fail sẵn từ trước thì ghi chú lại, không cần sửa.
2. Kiểm tra phiên bản Ray: `python -c "import ray; print(ray.__version__)"`. `poetry.lock` ghi 2.9.0. Mục 6.2 cần đọc mã nguồn `ray/rllib/evaluation/postprocessing.py` **của đúng phiên bản đã cài**.
3. Nếu có SUMO (`$SUMO_HOME`), chạy một episode ngắn với cấu hình hiện tại và lưu vết (obs/reward của 3 bước đầu) để dùng cho test hồi quy ở mục 5.9.

---

## 5. Giai đoạn 1 (P0): Chu kỳ riêng từng nút, chạy bất đồng bộ đúng

### 5.1 Schema cấu hình

**`src/config/model_config.yml`**: thêm vào mục `environment` (giữ nguyên `cycle_time` cũ để tương thích):

```yaml
environment:
  cycle_time: 150              # LEGACY. Dùng khi không có khối `cycle` bên dưới.

  cycle:
    # fixed  : mọi nút dùng `default` (giống hành vi cũ)
    # native : mỗi nút dùng tổng duration của tlLogic gốc trong .net.xml
    # per_ts : lấy từ `per_ts`, nút không có trong danh sách dùng `default`
    # random : bốc ngẫu nhiên mỗi episode (dùng khi TRAIN)
    mode: random
    default: 120
    reference: 120             # C_ref, dùng cho discount SMDP và trọng số loss (mục 6)
    per_ts: {}                 # ví dụ {"A0": 90, "A1": 120}
    random:
      choices: [60, 75, 90, 100, 105, 120, 135, 145, 150]  # hoặc dùng min/max/step
      min: null
      max: null
      step: 5
      homogeneous_prob: 0.2    # xác suất một episode cho MỌI nút cùng một chu kỳ
      native_prob: 0.1         # xác suất một episode dùng chu kỳ gốc cho mọi nút
      length_weighted: false   # true: P(C) ∝ C (cách thay thế cho mục 6.3, không bật cả hai)
    max_retention_s: 400       # độ dài bộ đệm mẫu detector (phải ≥ chu kỳ lớn nhất)

  # Ràng buộc riêng từng nút (tùy chọn). Nút không khai báo dùng min_green/max_green chung.
  per_ts_constraints: {}       # ví dụ {"A0": {"min_green": 10, "max_green": 80}}

  # Hằng số TOÀN CỤC để chuẩn hóa feature tỷ lệ xanh: ratio = green / green_time_norm.
  # Mặc định bằng max_green để tương thích checkpoint cũ (đang train với max_green = 90).
  green_time_norm: 90

  aggregation:
    sampling_interval_s: 10    # lấy mẫu detector mỗi 10s (giữ như cũ)

  # true: tái tạo CHÍNH XÁC hành vi cũ (trung bình 5 mẫu cuối, feature lân cận lấy từ
  # lần quyết định trước của nút lân cận, thứ tự hướng lân cận cũ). Dùng để eval checkpoint cũ.
  compat_legacy: false

  init_green: equal            # equal | native_scaled (mục 6.5)
```

Thêm vào mục `ppo` (dùng ở giai đoạn P1/P2):

```yaml
ppo:
  smdp_discount: true          # γ_i = γ^(C_i / C_ref)
  smdp_scale_lambda: false     # nếu true: λ_i = λ^(C_i / C_ref)
  time_weighted_loss: true     # trọng số mẫu w = C_i / C_ref (chuẩn hóa mean = 1 trong minibatch)
  group_adv_norm: false        # P2
  group_reward_norm: false     # P2
  cycle_group_edges: [80, 115] # nhóm 0: C < 80; nhóm 1: 80 ≤ C < 115; nhóm 2: C ≥ 115
```

**`src/config/config_loader.py`**:
- Thêm hàm `get_cycle_config(config) -> dict` trả về khối `cycle` đã chuẩn hóa. Nếu không có khối `cycle`, trả `{"mode": "fixed", "default": cycle_time, "reference": cycle_time, ...}` để giữ hành vi cũ.
- Mở rộng `get_env_config()` thêm các khóa: `cycle_config`, `per_ts_constraints`, `green_time_norm` (mặc định = `max_green`), `aggregation`, `compat_legacy` (mặc định `False` ở YAML mới; nhưng **nếu không có khối `cycle`** thì mặc định `True`, để YAML cũ chạy y như trước), `init_green`.
- Thêm `get_ppo_config()` cho các khóa mới (hoặc mở rộng hàm đang có), mặc định đều **tắt**.
- Kiểm tra cấu hình: `reference > 0`; `choices` không rỗng, hoặc `min ≤ max`; `max_retention_s ≥ max(choices, per_ts values, default)`.

### 5.2 `CycleScheduler` (file mới `src/environment/drl_algo/cycle_schedule.py`)

Không phụ thuộc SUMO. Đây là nơi duy nhất quyết định C_i.

```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math
import numpy as np

@dataclass
class TsTimingInfo:
    ts_id: str
    num_green_phases: int
    transition_time: float          # tổng duration các pha không xanh (vàng / đỏ toàn phần)
    native_cycle: float             # tổng duration toàn bộ tlLogic gốc
    native_greens: List[float]      # duration gốc của từng pha xanh (theo thứ tự green_phase_indices)
    min_green: int
    max_green: Optional[int]        # None hoặc <= 0 nghĩa là không giới hạn

    @property
    def min_feasible_cycle(self) -> int:
        return int(math.ceil(self.transition_time + self.min_green * self.num_green_phases))

    @property
    def max_feasible_cycle(self) -> Optional[int]:
        if not self.max_green or self.max_green <= 0:
            return None
        return int(math.floor(self.transition_time + self.max_green * self.num_green_phases))

    def is_feasible(self, c: int) -> bool:
        hi = self.max_feasible_cycle
        return c >= self.min_feasible_cycle and (hi is None or c <= hi)


class CycleScheduler:
    def __init__(self, cycle_cfg: dict, seed=None):
        self.cfg = cycle_cfg
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed) -> None:
        self.rng = np.random.default_rng(seed)

    def candidate_cycles(self) -> List[int]:
        # Từ random.choices, hoặc range(min, max + 1, step)
        ...

    def sample(self, timings: Dict[str, TsTimingInfo]) -> Dict[str, int]:
        """Trả {ts_id: C_i} (int giây) cho episode hiện tại."""
        ...
```

Quy tắc của `sample()`:
- `fixed`: mọi nút nhận `default`.
- `native`: `round(native_cycle)`.
- `per_ts`: `per_ts.get(ts_id, default)`.
- `random`:
  1. Với xác suất `native_prob`: mọi nút dùng chu kỳ gốc.
  2. Nếu không, với xác suất `homogeneous_prob`: bốc **một** C trong `candidate_cycles()` sao cho C khả thi với **mọi** nút. Nếu không có C nào như vậy thì chuyển sang bước 3.
  3. Còn lại: mỗi nút bốc độc lập một C trong các ứng viên **khả thi với chính nút đó**. Nếu `length_weighted` thì xác suất ∝ C.
- Sau khi chọn: nếu C không khả thi với nút (chỉ xảy ra ở các mode fixed/native/per_ts), **raise `ValueError`**, trong thông báo ghi rõ `ts_id`, C, `[min_feasible_cycle, max_feasible_cycle]`, `transition_time`, `num_green_phases`. Không được tự kẹp giá trị một cách im lặng.
- Ở mode `random`, nếu một nút không có ứng viên khả thi nào thì cũng raise lỗi với thông tin tương tự.
- Mọi C trả về là `int`.

Ví dụ tham khảo (ước lượng từ `network/leductho/leductho.net.xml`, `min_green = 15`): nút `cluster10222796214_…` có 4 pha xanh và transition khoảng 16s, nên C_min ≈ 76s; như vậy 60 và 75 không khả thi với nút này. Nút `cluster10123839429_…` có 2 pha, transition khoảng 8s, nên C_min ≈ 38s.

### 5.3 `TrafficSignal` (`src/environment/drl_algo/traffic_signal.py`)

**a) Tham số khởi tạo mới.** Tất cả đều là keyword và có mặc định legacy:

```python
green_time_norm: Optional[float] = None,   # None → dùng self.max_green (hành vi cũ)
sampling_interval_s: float = 10.0,
max_retention_s: float = 400.0,
compat_legacy: bool = True,
init_green: str = "equal",                 # mục 6.5
native_greens: Optional[List[float]] = None,
```

`delta_time`, `min_green`, `max_green` giữ tên cũ nhưng giờ là **giá trị riêng của nút**, do simulator truyền vào. Giữ nguyên các assert về tính khả thi (dòng khoảng 212–219), và thêm `ts_id` cùng `delta_time` vào thông báo lỗi.

**b) Bộ đệm mẫu theo thời gian, thay cho `MAX_HISTORY_SAMPLES = 5`.**

Hiện tại `update_detectors_history()` lấy mẫu mỗi 10s nhưng `_append_history` chỉ giữ 5 mẫu cuối. Hệ quả là state và reward chỉ phản ánh khoảng 50s cuối chu kỳ: với chu kỳ 150s đó chỉ là 1/3 cuối, với 60s gần như cả chu kỳ. Cách làm này cũng **lệch với tài liệu** `docs/MGMQ_Algorithm_Documentation.md` §5 (vốn ghi là aggregate toàn bộ mẫu trong chu kỳ).

Yêu cầu:
- Thêm `self._sample_times: collections.deque` và cho các buffer trong `detector_history[metric][det]` thành `deque` cùng độ dài, với `maxlen = ceil(max_retention_s / sampling_interval_s) + 2`. **Không** reset `detector_history` khi sang chu kỳ mới.
- Thêm hàm:

```python
def _window_mean(self, values, times, window_s: float, now: float, fallback: float) -> float:
    """Trung bình các mẫu có (now - window_s) < t <= now. Không có mẫu nào → fallback."""
```

- `_get_detector_metric(metric, fallback=0.0, window_s=None)`:
  - `compat_legacy=True`: giữ đúng hành vi cũ (trung bình **5 mẫu cuối**).
  - Ngược lại: `window_s = window_s or self.delta_time`, rồi tính trung bình trong cửa sổ `(now − window_s, now]`.
- Các getter `get_lanes_density_by_detectors`, `get_lanes_queue_by_detectors`, `get_lanes_occupancy_by_detectors`, `get_lanes_average_speed_by_detectors` nhận thêm tham số `window_s=None` và chuyển tiếp xuống. Hàm `get_aggregated_occupancy()` cũng dùng cửa sổ này.
- `reward_metrics_history` vẫn được **reset ở ranh giới chu kỳ** như cũ (`update_cycle_vehicle_tracking`). Khi `compat_legacy=False` thì **bỏ giới hạn 5 mẫu**: giữ toàn bộ mẫu của chu kỳ, với `max_size = ceil(delta_time / sampling_interval_s) + 2`. Khi `compat_legacy=True` thì giữ giới hạn 5.
- `_get_waiting_time_from_detectors()`: thay hằng `SAMPLING_INTERVAL_S` bằng `self.sampling_interval_s`.
- `update_detectors_history()`: dùng `self.sampling_interval_s`; mỗi lần lấy mẫu thì append `now` vào `_sample_times`.

> Thứ tự gọi trong `Sumo_sim.step()`: `simulationStep → update_detectors_history → kiểm tra time_to_act → compute_observation/compute_reward → (bước kế tiếp) set_next_phase → update_cycle_vehicle_tracking`. Vì vậy mẫu lấy tại đúng thời điểm ranh giới chu kỳ (ví dụ t = 150) được tính vào chu kỳ vừa kết thúc. Hãy giữ nguyên thứ tự này.

**c) Chuẩn hóa tỷ lệ xanh bằng hằng số toàn cục.** Trong `get_green_time_ratios()` (khoảng dòng 613–625):

```python
norm = self.green_time_norm if self.green_time_norm else self.max_green
ratios[i] = np.clip(std_greens[i] / norm, 0.0, 1.0)
```

Lý do: giá trị feature phải mang **thời gian xanh tuyệt đối**, để policy và critic suy ra được ngân sách xanh (tức chu kỳ) mà không cần thêm chiều state. Không được chuẩn hóa theo `total_green_time` của từng nút, và cũng không dùng `max_green` riêng từng nút làm mẫu số.

**d) Snapshot feature cho nút lân cận.** Thêm hàm:

```python
def compute_features_snapshot(self, window_s: float) -> np.ndarray:
    """Vector 56 chiều [48 lane features trên cửa sổ (now - window_s, now] + 8 tỷ lệ xanh hiện hành].
    Không ghi vào observation_history. Dùng cho nút lân cận tại thời điểm agent khác quyết định."""
```

Hàm này gọi `_build_full_features(self, window_s=window_s)` ở `observations.py` (xem 5.4).

**e) Thời điểm quyết định.** Giữ nguyên: `next_action_time = now + self.delta_time` trong `set_next_phase` và `update_timing`. Chỉ cần `delta_time` là giá trị của từng nút.

### 5.4 Đồng bộ feature nút lân cận (`observations.py` và `NeighborProvider`)

**Vấn đề.** `NeighborTemporalObservationFunction.__call__` (khoảng dòng 205–222) lấy feature lân cận bằng `neighbor_provider.get_observation_history(nid, T)`, tức obs mà **nút lân cận** tính ở *lần quyết định gần nhất của chính nó*. Khi các nút lệch chu kỳ, dữ liệu này có thể cũ tới gần trọn một chu kỳ của nút lân cận.

**Sửa.**
1. `_build_lane_features(ts, window_s=None)` và `_build_full_features(ts, window_s=None)` nhận thêm `window_s` và truyền xuống các getter (mục 5.3b).
2. `NeighborProvider` (trong `Sumo_sim.py`) thêm hàm:

```python
def get_neighbor_snapshot(self, ts_id: str, window_s: float) -> Optional[np.ndarray]:
    ts = self.traffic_signals.get(ts_id)
    return None if ts is None else ts.compute_features_snapshot(window_s)
```

3. Trong `NeighborTemporalObservationFunction`, khi `compat_legacy=False`:
   - Giữ một `self._neighbor_hist = deque(maxlen=T)`; mỗi phần tử là mảng [K, 56] (snapshot lân cận ở **các lần quyết định của chính agent này**).
   - Mỗi lần `__call__` (được gọi đúng một lần mỗi lần agent quyết định, kể cả lúc reset): với mỗi nút lân cận, gọi `get_neighbor_snapshot(nid, window_s=self.ts.delta_time)`. Cửa sổ thời gian dùng **chu kỳ của agent đang quyết định**, nên self và neighbor phủ cùng một khoảng thời gian. Ghép thành [K, 56], append vào `_neighbor_hist`, rồi dựng `neighbor_features` [K, T, 56] từ `_neighbor_hist` (pad 0 ở đầu nếu chưa đủ T).
   - `neighbor_mask[i] = 1` khi nút lân cận tồn tại (có trong `traffic_signals`), không phụ thuộc lịch sử.
   - **Dùng một danh sách lân cận có thứ tự duy nhất** cho cả `neighbor_features`, `neighbor_mask` và `neighbor_directions` (xem lỗi B ở mục 9).
   - Khi `compat_legacy=True`: giữ nguyên code cũ.
4. Reset `_neighbor_hist` ở đầu mỗi episode. Đối tượng observation được tạo lại cùng `TrafficSignal` mỗi lần reset, nên chỉ cần xác nhận điều này đúng.

### 5.5 Simulator (`src/sim/Sumo_sim.py`)

**a) Tham số mới cho `SumoSimulator.__init__`:** `cycle_config`, `per_ts_constraints`, `green_time_norm`, `aggregation`, `compat_legacy`, `init_green`, `cycle_seed`. Tạo `self.cycle_scheduler = CycleScheduler(cycle_config, seed=cycle_seed)` và `self.current_cycles: Dict[str, int] = {}`.

**b) `_build_traffic_signals`, chia làm hai pha:**
1. **Thu thập timing.** Trước vòng `for` tạo `TrafficSignal`: với mỗi `ts_id`, đọc `logic = conn.trafficlight.getAllProgramLogics(ts_id)[0]`, xác định `green_phase_indices` (giữ logic hiện có: ưu tiên `phase_config`, fallback sang logic), rồi tính:
   - `transition_time = self._fixed_transition_time(logic)` (đã có sẵn);
   - `native_cycle` = tổng duration mọi pha;
   - `native_greens` = duration của các pha trong `green_phase_indices`;
   - `min_green` / `max_green` = `per_ts_constraints.get(ts_id, {})`, fallback giá trị chung.

   Gom tất cả thành `Dict[str, TsTimingInfo]`. Có thể cache phần tĩnh (transition, native) sau lần đầu, vì mạng không đổi giữa các episode.
2. `self.current_cycles = self.cycle_scheduler.sample(timings)`.
3. Trong vòng `for`, tạo `TrafficSignal(..., delta_time=self.current_cycles[ts_id], min_green=..., max_green=... (của nút), green_time_norm=..., sampling_interval_s=..., max_retention_s=..., compat_legacy=..., init_green=..., native_greens=...)`.
4. In một dòng log tóm tắt chu kỳ mỗi episode, ví dụ `[SumoSim] cycles: {A0: 90, A1: 120, ...}`, và cho phép tắt bằng cờ verbose.

**c) `step()`, xử lý cuối episode** (khoảng dòng 679–691). Hiện tại chỉ agent `time_to_act` mới được trả obs/reward. Khi hết giờ mô phỏng, các nút đang giữa chu kỳ không có transition cuối, nên RLlib có thể bỏ transition đó hoặc không bootstrap được giá trị. Sửa thành:

```python
episode_over = self.get_sim_step() >= self.sim_max_time
for ts_id in self.ts_ids:
    ts = self.traffic_signals.get(ts_id)
    if ts is None:
        continue
    if ts.time_to_act or episode_over:
        observations[ts_id] = ts.compute_observation()
        rewards[ts_id] = ts.compute_reward()
```

- **Bỏ** điều kiện `or self.fixed_ts` ở chỗ này. Với chu kỳ khác nhau, nếu giữ điều kiện đó thì mọi nút đều bị tính reward giữa chu kỳ mỗi khi *bất kỳ* nút nào đến lượt. Điều này làm sai baseline, nhất là với `diff-waiting-time` vốn có trạng thái. Nếu muốn tương thích tuyệt đối khi `compat_legacy=True`, có thể giữ điều kiện cũ trong nhánh legacy.
- Reward cho phần chu kỳ dở dang dùng đúng các hàm reward hiện có. Các metric là trung bình nên vẫn có nghĩa.

**d) Info `cycle_time` cho từng agent.** Trong `get_per_agent_info()`, thêm `info[f"{ts}_cycle_time"] = int(signal.delta_time)`. `SumoMultiAgentEnv.step()` đã tự tách các khóa có tiền tố `"{agent_id}_"` vào `new_info[agent_id]`, nên agent sẽ nhận `infos[agent_id]["cycle_time"]`. Mục 6.2 dùng giá trị này.

Thêm phương thức `get_cycle_times() -> Dict[str, int]` (trả `dict(self.current_cycles)`).

**e) Baseline fixed‑time với chu kỳ tùy ý.** Khi `fixed_ts=True` mà C_i khác `native_cycle` (mode `per_ts`, `fixed`, `random`), chương trình gốc của SUMO đang chạy với chu kỳ gốc chứ không phải C_i. Thêm tùy chọn `fixed_plan: native | scaled_native` (mặc định `scaled_native` khi C_i ≠ native):
- `scaled_native`: ở đầu episode, đặt một lần các duration xanh = `native_greens` scale tỉ lệ về `G_i = C_i − transition_time`, kẹp vào [min, max] rồi cân lại về đúng tổng (dùng helper ở mục 6.5). Gọi `set_traffic_light_phase(ts_id, greens)` **một lần**; sau đó SUMO tự lặp chương trình.
- `native`: giữ nguyên chương trình gốc. Khi đó **phải** dùng mode `native` để `delta_time` khớp.

**f) Không đổi** `set_traffic_light_phase()`. Việc gọi `setPhase(ts_id, 0)` ở mỗi ranh giới chu kỳ của từng nút vẫn đúng.

### 5.6 Env và wrapper RLlib

**`src/environment/drl_algo/env.py`**
- Thêm tham số: `cycle_config=None`, `per_ts_constraints=None`, `green_time_norm=None`, `aggregation=None`, `compat_legacy=True`, `init_green="equal"`, `fixed_plan=None`, `worker_index=0`, `vector_index=0`, `cycle_seed=None`.
- Nếu `cycle_config is None`, dựng `{"mode": "fixed", "default": cycle_time, "reference": cycle_time}`. Các assert chung về `cycle_time` (khoảng dòng 122–124) chỉ áp dụng cho mode `fixed`; tính khả thi theo từng nút do `CycleScheduler` / `TrafficSignal` kiểm tra.
- `self.delta_time` và `self.cycle_time` giữ lại để tương thích, gán bằng `cycle_config["reference"]`. Tìm mọi chỗ đọc hai thuộc tính này (`grep -rn "\.delta_time\|\.cycle_time"`) và xác nhận không có chỗ nào giả định đó là chu kỳ chung của mọi agent.
- Seed cho scheduler: `cycle_seed` = hash ổn định của `(sumo_seed hoặc training seed, worker_index, vector_index)`. Trong `reset(seed=...)`: nếu `seed` khác None thì `simulator.cycle_scheduler.reseed((seed, worker_index, vector_index))`. Mục tiêu là các worker bốc chu kỳ khác nhau và chạy lại thì tái lập được.
- Truyền toàn bộ tham số mới xuống `SumoSimulator`.
- Thêm `get_cycle_times()` (ủy quyền cho simulator).

**`src/environment/rllib_utils.py`**
- `register_sumo_env`: truyền `worker_index` và `vector_index` từ `EnvContext`:

```python
register_env(
    env_name,
    lambda env_config: SumoMultiAgentEnv(**{
        **config_dict, **env_config,
        "worker_index": getattr(env_config, "worker_index", 0),
        "vector_index": getattr(env_config, "vector_index", 0),
    }),
)
```

- `SumoMultiAgentEnv.step()`: không cần đổi logic. Xác nhận `infos[agent]["cycle_time"]` có mặt cho mọi agent nằm trong `obs`.

### 5.7 Script train (`scripts/train_mgmq_ppo.py`)

- `derive_runtime_scaling` (khoảng dòng 83–131): thay `episode_steps = num_seconds // cycle_time` bằng số quyết định **kỳ vọng** của mỗi agent:

```python
def expected_decisions_per_agent(cycle_cfg, num_seconds) -> float:
    # fixed: num_seconds / default
    # per_ts: trung bình của num_seconds / C trên các nút (nút thiếu dùng default)
    # native: num_seconds / default (xấp xỉ), hoặc đọc tlLogic từ net_file nếu dễ làm
    # random: num_seconds * mean(1 / C) trên candidate_cycles (có tính length_weighted)
```

  Sau đó `train_batch_size = round(num_agents * expected_decisions * episodes_per_iter)`. Giữ nguyên các phần còn lại. In thêm dòng log về chế độ chu kỳ.
- `train_mgmq_ppo(...)`: nhận và đưa vào `env_config` các khóa mới (`cycle_config`, `per_ts_constraints`, `green_time_norm`, `aggregation`, `compat_legacy`, `init_green`). `env_config` đã được lưu vào `mgmq_training_config.json` (khoảng dòng 735), nên cần đảm bảo các khóa mới serialize được ra JSON.
- `create_mgmq_ppo_config`: gắn các khóa PPO tùy biến theo đúng cách đã làm với `kl_coeff_floor`:

```python
config["smdp_discount"] = ppo_cfg.smdp_discount
config["smdp_scale_lambda"] = ppo_cfg.smdp_scale_lambda
config["time_weighted_loss"] = ppo_cfg.time_weighted_loss
config["group_adv_norm"] = ppo_cfg.group_adv_norm
config["cycle_reference"] = cycle_cfg["reference"]
config["cycle_group_edges"] = ppo_cfg.cycle_group_edges
```

- Thêm CLI `--num-seconds` (override YAML) để chạy smoke test nhanh.

### 5.8 Eval, baseline, callback

- **`scripts/eval_mgmq_ppo.py`**:
  - Dòng khoảng 210: `int(stored_env_config.get("cycle_time", ...))` sẽ lỗi nếu cấu hình mới không còn là một số. Hãy đọc `cycle_config` nếu có.
  - Thêm CLI `--cycle-mode {fixed,native,per_ts,random}`, `--cycle-default`, `--cycle-per-ts '<json>'` để eval ở **chu kỳ do người dùng chỉ định**, không bị ràng buộc vào chu kỳ lúc train.
  - Khi eval một checkpoint cũ (env_config đã lưu không có `cycle_config`), tự đặt `compat_legacy=True`.
  - Ghi `cycle_times` của từng nút vào file kết quả.
- **`tools/eval_baseline_reward.py`**: dùng cùng các tùy chọn chu kỳ như eval, cộng với `fixed_plan` (mục 5.5e). Sửa dòng `expected_steps = num_seconds // cycle_time` cho phù hợp với chu kỳ từng nút.
- **`src/callbacks/diagnostic_callback.py`**: `raw_episode_reward` là tổng reward của mọi bước, nên với chu kỳ ngắn sẽ có nhiều bước hơn. Thêm metric `raw_reward_time_weighted = Σ(r · C_i) / num_seconds / N_agents`. Có thể tích lũy trong env, song song với `_episode_raw_reward`: mỗi bước cộng `r_i * C_i`. Giữ nguyên metric cũ.

### 5.9 Test và smoke test (P0)

Thêm `tests/test_heterogeneous_cycles.py`. Các test 1–4 **không cần SUMO**: dùng một `FakeDataProvider` cài đủ các hàm mà `TrafficSignal` gọi tới (`get_controlled_lanes`, `get_detector_length`, `get_sim_time`, `should_act`, `get_detector_*`, `set_traffic_light_phase`…), với thời gian mô phỏng do test điều khiển.

1. `CycleScheduler`: mode fixed / native / per_ts trả đúng giá trị; mode random chỉ trả C khả thi; C không khả thi thì raise `ValueError` với thông báo đủ thông tin; cùng seed cho cùng kết quả; `homogeneous_prob = 1` cho mọi nút cùng một C.
2. Bảo toàn chu kỳ: với C ∈ {60, 90, 120, 145} và 2–4 pha, sau 50 hành động `discrete_adjustment` ngẫu nhiên, luôn có `sum(green) + transition == C` và mọi pha nằm trong [min, max].
3. Cửa sổ tổng hợp: nạp mẫu nhân tạo (giá trị = thời điểm lấy mẫu); với C = 150 và `compat_legacy=False`, feature bằng trung bình các mẫu trong (t − 150, t]; với `compat_legacy=True`, bằng trung bình 5 mẫu cuối.
4. `get_green_time_ratios()` dùng `green_time_norm` chứ không dùng `max_green` của nút.
5. (Cần SUMO) Bất đồng bộ: mạng `leductho` (3 nút), `per_ts` = {nút 1: 90, nút 2: 120, nút 3: 145}, `num_seconds = 900`, hành động ngẫu nhiên hợp lệ:
   - thời điểm mỗi nút có mặt trong `obs` là bội số của C_i (bỏ qua bước cuối);
   - xác minh trong SUMO bằng `traci.trafficlight.getPhase` qua từng giây: khoảng thời gian giữa hai lần pha quay về 0 đúng bằng C_i;
   - ở bước có `__all__ = True`, **cả 3 nút** đều có obs và reward;
   - `infos[agent]["cycle_time"] == C_i`.
6. (Cần SUMO) Hồi quy: YAML không có khối `cycle` (tức `compat_legacy=True`, `fixed = 150`) phải cho obs/reward 3 bước đầu **trùng** với vết lưu ở Giai đoạn 0 (cùng seed).
7. (Cần SUMO và Ray) Smoke train: `python scripts/train_mgmq_ppo.py --network leductho --iterations 1 --workers 1 --num-seconds 900` với `cycle.mode: random`. Chạy hết, không lỗi, có checkpoint.

**Điều kiện xong P0:** test 1–4 pass; test 5–7 pass nếu môi trường có SUMO/Ray, nếu không có thì ghi rõ là chưa chạy được; các test cũ không fail thêm.

---

## 6. Giai đoạn 2 (P1): Học đúng khi chu kỳ khác nhau

### 6.1 Nguyên tắc
Mỗi trajectory của một agent trong một episode có **một C_i cố định**, vì chu kỳ chỉ đổi giữa các episode. Do đó γ_i, λ_i và trọng số w_i là **hằng số trên cả trajectory**, nên có thể xử lý gọn trong `postprocess_trajectory`.

### 6.2 Discount SMDP: override `postprocess_trajectory` trong `MGMQPPOTorchPolicy`

1. Mở mã nguồn của Ray đã cài: `python -c "import ray.rllib.evaluation.postprocessing as p; print(p.__file__)"`, đọc `compute_gae_for_sample_batch`. Ở Ray 2.9, hàm này tính `last_r` (bằng 0 nếu terminated, ngược lại bằng giá trị V của obs cuối qua `sample_batch.get_single_step_input_dict(policy.model.view_requirements, index="last")` và `policy._value(**input_dict)`), rồi gọi `compute_advantages(sample_batch, last_r, gamma, lambda, use_gae, use_critic)`.
2. Viết `_compute_gae_with(policy, sample_batch, gamma, lam)`: **sao chép đúng logic đó** của phiên bản đang cài, chỉ thay hai tham số `gamma` và `lambda`. Không gọi hàm gốc rồi tạm sửa `policy.config`.
3. Override:

```python
@override(PPOTorchPolicy)
def postprocess_trajectory(self, sample_batch, other_agent_batches=None, episode=None):
    with torch.no_grad():
        cfg = self.config
        c_ref = float(cfg.get("cycle_reference") or 0) or None
        c = _extract_cycle_time(sample_batch, default=c_ref)   # đọc từ SampleBatch.INFOS
        ratio = (c / c_ref) if (c and c_ref) else 1.0
        gamma = cfg["gamma"] ** ratio if cfg.get("smdp_discount") else cfg["gamma"]
        lam = cfg["lambda"] ** ratio if cfg.get("smdp_scale_lambda") else cfg["lambda"]
        batch = _compute_gae_with(self, sample_batch, gamma, lam)
        n = batch.count
        w = ratio if cfg.get("time_weighted_loss") else 1.0
        batch["cycle_weight"] = np.full(n, w, dtype=np.float32)
        batch["cycle_group"] = np.full(n, _cycle_group(c, cfg.get("cycle_group_edges")), dtype=np.int64)
        return batch
```

- `_extract_cycle_time`: duyệt `sample_batch.get(SampleBatch.INFOS)`, lấy giá trị `"cycle_time"` đầu tiên trong các phần tử là `dict`. Không tìm thấy (ví dụ dummy batch lúc khởi tạo policy) thì trả `default`.
- **Luôn** thêm hai cột `cycle_weight` và `cycle_group`, kể cả với dummy batch, để RLlib ghi nhận view requirement khi `_initialize_loss_from_dummy_batch` thấy `loss()` truy cập chúng. Viết test kiểm tra hai cột này **có mặt trong `train_batch`** khi vào `loss()`. Nếu bị RLlib lược bỏ, thêm thủ công `self.view_requirements["cycle_weight"] = ViewRequirement(used_for_training=True)` (tương tự cho `cycle_group`) **trước** khi gọi `_initialize_loss_from_dummy_batch`, hoặc theo cách tương đương phù hợp với Ray 2.9.
- Khi `smdp_discount=False` và `time_weighted_loss=False`, kết quả phải **trùng** với `PPOTorchPolicy.postprocess_trajectory` gốc. Viết test cho điều này.

### 6.3 Loss có trọng số theo thời gian (`MGMQPPOTorchPolicy.loss`)

Lý do: chu kỳ 60s sinh nhiều mẫu gấp 2,5 lần chu kỳ 150s trong cùng 3600s. Nếu không có trọng số, gradient bị các nút chu kỳ ngắn chi phối.

```python
w = train_batch["cycle_weight"] if (self.config.get("time_weighted_loss") and "cycle_weight" in train_batch) else None
if w is not None:
    w = w / (w.mean() + 1e-8)            # mean = 1 trong minibatch, không đổi thang loss
    def wmean(t):
        if mask is not None:
            ww = w * mask
            return torch.sum(t * ww) / (torch.sum(ww) + 1e-8)
        return torch.sum(t * w) / (torch.sum(w) + 1e-8)
else:
    wmean = reduce_mean_valid
```

- Dùng `wmean` cho: phần surrogate (`-surrogate_loss`), phần entropy trong `total_loss`, và `mean_vf_loss`.
- Giữ `mean_kl_loss` và các thống kê log với `reduce_mean_valid` như cũ.
- Bước chuẩn hóa advantage theo minibatch giữ nguyên. Mục 7.1 là phương án theo nhóm, chỉ bật bằng cờ.
- Ghi log thêm `cycle_weight_mean` và `cycle_weight_std` vào `tower_stats` / `stats_fn`.

### 6.4 `ReturnNormalizer` với γ của từng agent (`src/preprocessing/observation_normalizer.py`)

- `normalize(self, rewards, dones=None, gammas=None)`: nếu `gammas` có giá trị cho agent thì dùng `R = γ_i · R + r`; nếu không thì dùng `self.gamma` (hành vi cũ).
- Trong `env.py`, khi `smdp_discount` bật (truyền qua env_config `reward_norm_smdp: true` cùng `cycle_reference`), tính `gammas = {ts: gamma ** (C_ts / C_ref)}` và truyền vào.
- Thêm test vào `tests/test_reward_normalization.py`: `gammas=None` phải cho kết quả trùng hành vi cũ.

### 6.5 Khởi tạo thời gian xanh từ chương trình gốc (tùy chọn, khuyến nghị cho train mới)

- Tách logic "kẹp vào [min, max] rồi cân về đúng tổng từng giây" đang lặp lại ở `_get_green_time_from_ratio` và `_apply_discrete_adjustment` thành một helper `_rebalance_to_total(int_greens, total, min_g, max_g) -> np.ndarray`. Hai hàm cũ gọi lại helper này và **kết quả phải không đổi**; viết test so sánh với bản cũ trên các input ngẫu nhiên.
- `init_green="native_scaled"`: trong `_init_equal_green_times` (hoặc một hàm mới), lấy `native_greens` scale tỉ lệ về `total_green_time`, làm tròn, rồi gọi `_rebalance_to_total`.
- Lý do: đèn thật luôn bắt đầu từ kế hoạch hiện hành của nó, không bắt đầu từ chia đều.

---

## 7. Giai đoạn 3 (P2, tùy chọn): Chuẩn hóa theo nhóm chu kỳ

Chỉ làm khi log của P1 cho thấy advantage hoặc giá trị V lệch rõ giữa các nhóm chu kỳ.

### 7.1 Chuẩn hóa advantage theo nhóm (`group_adv_norm`)
Trong `loss()`: với mỗi giá trị `g` trong `train_batch["cycle_group"]`, nếu nhóm có ít nhất 8 mẫu thì chuẩn hóa advantage riêng trong nhóm (mean = 0, std = 1); nhóm nhỏ hơn dùng thống kê toàn minibatch. Tắt cờ thì code phải giữ nguyên như hiện tại.

### 7.2 Chuẩn hóa reward theo nhóm (`group_reward_norm`)
`ReturnNormalizer` giữ một `RunningMeanStd` riêng cho từng nhóm (`rms_by_group`). Env truyền `groups={ts: bucket(C_ts)}` vào `normalize`. `get_state` / `set_state` phải tương thích ngược: state cũ chỉ có `"rms"` thì nạp vào nhóm mặc định.

### 7.3 (Không làm trong đợt này) Critic có thêm thông tin chu kỳ
Ghi chú thiết kế, chỉ để tham khảo: có thể đưa C_i vào **riêng nhánh value**. Nhánh này không có trong ONNX, nên không đổi state của actor. Việc này đòi hỏi thêm khóa vào obs dict và phải cắt khóa đó ra khi export, nên tạm hoãn.

---

## 8. Giai đoạn 4: Export và tài liệu

### 8.1 `scripts/export_mgmq_policy.py`, hàm `_write_policy_meta`
Đọc `training_config["env_config"]` và thêm vào `meta`:

```json
"cycle_contract": {
  "decision_time": "end_of_each_intersection_own_cycle",
  "cycle_fixed_per_intersection": true,
  "aggregation_window": "own_cycle",
  "sampling_interval_s": 10,
  "neighbor_features": "same_window_as_deciding_intersection",
  "green_time_norm": 90,
  "trained_cycle_mode": "random",
  "trained_cycle_range_s": [60, 150],
  "cycle_reference_s": 120,
  "discrete_deltas_s": [-15, -10, -5, 0, 5, 10, 15],
  "delta_rebalance": "sum_to_zero_then_clip_and_rebalance",
  "compat_legacy": false
}
```

Thêm một test nhỏ: `policy_meta.json` có `cycle_contract` khi training config mới, và **không** lỗi khi training config cũ (không có khóa này thì ghi `compat_legacy: true`).

### 8.2 Tài liệu
- `docs/MGMQ_Algorithm_Documentation.md` §5: cập nhật mô tả cửa sổ tổng hợp (toàn bộ chu kỳ của nút, lấy mẫu mỗi 10s).
- Thêm `docs/Heterogeneous_Cycles.md` gồm: cấu hình, cơ chế bất đồng bộ, discount SMDP, trọng số loss, và **hợp đồng runtime** cho dịch vụ chạy đèn thật:
  1. Gọi inference cho từng nút **ở cuối chu kỳ của chính nút đó**, sớm hơn thời điểm bắt đầu chu kỳ mới một khoảng nhỏ hơn thời gian transition cuối chu kỳ, để kế hoạch có sẵn cho đồng hồ đếm lùi.
  2. Tổng hợp feature detector trên chu kỳ vừa qua của nút; feature lân cận lấy trên **cùng cửa sổ thời gian**.
  3. Tỷ lệ xanh = green / `green_time_norm` (lấy từ `policy_meta.json`).
  4. Áp delta lên kế hoạch hiện hành của nút, cân về tổng 0, kẹp [min_green, max_green] của nút. Chu kỳ của nút không đổi.
  5. Chu kỳ thật nằm ngoài `trained_cycle_range_s` thì cảnh báo; tùy chính sách vận hành mà vẫn chạy hoặc quay về fixed‑time.

---

## 9. Lỗi phát hiện thêm (sửa kèm, nằm sau `compat_legacy`)

**A. Cửa sổ tổng hợp lệch tài liệu.** Đã mô tả ở 5.3b: code chỉ lấy 5 mẫu cuối (khoảng 50s), trong khi tài liệu ghi là toàn bộ chu kỳ. Sửa ở chế độ mới, giữ nguyên ở chế độ legacy.

**B. Thứ tự hướng của nút lân cận có thể lệch với thứ tự feature.** Trong `NeighborTemporalObservationFunction.__call__`, `neighbor_features` và `neighbor_mask` được dựng theo `sorted(neighbor_ids)`, nhưng `_get_neighbor_directions()` lấy hướng qua `NeighborProvider.get_neighbor_directions()`, hàm này duyệt theo thứ tự **chưa sort** của `adjacency_map`. Nếu danh sách lân cận trong `intersection_config.json` không có sẵn thứ tự sort, hướng sẽ gán nhầm sang nút lân cận khác.
- Sửa: dựng **một** danh sách có thứ tự duy nhất và lấy hướng từ `direction_map[ts_id][nid]` theo đúng danh sách đó.
- Kèm test: adjacency không sort thì hướng vẫn khớp với nút.
- Giữ hành vi cũ khi `compat_legacy=True`. Đã kiểm tra `network/leductho/intersection_config.json`: danh sách lân cận ở đó tình cờ đã đúng thứ tự sort, nên **model leductho hiện tại không bị lỗi này**. Các mạng lớn hơn (grid4x4, PhuQuoc, zurich…) cần kiểm tra lại.

**C. Baseline fixed‑time tính reward giữa chu kỳ.** Đã mô tả ở 5.5c.

---

## 10. Kế hoạch thực nghiệm (người dùng tự chạy sau khi code xong; Claude Code chỉ cần đảm bảo các cấu hình chạy được)

| Cấu hình | Mô tả |
|---|---|
| A | Model hiện tại (chỉ train ở 150s), eval với `compat_legacy=True` |
| B | Train `cycle.mode: random`, P1 tắt (`smdp_discount`, `time_weighted_loss` = false) |
| C | Train `cycle.mode: random`, P1 bật |
| FT | Fixed‑time `scaled_native` ở cùng các chu kỳ |

Bộ chu kỳ dùng để eval:
- đồng nhất {60 (nếu khả thi), 90, 120, 150};
- 3 tổ hợp lẫn lộn, ví dụ {90, 120, 145};
- chu kỳ gốc (`native`).

Chạy ít nhất 3 seed. Các chỉ số: thời gian chờ trung bình, hàng chờ, throughput, `raw_reward_time_weighted`.

Tiêu chí: C kém A không quá vài phần trăm ở mọi nút cùng 150s, và tốt hơn A ở các cấu hình còn lại.

---

## 11. Checklist hoàn thành (Claude Code báo cáo theo danh sách này)

- [ ] 5.1 Schema cấu hình và loader, kèm kiểm tra cấu hình; YAML cũ vẫn chạy (`compat_legacy` tự bật).
- [ ] 5.2 `CycleScheduler` và test.
- [ ] 5.3 `TrafficSignal`: bộ đệm theo thời gian, cửa sổ chu kỳ, `green_time_norm`, `compute_features_snapshot`, `sampling_interval_s`.
- [ ] 5.4 Đồng bộ feature lân cận, sửa thứ tự hướng (lỗi B).
- [ ] 5.5 Simulator: chu kỳ từng nút, cuối episode, info `cycle_time`, `fixed_plan`.
- [ ] 5.6 Env, `register_sumo_env` (worker_index), seed scheduler.
- [ ] 5.7 Tính batch theo số quyết định kỳ vọng, truyền cấu hình, CLI `--num-seconds`.
- [ ] 5.8 Eval, baseline, metric `raw_reward_time_weighted`.
- [ ] 5.9 Test 1–4 pass; test 5–7 pass hoặc ghi rõ lý do chưa chạy.
- [ ] 6.2 `postprocess_trajectory` (discount SMDP); test trùng với bản gốc khi tắt cờ; hai cột mới có trong `train_batch`.
- [ ] 6.3 Loss có trọng số theo thời gian, kèm log.
- [ ] 6.4 `ReturnNormalizer` với γ của từng agent; tương thích ngược.
- [ ] 6.5 (tùy chọn) Helper `_rebalance_to_total` (kết quả không đổi) và `init_green: native_scaled`.
- [ ] 7.x (tùy chọn) Chuẩn hóa theo nhóm.
- [ ] 8 `cycle_contract` trong `policy_meta.json`, cập nhật tài liệu.
- [ ] Không vi phạm mục 2 (Bất biến): xác nhận shape của obs space và action space không đổi, `rewards.py` không đổi công thức, input/output ONNX không đổi.
- [ ] Báo cáo cuối: danh sách file đã sửa, những chỗ code thực tế khác với mô tả ở đây, test nào chưa chạy được và lý do.
