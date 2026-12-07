# Chạy mô phỏng với AI / Max-Pressure / Fixed-time

Script: `scripts/run_inference.py`. Chọn thuật toán bằng `--controller`. Có thể truyền nhiều thuật toán, cách nhau bằng dấu phẩy, để chạy trên **cùng** kịch bản, seed, warm-up và chu kỳ.

| `--controller` | Thuật toán | Ghi chú |
|---|---|---|
| `ai` | MGMQ-PPO đã huấn luyện | cần `--checkpoint`; hành động deterministic |
| `mp` / `max_pressure` | Max-pressure theo chu kỳ | không cần huấn luyện |
| `ft` / `fixed_time` | Chương trình đèn gốc trong `.net.xml` | |

## Ví dụ

```bash
source env.sh
CK=results_mgmq/<thí nghiệm>/MGMQPPO_.../checkpoint_00000N

# Xem MP chạy trên sumo-gui với nhu cầu gốc của mạng
python scripts/run_inference.py --controller mp --gui

# So sánh nhanh 3 thuật toán, 3 episode trên nhu cầu gốc
python scripts/run_inference.py --controller ai,mp,ft --checkpoint $CK --episodes 3 \
    --output eval_results/base_3ctrl.json

# Đánh giá đầy đủ trên tập test (độc lập với train/val), 3 seed
python scripts/run_inference.py --controller ai,mp,ft --checkpoint $CK \
    --scenario-split test --sumo-seeds 42,43,44 --cycle-grid native \
    --out-prefix eval_results/test
# → eval_results/test_{ai,max_pressure,fixed_time}.csv
#   eval_results/test_ai_vs_fixed_time.md, eval_results/test_max_pressure_vs_fixed_time.md
```

Chế độ grid (`--scenario-split` / `--scenario-ids`) dùng chung các tuỳ chọn với `eval_mgmq_ppo.py`, nên CSV ra cùng định dạng và đưa thẳng vào `scripts/compare_evals.py` được. Ví dụ so sánh AI với MP:
`python scripts/compare_evals.py --ai eval_results/test_ai.csv --baseline eval_results/test_max_pressure.csv`.

## Max-pressure

Cài đặt ở `src/controllers/max_pressure.py`, port từ `src/mp/controller.py` của github.com/Toan1610/RL_For_ITS.

- **Cùng chế độ điều khiển với AI:** giữ nguyên chu kỳ C_i và các pha chuyển tiếp. Đầu mỗi chu kỳ, MP chia tổng thời gian xanh cho các pha theo tỷ lệ áp lực, kẹp trong [min_green, max_green].
- **Áp lực của pha k:** `P_k = Σ_{(l→m) xanh trong k} s · r(l→m) · (x_l − x_m)`.
  - `x` là occupancy (hoặc hàng chờ) của E2, lấy trung bình trên cửa sổ chu kỳ vừa qua.
  - `r` là tỷ lệ số làn của movement, dùng làm proxy cho tỷ lệ rẽ.
- **Cấu trúc tự sinh** từ chương trình đèn và `.net.xml`: pha, movement, detector vào, detector hạ lưu. Vì vậy chạy được với mọi kiểu nút mà không phải khai báo tay.

Tham số đặt trong khối `inference.max_pressure` của `src/config/model_config.yml`, hoặc ghi đè bằng `--mp-*`:

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `cycling` | `linear` \| `exponential` | g ∝ P, hoặc g ∝ exp(P / mean P) |
| `measure` | `occupancy` \| `queue` | đại lượng E2 dùng làm `x` |
| `downstream` | `detectors` (mặc định) | E2 của nút đèn kế tiếp, tức chỉ dùng camera đặt ở các nút; triển khai thực tế được |
| | `sumo` | đọc trạng thái đoạn đường sau lối ra trực tiếp từ SUMO; lý tưởng, MP có nhiều thông tin hơn AI |
| | `none` | bỏ thành phần hạ lưu |
| `max_delta_green` | `null` hoặc số giây | giới hạn mức thay đổi thời gian xanh mỗi chu kỳ (làm mượt) |

Thêm `--mp-debug` để in cấu trúc từng nút và áp lực / thời gian xanh ở mỗi lần quyết định.

## Lưu ý khi so sánh

- **Chỉ số nên dùng:** travel time, time loss, waiting, throughput (lấy từ thống kê SUMO). Cột `rtw` tính trên reward của agent nên chỉ để tham khảo.
- **Trên leductho với `downstream: detectors`:** phần lớn lối ra dẫn ra khỏi mạng, nên `x_m = 0`. Khi đó MP gần như chia thời gian xanh theo tỷ lệ hàng chờ phía vào.
- **Warm-up kết thúc đúng ranh giới chu kỳ.** `SumoSimulator._align_programs_to_warmup` dịch offset chương trình gốc để tại t_w mọi nút vừa hết pha đỏ toàn phần. Nhờ vậy lần quyết định đầu của AI/MP không cắt ngang pha xanh hay bỏ qua đèn vàng, và cả 3 thuật toán bắt đầu từ cùng một trạng thái.
- Một lần chạy fixed-time rất nhạy với offset giữa các nút. Hãy so sánh trên nhiều seed và nhiều kịch bản, đừng dựa vào một episode.
