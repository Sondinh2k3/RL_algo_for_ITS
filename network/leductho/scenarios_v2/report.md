# Scenario set v2 — `leductho`

Generated 2026-12-01T21:50:23 by `scripts/build_scenarios.py` (Eclipse SUMO sumo 1.26.0).

## Capacity

- **D_cap = 4838 veh/h** — highest flat / balanced demand that fixed-time at the native cycles sustains (insertion ≥ 0.97, slope of vehicles in the network over the last 30 min ≤ 0.02 × mean per minute; mean of seeds [0, 1]).
- D0 = 4200 veh/h (28 source lanes × 300 × 0.5); bracket 4838–4872 after 3 refinement round(s).
- Real demand D_base = 4703 veh/h → **base_ratio = 0.972** (the real demand is already close to capacity)
- Monotonicity: D_cap/2 sustainable = True, 2·D_cap fails = True; failing below D_cap (noise near the threshold): [4804.8]
- Regime delay thresholds (fixed-time mean time loss): free/moderate 88.0s (ρ=0.55), moderate/heavy 141.0s (ρ=0.85); delay_ref(ρ=0.5) = 82.2s

| ρ | D (veh/h) | insertion | slope /min | delay (s) | teleports | sustainable |
|---:|---:|---:|---:|---:|---:|:---:|
| 0.300 | 1452 | 1.000 | -0.0016 | 73.7 | 2 | ✓ |
| 0.500 | 2419 | 1.000 | +0.0003 | 82.2 | 3 | ✓ |
| 0.550 | 2661 | 1.000 | -0.0013 | 88.0 | 6 | ✓ |
| 0.850 | 4113 | 0.981 | +0.0039 | 141.0 | 10 | ✓ |
| 0.868 | 4200 | 0.984 | +0.0038 | 160.1 | 10 | ✓ |
| 0.903 | 4368 | 0.988 | +0.0109 | 175.6 | 12 | ✓ |
| 0.938 | 4536 | 0.978 | +0.0074 | 178.3 | 12 | ✓ |
| 0.972 | 4704 | 0.976 | +0.0023 | 177.1 | 11 | ✓ |
| 0.979 | 4738 | 0.972 | +0.0101 | 189.7 | 16 | ✓ |
| 0.986 | 4771 | 0.978 | +0.0094 | 180.7 | 12 | ✓ |
| 0.993 | 4805 | 0.969 | +0.0111 | 187.4 | 10 | ✗ |
| 1.000 | 4838 | 0.971 | +0.0145 | 194.8 | 15 | ✓ |
| 1.007 | 4872 | 0.950 | +0.0108 | 194.1 | 24 | ✗ |
| 1.042 | 5040 | 0.964 | +0.0139 | 190.8 | 15 | ✗ |
| 1.215 | 5880 | 0.904 | +0.0174 | 242.7 | 105 | ✗ |
| 1.389 | 6720 | 0.850 | +0.0127 | 290.5 | 108 | ✗ |
| 1.562 | 7560 | 0.814 | +0.0064 | 337.2 | 101 | ✗ |
| 1.736 | 8400 | 0.774 | +0.0062 | 341.5 | 142 | ✗ |
| 2.000 | 9677 | 0.707 | +0.0028 | 331.6 | 199 | ✗ |

## SUMO settings

- `--step-length 1 --lateral-resolution 0.5 --ignore-route-errors --tls.actuated.jam-threshold 30 --device.rerouting.adaptation-steps 18 --device.rerouting.adaptation-interval 10` + `--time-to-teleport 300`
- internal links: **on**. Results obtained with a different setting are not directly comparable.
- warm-up: validation / eval 300 s; routes cover 4500 s (horizon 3600 s + training warm-up ≤ 900 s)

## Scenarios per split × regime

Intended (sampled ρ range):

| split | free | moderate | heavy | oversat | extreme | free_low | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 34 | 140 | 68 | 32 | 0 | 0 | 274 |
| val | 9 | 15 | 6 | 6 | 0 | 0 | 36 |
| test | 23 | 17 | 12 | 12 | 0 | 0 | 64 |
| ood | 0 | 0 | 0 | 0 | 8 | 8 | 16 |

Actual (fixed-time measurement, status ok only):

| split | free | moderate | heavy | oversat | total |
|---|---:|---:|---:|---:|---:|
| train | 47 | 41 | 74 | 112 | 274 |
| val | 9 | 5 | 10 | 12 | 36 |
| test | 12 | 12 | 19 | 21 | 64 |
| ood | 8 | 0 | 1 | 7 | 16 |

Intended → actual:

| intended \ actual | free | moderate | heavy | oversat |
|---|---:|---:|---:|---:|
| free | 41 | 10 | 12 | 3 |
| moderate | 27 | 47 | 53 | 45 |
| heavy | 0 | 1 | 28 | 57 |
| oversat | 0 | 0 | 10 | 40 |
| extreme | 0 | 0 | 1 | 7 |
| free_low | 8 | 0 | 0 | 0 |

Real demand `real_base`: status ok, regime_actual **oversat**, ρ = 0.9720155423280424, included in val, test

## Broken scenarios (0)

None.

## Fixed-time metrics by regime (status ok)

| regime | n | ρ (mean) | insertion | delay (s) | growth_end | teleports | detector saturation | ft rtw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| free | 76 | 0.35 | 1.000 | 77.2 | -0.001 | 2.2 | 0.000 | 0.8213 |
| moderate | 58 | 0.59 | 0.998 | 104.7 | +0.005 | 5.4 | 0.003 | 0.7429 |
| heavy | 104 | 0.77 | 0.964 | 209.3 | -0.000 | 21.0 | 0.017 | 0.5606 |
| oversat | 152 | 0.96 | 0.866 | 221.5 | +0.033 | 51.4 | 0.024 | 0.4500 |

## Detector coverage

40 controlled incoming lanes: 0 without E2, 40 with E2 shorter than min(lane, 100 m); mean coverage 0.279. When the queue is longer than the detector the measurement saturates and the agent cannot tell a moderate from a severe jam (see the saturation by regime above). The pipeline does not change detectors.

<details><summary>warnings</summary>

- cluster10123839429_1312668863_1312668913_1720251781_#8more 1388028724#0_0: E2 61 m < min(lane 471 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 1388028724#0_1: E2 60 m < min(lane 471 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 1388028724#0_2: E2 60 m < min(lane 471 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 408822902#0.340_0: E2 80 m < min(lane 431 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 408822902#0.340_1: E2 80 m < min(lane 431 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 408822902#0.340_2: E2 80 m < min(lane 431 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 408822902#0.340_3: E2 80 m < min(lane 431 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709290676#0_0: E2 64 m < min(lane 314 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709290676#0_1: E2 62 m < min(lane 314 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709290676#0_2: E2 61 m < min(lane 314 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709295448#0_0: E2 67 m < min(lane 421 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709295448#0_1: E2 65 m < min(lane 421 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709295448#0_2: E2 65 m < min(lane 421 m, 100 m)
- cluster10123839429_1312668863_1312668913_1720251781_#8more 709295448#0_3: E2 63 m < min(lane 421 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725397#0_0: E2 72 m < min(lane 562 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725397#0_1: E2 71 m < min(lane 562 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725397#0_2: E2 71 m < min(lane 562 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more E0.259_0: E2 81 m < min(lane 392 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more E0.259_1: E2 80 m < min(lane 392 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more E0.259_2: E2 81 m < min(lane 392 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more E0.259_3: E2 80 m < min(lane 392 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 116433544#3_0: E2 79 m < min(lane 190 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 116433544#3_1: E2 75 m < min(lane 190 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 116433544#3_2: E2 76 m < min(lane 190 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725388#0_0: E2 90 m < min(lane 383 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725388#0_1: E2 87 m < min(lane 383 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725388#0_2: E2 85 m < min(lane 383 m, 100 m)
- cluster10222796214_cluster10222796210_10222796211_10222796215_10222808620_#5more 1117725388#0_3: E2 85 m < min(lane 383 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633678#0_0: E2 70 m < min(lane 105 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633678#0_1: E2 68 m < min(lane 105 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633678#0_2: E2 68 m < min(lane 105 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633682#0_0: E2 75 m < min(lane 162 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633682#0_1: E2 76 m < min(lane 162 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633682#0_2: E2 75 m < min(lane 162 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633679#0_0: E2 80 m < min(lane 387 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633679#0_1: E2 79 m < min(lane 387 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more 708633679#0_2: E2 78 m < min(lane 387 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more E4_0: E2 74 m < min(lane 142 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more E4_1: E2 72 m < min(lane 142 m, 100 m)
- cluster1312668928_1312668940_1720251725_1720251748_#8more E4_2: E2 72 m < min(lane 142 m, 100 m)

</details>

## Network analysis

- 3 signals; major axis: pca (71.7°, eigenvalue ratio 490.582)
- 8 sources (major 6, minor 2), 8 destinations; vehicle mix from vTypeDistribution 'td_0' of leductho.rou.xml

## Build

| stage | seconds |
|---|---:|
| analyze | 0 |
| calibrate | 0 |
| generate+validate | 4876 |

390 scenario files, 426.4 MB.
