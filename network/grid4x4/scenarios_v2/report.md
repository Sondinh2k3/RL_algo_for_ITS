# Scenario set v2 — `grid4x4`

Generated 2026-12-01T23:37:31 by `scripts/build_scenarios.py` (Eclipse SUMO sumo 1.26.0).

## Capacity

- **D_cap = 8888 veh/h** — highest flat / balanced demand that fixed-time at the native cycles sustains (insertion ≥ 0.97, slope of vehicles in the network over the last 30 min ≤ 0.02 × mean per minute; mean of seeds [0, 1]).
- D0 = 7200 veh/h (48 source lanes × 300 × 0.5); bracket 8888–9000 after 3 refinement round(s).
- Monotonicity: D_cap/2 sustainable = True, 2·D_cap fails = True
- Regime delay thresholds (fixed-time mean time loss): free/moderate 116.6s (ρ=0.55), moderate/heavy 203.3s (ρ=0.85); delay_ref(ρ=0.5) = 122.6s

| ρ | D (veh/h) | insertion | slope /min | delay (s) | teleports | sustainable |
|---:|---:|---:|---:|---:|---:|:---:|
| 0.300 | 2666 | 1.000 | +0.0023 | 99.6 | 10 | ✓ |
| 0.500 | 4444 | 1.000 | -0.0021 | 122.6 | 21 | ✓ |
| 0.550 | 4888 | 1.000 | -0.0016 | 116.6 | 16 | ✓ |
| 0.810 | 7200 | 1.000 | +0.0047 | 175.7 | 40 | ✓ |
| 0.850 | 7554 | 0.997 | +0.0056 | 203.3 | 46 | ✓ |
| 0.861 | 7650 | 0.997 | +0.0047 | 171.6 | 32 | ✓ |
| 0.911 | 8100 | 0.983 | +0.0132 | 221.9 | 78 | ✓ |
| 0.962 | 8550 | 0.982 | +0.0062 | 217.6 | 56 | ✓ |
| 0.975 | 8662 | 0.972 | +0.0096 | 219.7 | 78 | ✓ |
| 0.987 | 8775 | 0.984 | +0.0048 | 233.5 | 54 | ✓ |
| 1.000 | 8888 | 0.970 | +0.0047 | 231.9 | 71 | ✓ |
| 1.013 | 9000 | 0.967 | +0.0040 | 215.9 | 44 | ✗ |
| 1.215 | 10800 | 0.934 | +0.0031 | 304.3 | 82 | ✗ |
| 1.418 | 12600 | 0.897 | +0.0038 | 308.8 | 166 | ✗ |
| 1.620 | 14400 | 0.857 | +0.0101 | 366.9 | 236 | ✗ |
| 2.000 | 17775 | 0.779 | +0.0071 | 392.5 | 284 | ✗ |

## SUMO settings

- `--step-length 1 --lateral-resolution 0.5 --ignore-route-errors --tls.actuated.jam-threshold 30 --device.rerouting.adaptation-steps 18 --device.rerouting.adaptation-interval 10` + `--time-to-teleport 300`
- internal links: **on**. Results obtained with a different setting are not directly comparable.
- warm-up: validation / eval 300 s; routes cover 4500 s (horizon 3600 s + training warm-up ≤ 900 s)

## Scenarios per split × regime

Intended (sampled ρ range):

| split | free | moderate | heavy | oversat | extreme | free_low | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 38 | 107 | 56 | 32 | 0 | 0 | 233 |
| val | 10 | 8 | 6 | 10 | 0 | 0 | 34 |
| test | 20 | 15 | 12 | 12 | 0 | 0 | 59 |
| ood | 0 | 0 | 0 | 0 | 8 | 8 | 16 |

Actual (fixed-time measurement, status ok only):

| split | free | moderate | heavy | oversat | total |
|---|---:|---:|---:|---:|---:|
| train | 38 | 44 | 81 | 70 | 233 |
| val | 7 | 7 | 14 | 6 | 34 |
| test | 13 | 12 | 17 | 17 | 59 |
| ood | 6 | 1 | 3 | 6 | 16 |

Intended → actual:

| intended \ actual | free | moderate | heavy | oversat |
|---|---:|---:|---:|---:|
| free | 45 | 12 | 10 | 1 |
| moderate | 12 | 49 | 44 | 25 |
| heavy | 0 | 2 | 40 | 32 |
| oversat | 1 | 0 | 18 | 35 |
| extreme | 0 | 0 | 2 | 6 |
| free_low | 6 | 1 | 1 | 0 |

## Broken scenarios (0)

None.

## Fixed-time metrics by regime (status ok)

| regime | n | ρ (mean) | insertion | delay (s) | growth_end | teleports | detector saturation | ft rtw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| free | 64 | 0.33 | 1.000 | 103.5 | +0.000 | 6.5 | 0.000 | 0.7457 |
| moderate | 64 | 0.65 | 0.999 | 148.7 | +0.004 | 24.8 | 0.001 | 0.7760 |
| heavy | 115 | 0.86 | 0.960 | 268.1 | +0.001 | 83.3 | 0.003 | 0.7505 |
| oversat | 99 | 1.03 | 0.923 | 252.3 | +0.031 | 103.2 | 0.003 | 0.7549 |

## Detector coverage

390 controlled incoming lanes: 198 without E2, 192 with E2 shorter than min(lane, 100 m); mean coverage 0.107. When the queue is longer than the detector the measurement saturates and the agent cannot tell a moderate from a severe jam (see the saturation by regime above). The pipeline does not change detectors.

<details><summary>warnings</summary>

- A0 A1A0_0: E2 60 m < min(lane 273 m, 100 m)
- A0 A1A0_1: E2 60 m < min(lane 273 m, 100 m)
- A0 A1A0_2: E2 60 m < min(lane 273 m, 100 m)
- A0 B0A0_0: E2 60 m < min(lane 273 m, 100 m)
- A0 B0A0_1: E2 60 m < min(lane 273 m, 100 m)
- A0 B0A0_2: E2 60 m < min(lane 273 m, 100 m)
- A0 bottom0A0_0: E2 60 m < min(lane 285 m, 100 m)
- A0 bottom0A0_1: E2 60 m < min(lane 285 m, 100 m)
- A0 bottom0A0_2: E2 60 m < min(lane 285 m, 100 m)
- A0 left0A0_0: E2 60 m < min(lane 286 m, 100 m)
- A0 left0A0_1: E2 60 m < min(lane 286 m, 100 m)
- A0 left0A0_2: E2 60 m < min(lane 286 m, 100 m)
- A1 A2A1_0: E2 60 m < min(lane 273 m, 100 m)
- A1 A2A1_1: E2 60 m < min(lane 273 m, 100 m)
- A1 A2A1_2: E2 60 m < min(lane 273 m, 100 m)
- A1 B1A1_0: E2 60 m < min(lane 273 m, 100 m)
- A1 B1A1_1: E2 60 m < min(lane 273 m, 100 m)
- A1 B1A1_2: E2 60 m < min(lane 273 m, 100 m)
- A1 A0A1_0: E2 60 m < min(lane 273 m, 100 m)
- A1 A0A1_1: E2 60 m < min(lane 273 m, 100 m)
- A1 A0A1_2: E2 60 m < min(lane 273 m, 100 m)
- A1 left1A1_0: E2 60 m < min(lane 286 m, 100 m)
- A1 left1A1_1: E2 60 m < min(lane 286 m, 100 m)
- A1 left1A1_2: E2 60 m < min(lane 286 m, 100 m)
- A2 A3A2_0: E2 60 m < min(lane 273 m, 100 m)
- A2 A3A2_1: E2 60 m < min(lane 273 m, 100 m)
- A2 A3A2_2: E2 60 m < min(lane 273 m, 100 m)
- A2 B2A2_0: E2 60 m < min(lane 273 m, 100 m)
- A2 B2A2_1: E2 60 m < min(lane 273 m, 100 m)
- A2 B2A2_2: E2 60 m < min(lane 273 m, 100 m)
- A2 A1A2_0: E2 60 m < min(lane 273 m, 100 m)
- A2 A1A2_1: E2 60 m < min(lane 273 m, 100 m)
- A2 A1A2_2: E2 60 m < min(lane 273 m, 100 m)
- A2 left2A2_0: E2 60 m < min(lane 286 m, 100 m)
- A2 left2A2_1: E2 60 m < min(lane 286 m, 100 m)
- A2 left2A2_2: E2 60 m < min(lane 286 m, 100 m)
- A3 top0A3_0: E2 60 m < min(lane 283 m, 100 m)
- A3 top0A3_1: E2 60 m < min(lane 283 m, 100 m)
- A3 top0A3_2: E2 60 m < min(lane 283 m, 100 m)
- A3 B3A3_0: E2 60 m < min(lane 273 m, 100 m)
- A3 B3A3_1: E2 60 m < min(lane 273 m, 100 m)
- A3 B3A3_2: E2 60 m < min(lane 273 m, 100 m)
- A3 A2A3_0: E2 60 m < min(lane 273 m, 100 m)
- A3 A2A3_1: E2 60 m < min(lane 273 m, 100 m)
- A3 A2A3_2: E2 60 m < min(lane 273 m, 100 m)
- A3 left3A3_0: E2 60 m < min(lane 286 m, 100 m)
- A3 left3A3_1: E2 60 m < min(lane 286 m, 100 m)
- A3 left3A3_2: E2 60 m < min(lane 286 m, 100 m)
- B0 B1B0_0: E2 60 m < min(lane 273 m, 100 m)
- B0 B1B0_1: E2 60 m < min(lane 273 m, 100 m)
- B0 B1B0_2: E2 60 m < min(lane 273 m, 100 m)
- B0 C0B0_0: E2 60 m < min(lane 273 m, 100 m)
- B0 C0B0_1: E2 60 m < min(lane 273 m, 100 m)
- B0 C0B0_2: E2 60 m < min(lane 273 m, 100 m)
- B0 bottom1B0_0: E2 60 m < min(lane 286 m, 100 m)
- B0 bottom1B0_1: E2 60 m < min(lane 286 m, 100 m)
- B0 bottom1B0_2: E2 60 m < min(lane 286 m, 100 m)
- B0 A0B0_0: E2 60 m < min(lane 273 m, 100 m)
- B0 A0B0_1: E2 60 m < min(lane 273 m, 100 m)
- B0 A0B0_2: E2 60 m < min(lane 273 m, 100 m)
- B1 B2B1_0: E2 60 m < min(lane 273 m, 100 m)
- B1 B2B1_1: E2 60 m < min(lane 273 m, 100 m)
- B1 B2B1_2: E2 60 m < min(lane 273 m, 100 m)
- B1 C1B1_0: E2 60 m < min(lane 273 m, 100 m)
- B1 C1B1_1: E2 60 m < min(lane 273 m, 100 m)
- B1 C1B1_2: E2 60 m < min(lane 273 m, 100 m)
- B1 B0B1_0: E2 60 m < min(lane 273 m, 100 m)
- B1 B0B1_1: E2 60 m < min(lane 273 m, 100 m)
- B1 B0B1_2: E2 60 m < min(lane 273 m, 100 m)
- B1 A1B1_0: E2 60 m < min(lane 273 m, 100 m)
- B1 A1B1_1: E2 60 m < min(lane 273 m, 100 m)
- B1 A1B1_2: E2 60 m < min(lane 273 m, 100 m)
- B2 B3B2_0: E2 60 m < min(lane 273 m, 100 m)
- B2 B3B2_1: E2 60 m < min(lane 273 m, 100 m)
- B2 B3B2_2: E2 60 m < min(lane 273 m, 100 m)
- B2 C2B2_0: E2 60 m < min(lane 273 m, 100 m)
- B2 C2B2_1: E2 60 m < min(lane 273 m, 100 m)
- B2 C2B2_2: E2 60 m < min(lane 273 m, 100 m)
- B2 B1B2_0: E2 60 m < min(lane 273 m, 100 m)
- B2 B1B2_1: E2 60 m < min(lane 273 m, 100 m)
- B2 B1B2_2: E2 60 m < min(lane 273 m, 100 m)
- B2 A2B2_0: E2 60 m < min(lane 273 m, 100 m)
- B2 A2B2_1: E2 60 m < min(lane 273 m, 100 m)
- B2 A2B2_2: E2 60 m < min(lane 273 m, 100 m)
- B3 top1B3_0: E2 60 m < min(lane 286 m, 100 m)
- B3 top1B3_1: E2 60 m < min(lane 286 m, 100 m)
- B3 top1B3_2: E2 60 m < min(lane 286 m, 100 m)
- B3 C3B3_0: E2 60 m < min(lane 273 m, 100 m)
- B3 C3B3_1: E2 60 m < min(lane 273 m, 100 m)
- B3 C3B3_2: E2 60 m < min(lane 273 m, 100 m)
- B3 B2B3_0: E2 60 m < min(lane 273 m, 100 m)
- B3 B2B3_1: E2 60 m < min(lane 273 m, 100 m)
- B3 B2B3_2: E2 60 m < min(lane 273 m, 100 m)
- B3 A3B3_0: E2 60 m < min(lane 273 m, 100 m)
- B3 A3B3_1: E2 60 m < min(lane 273 m, 100 m)
- B3 A3B3_2: E2 60 m < min(lane 273 m, 100 m)
- C0 C1C0_0: E2 60 m < min(lane 273 m, 100 m)
- C0 C1C0_1: E2 60 m < min(lane 273 m, 100 m)
- C0 C1C0_2: E2 60 m < min(lane 273 m, 100 m)
- C0 D0C0_0: E2 60 m < min(lane 273 m, 100 m)
- C0 D0C0_1: E2 60 m < min(lane 273 m, 100 m)
- C0 D0C0_2: E2 60 m < min(lane 273 m, 100 m)
- C0 bottom2C0_0: E2 60 m < min(lane 286 m, 100 m)
- C0 bottom2C0_1: E2 60 m < min(lane 286 m, 100 m)
- C0 bottom2C0_2: E2 60 m < min(lane 286 m, 100 m)
- C0 B0C0_0: E2 60 m < min(lane 273 m, 100 m)
- C0 B0C0_1: E2 60 m < min(lane 273 m, 100 m)
- C0 B0C0_2: E2 60 m < min(lane 273 m, 100 m)
- C1 C2C1_0: E2 60 m < min(lane 273 m, 100 m)
- C1 C2C1_1: E2 60 m < min(lane 273 m, 100 m)
- C1 C2C1_2: E2 60 m < min(lane 273 m, 100 m)
- C1 D1C1_0: E2 60 m < min(lane 273 m, 100 m)
- C1 D1C1_1: E2 60 m < min(lane 273 m, 100 m)
- C1 D1C1_2: E2 60 m < min(lane 273 m, 100 m)
- C1 C0C1_0: E2 60 m < min(lane 273 m, 100 m)
- C1 C0C1_1: E2 60 m < min(lane 273 m, 100 m)
- C1 C0C1_2: E2 60 m < min(lane 273 m, 100 m)
- C1 B1C1_0: E2 60 m < min(lane 273 m, 100 m)
- C1 B1C1_1: E2 60 m < min(lane 273 m, 100 m)
- C1 B1C1_2: E2 60 m < min(lane 273 m, 100 m)
- C2 C3C2_0: E2 60 m < min(lane 273 m, 100 m)
- C2 C3C2_1: E2 60 m < min(lane 273 m, 100 m)
- C2 C3C2_2: E2 60 m < min(lane 273 m, 100 m)
- C2 D2C2_0: E2 60 m < min(lane 273 m, 100 m)
- C2 D2C2_1: E2 60 m < min(lane 273 m, 100 m)
- C2 D2C2_2: E2 60 m < min(lane 273 m, 100 m)
- C2 C1C2_0: E2 60 m < min(lane 273 m, 100 m)
- C2 C1C2_1: E2 60 m < min(lane 273 m, 100 m)
- C2 C1C2_2: E2 60 m < min(lane 273 m, 100 m)
- C2 B2C2_0: E2 60 m < min(lane 273 m, 100 m)
- C2 B2C2_1: E2 60 m < min(lane 273 m, 100 m)
- C2 B2C2_2: E2 60 m < min(lane 273 m, 100 m)
- C3 top2C3_0: E2 60 m < min(lane 286 m, 100 m)
- C3 top2C3_1: E2 60 m < min(lane 286 m, 100 m)
- C3 top2C3_2: E2 60 m < min(lane 286 m, 100 m)
- C3 D3C3_0: E2 60 m < min(lane 273 m, 100 m)
- C3 D3C3_1: E2 60 m < min(lane 273 m, 100 m)
- C3 D3C3_2: E2 60 m < min(lane 273 m, 100 m)
- C3 C2C3_0: E2 60 m < min(lane 273 m, 100 m)
- C3 C2C3_1: E2 60 m < min(lane 273 m, 100 m)
- C3 C2C3_2: E2 60 m < min(lane 273 m, 100 m)
- C3 B3C3_0: E2 60 m < min(lane 273 m, 100 m)
- C3 B3C3_1: E2 60 m < min(lane 273 m, 100 m)
- C3 B3C3_2: E2 60 m < min(lane 273 m, 100 m)
- D0 D1D0_0: E2 60 m < min(lane 273 m, 100 m)
- D0 D1D0_1: E2 60 m < min(lane 273 m, 100 m)
- D0 D1D0_2: E2 60 m < min(lane 273 m, 100 m)
- D0 right0D0_0: E2 60 m < min(lane 286 m, 100 m)
- D0 right0D0_1: E2 60 m < min(lane 286 m, 100 m)
- D0 right0D0_2: E2 60 m < min(lane 286 m, 100 m)
- D0 bottom3D0_0: E2 60 m < min(lane 286 m, 100 m)
- D0 bottom3D0_1: E2 60 m < min(lane 286 m, 100 m)
- D0 bottom3D0_2: E2 60 m < min(lane 286 m, 100 m)
- D0 C0D0_0: E2 60 m < min(lane 273 m, 100 m)
- D0 C0D0_1: E2 60 m < min(lane 273 m, 100 m)
- D0 C0D0_2: E2 60 m < min(lane 273 m, 100 m)
- D1 D2D1_0: E2 60 m < min(lane 273 m, 100 m)
- D1 D2D1_1: E2 60 m < min(lane 273 m, 100 m)
- D1 D2D1_2: E2 60 m < min(lane 273 m, 100 m)
- D1 right1D1_0: E2 60 m < min(lane 286 m, 100 m)
- D1 right1D1_1: E2 60 m < min(lane 286 m, 100 m)
- D1 right1D1_2: E2 60 m < min(lane 286 m, 100 m)
- D1 D0D1_0: E2 60 m < min(lane 273 m, 100 m)
- D1 D0D1_1: E2 60 m < min(lane 273 m, 100 m)
- D1 D0D1_2: E2 60 m < min(lane 273 m, 100 m)
- D1 C1D1_0: E2 60 m < min(lane 273 m, 100 m)
- D1 C1D1_1: E2 60 m < min(lane 273 m, 100 m)
- D1 C1D1_2: E2 60 m < min(lane 273 m, 100 m)
- D2 D3D2_0: E2 60 m < min(lane 273 m, 100 m)
- D2 D3D2_1: E2 60 m < min(lane 273 m, 100 m)
- D2 D3D2_2: E2 60 m < min(lane 273 m, 100 m)
- D2 right2D2_0: E2 60 m < min(lane 286 m, 100 m)
- D2 right2D2_1: E2 60 m < min(lane 286 m, 100 m)
- D2 right2D2_2: E2 60 m < min(lane 286 m, 100 m)
- D2 D1D2_0: E2 60 m < min(lane 273 m, 100 m)
- D2 D1D2_1: E2 60 m < min(lane 273 m, 100 m)
- D2 D1D2_2: E2 60 m < min(lane 273 m, 100 m)
- D2 C2D2_0: E2 60 m < min(lane 273 m, 100 m)
- D2 C2D2_1: E2 60 m < min(lane 273 m, 100 m)
- D2 C2D2_2: E2 60 m < min(lane 273 m, 100 m)
- D3 top3D3_0: E2 60 m < min(lane 284 m, 100 m)
- D3 top3D3_1: E2 60 m < min(lane 284 m, 100 m)
- D3 top3D3_2: E2 60 m < min(lane 284 m, 100 m)
- D3 right3D3_0: E2 60 m < min(lane 284 m, 100 m)
- D3 right3D3_1: E2 60 m < min(lane 284 m, 100 m)
- D3 right3D3_2: E2 60 m < min(lane 284 m, 100 m)
- D3 D2D3_0: E2 60 m < min(lane 273 m, 100 m)
- D3 D2D3_1: E2 60 m < min(lane 273 m, 100 m)
- D3 D2D3_2: E2 60 m < min(lane 273 m, 100 m)
- D3 C3D3_0: E2 60 m < min(lane 273 m, 100 m)
- D3 C3D3_1: E2 60 m < min(lane 273 m, 100 m)
- D3 C3D3_2: E2 60 m < min(lane 273 m, 100 m)
- J12 -E16_0: no E2 detector
- J12 -E16_1: no E2 detector
- J12 -E16_2: no E2 detector
- J12 E15.181_0: no E2 detector
- J12 E15.181_1: no E2 detector
- J12 E15.181_2: no E2 detector
- J12 -E19_0: no E2 detector
- J12 -E19_1: no E2 detector
- J12 -E19_2: no E2 detector
- J12 -E18_0: no E2 detector
- J12 -E18_1: no E2 detector
- J12 -E18_2: no E2 detector
- J16 -E24_0: no E2 detector
- J16 -E24_1: no E2 detector
- J16 -E24_2: no E2 detector
- J16 E20_0: no E2 detector
- J16 E20_1: no E2 detector
- J16 E20_2: no E2 detector
- J16 -E21_0: no E2 detector
- J16 -E21_1: no E2 detector
- J16 -E21_2: no E2 detector
- J16 -E22_0: no E2 detector
- J16 -E22_1: no E2 detector
- J16 -E22_2: no E2 detector
- J24 E31_0: no E2 detector
- J24 E31_1: no E2 detector
- J24 E31_2: no E2 detector
- J24 -E34_0: no E2 detector
- J24 -E34_1: no E2 detector
- J24 -E34_2: no E2 detector
- J24 -E32_0: no E2 detector
- J24 -E32_1: no E2 detector
- J24 -E32_2: no E2 detector
- J24 -E33_0: no E2 detector
- J24 -E33_1: no E2 detector
- J24 -E33_2: no E2 detector
- J40 -E50_0: no E2 detector
- J40 -E50_1: no E2 detector
- J40 -E50_2: no E2 detector
- J40 -E52_0: no E2 detector
- J40 -E52_1: no E2 detector
- J40 -E52_2: no E2 detector
- J40 E47_0: no E2 detector
- J40 E47_1: no E2 detector
- J40 E47_2: no E2 detector
- J43 E52_0: no E2 detector
- J43 E52_1: no E2 detector
- J43 E52_2: no E2 detector
- J43 -E54_0: no E2 detector
- J43 -E54_1: no E2 detector
- J43 -E54_2: no E2 detector
- J43 -E55_0: no E2 detector
- J43 -E55_1: no E2 detector
- J43 -E55_2: no E2 detector
- J43 E53_0: no E2 detector
- J43 E53_1: no E2 detector
- J43 E53_2: no E2 detector
- J45 E55_0: no E2 detector
- J45 E55_1: no E2 detector
- J45 E55_2: no E2 detector
- J45 -E57_0: no E2 detector
- J45 -E57_1: no E2 detector
- J45 -E57_2: no E2 detector
- J45 -E60_0: no E2 detector
- J45 -E60_1: no E2 detector
- J45 -E60_2: no E2 detector
- J45 E56.635_0: no E2 detector
- J45 E56.635_1: no E2 detector
- J45 E56.635_2: no E2 detector
- J5 -E8_0: no E2 detector
- J5 -E8_1: no E2 detector
- J5 -E8_2: no E2 detector
- J5 -E6_0: no E2 detector
- J5 -E6_1: no E2 detector
- J5 -E6_2: no E2 detector
- J5 E5_0: no E2 detector
- J5 E5_1: no E2 detector
- J5 E5_2: no E2 detector
- J5 -E10_0: no E2 detector
- J5 -E10_1: no E2 detector
- J5 -E10_2: no E2 detector
- J50 -E63_0: no E2 detector
- J50 -E63_1: no E2 detector
- J50 -E63_2: no E2 detector
- J50 -E64_0: no E2 detector
- J50 -E64_1: no E2 detector
- J50 -E64_2: no E2 detector
- J50 -E62_0: no E2 detector
- J50 -E62_1: no E2 detector
- J50 -E62_2: no E2 detector
- J50 E61_0: no E2 detector
- J50 E61_1: no E2 detector
- J50 E61_2: no E2 detector
- J8 -E12_0: no E2 detector
- J8 -E12_1: no E2 detector
- J8 -E12_2: no E2 detector
- J8 E11.252_0: no E2 detector
- J8 E11.252_1: no E2 detector
- J8 E11.252_2: no E2 detector
- J8 -E13_0: no E2 detector
- J8 -E13_1: no E2 detector
- J8 -E13_2: no E2 detector
- J8 -E14_0: no E2 detector
- J8 -E14_1: no E2 detector
- J8 -E14_2: no E2 detector
- clusterJ19_J60 -E36_0: no E2 detector
- clusterJ19_J60 -E36_1: no E2 detector
- clusterJ19_J60 -E36_2: no E2 detector
- clusterJ19_J60 E15_0: no E2 detector
- clusterJ19_J60 E15_1: no E2 detector
- clusterJ19_J60 E15_2: no E2 detector
- clusterJ19_J60 E24_0: no E2 detector
- clusterJ19_J60 E24_1: no E2 detector
- clusterJ19_J60 E24_2: no E2 detector
- clusterJ19_J60 -E15.181_0: no E2 detector
- clusterJ19_J60 -E15.181_1: no E2 detector
- clusterJ19_J60 -E15.181_2: no E2 detector
- clusterJ21_J61 E26_0: no E2 detector
- clusterJ21_J61 E26_1: no E2 detector
- clusterJ21_J61 E26_2: no E2 detector
- clusterJ21_J61 E25_0: no E2 detector
- clusterJ21_J61 E25_1: no E2 detector
- clusterJ21_J61 E25_2: no E2 detector
- clusterJ21_J61 -E30_0: no E2 detector
- clusterJ21_J61 -E30_1: no E2 detector
- clusterJ21_J61 -E30_2: no E2 detector
- clusterJ21_J61 -E25.370_0: no E2 detector
- clusterJ21_J61 -E25.370_1: no E2 detector
- clusterJ21_J61 -E25.370_2: no E2 detector
- clusterJ28_J59 -E48_0: no E2 detector
- clusterJ28_J59 -E48_1: no E2 detector
- clusterJ28_J59 -E48_2: no E2 detector
- clusterJ28_J59 E36_0: no E2 detector
- clusterJ28_J59 E36_1: no E2 detector
- clusterJ28_J59 E36_2: no E2 detector
- clusterJ28_J59 -E11.252_0: no E2 detector
- clusterJ28_J59 -E11.252_1: no E2 detector
- clusterJ28_J59 -E11.252_2: no E2 detector
- clusterJ29_J7 -E7.369_0: no E2 detector
- clusterJ29_J7 -E7.369_1: no E2 detector
- clusterJ29_J7 -E7.369_2: no E2 detector
- clusterJ29_J7 E10_0: no E2 detector
- clusterJ29_J7 E10_1: no E2 detector
- clusterJ29_J7 E10_2: no E2 detector
- clusterJ29_J7 -E7_0: no E2 detector
- clusterJ29_J7 -E7_1: no E2 detector
- clusterJ29_J7 -E7_2: no E2 detector
- clusterJ29_J7 E48_0: no E2 detector
- clusterJ29_J7 E48_1: no E2 detector
- clusterJ29_J7 E48_2: no E2 detector
- clusterJ31_J54 E37_0: no E2 detector
- clusterJ31_J54 E37_1: no E2 detector
- clusterJ31_J54 E37_2: no E2 detector
- clusterJ31_J54 -E40_0: no E2 detector
- clusterJ31_J54 -E40_1: no E2 detector
- clusterJ31_J54 -E40_2: no E2 detector
- clusterJ31_J54 -E37.245_0: no E2 detector
- clusterJ31_J54 -E37.245_1: no E2 detector
- clusterJ31_J54 -E37.245_2: no E2 detector
- clusterJ31_J54 E38_0: no E2 detector
- clusterJ31_J54 E38_1: no E2 detector
- clusterJ31_J54 E38_2: no E2 detector
- clusterJ34_J56 E39_0: no E2 detector
- clusterJ34_J56 E39_1: no E2 detector
- clusterJ34_J56 E39_2: no E2 detector
- clusterJ34_J56 -E42_0: no E2 detector
- clusterJ34_J56 -E42_1: no E2 detector
- clusterJ34_J56 -E42_2: no E2 detector
- clusterJ34_J56 -E39.240_0: no E2 detector
- clusterJ34_J56 -E39.240_1: no E2 detector
- clusterJ34_J56 -E39.240_2: no E2 detector
- clusterJ34_J56 E40_0: no E2 detector
- clusterJ34_J56 E40_1: no E2 detector
- clusterJ34_J56 E40_2: no E2 detector
- clusterJ36_J55 E41_0: no E2 detector
- clusterJ36_J55 E41_1: no E2 detector
- clusterJ36_J55 E41_2: no E2 detector
- clusterJ36_J55 -E61_0: no E2 detector
- clusterJ36_J55 -E61_1: no E2 detector
- clusterJ36_J55 -E61_2: no E2 detector
- clusterJ36_J55 -E41.262_0: no E2 detector
- clusterJ36_J55 -E41.262_1: no E2 detector
- clusterJ36_J55 -E41.262_2: no E2 detector
- clusterJ36_J55 E42_0: no E2 detector
- clusterJ36_J55 E42_1: no E2 detector
- clusterJ36_J55 E42_2: no E2 detector
- clusterJ49_J57 E60_0: no E2 detector
- clusterJ49_J57 E60_1: no E2 detector
- clusterJ49_J57 E60_2: no E2 detector
- clusterJ49_J57 -E59.909_0: no E2 detector
- clusterJ49_J57 -E59.909_1: no E2 detector
- clusterJ49_J57 -E59.909_2: no E2 detector
- clusterJ49_J57 -E65_0: no E2 detector
- clusterJ49_J57 -E65_1: no E2 detector
- clusterJ49_J57 -E65_2: no E2 detector
- clusterJ49_J57 E59_0: no E2 detector
- clusterJ49_J57 E59_1: no E2 detector
- clusterJ49_J57 E59_2: no E2 detector

</details>

## Network analysis

- 33 signals; major axis: pca (158.77°, eigenvalue ratio 1.572)
- 16 sources (major 9, minor 7), 16 destinations; vehicle mix from vTypeDistribution 'td_0' of grid4x4.rou.xml

## Build

| stage | seconds |
|---|---:|
| analyze | 0 |
| calibrate | 2598 |
| generate+validate | 8706 |

342 scenario files, 594.4 MB.
