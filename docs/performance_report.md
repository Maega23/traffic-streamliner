# Traffic Streamliner — Performance Evaluation Report

## 1. Executive Summary
This report presents verified multi-seed benchmark results across **234 deterministic simulation runs** (`3` random seeds `42, 101, 2026`, `180.0s` horizon, `0.5s` discrete tick, `1.0s` adaptive decision interval, `4_approach` phase plan) comparing five scheduling algorithms (**Fixed-Time**, **FCFS**, **Round Robin**, **Priority**, **Hybrid Adaptive**) alongside six starvation/coordination ablation variants on both isolated single-intersection and synchronized 2×2 road network topologies.

- **Conservation Invariant:** `234 / 234` runs passed exact vehicle conservation (`all_conservation_verified = true`).
- **Trace & Constraint Determinism:** All algorithms within every `(mode, scenario, seed)` cell executed on identical pre-generated arrival traces (`arrival_trace_hash`) and identical physical constraints (`physical_constraints_hash`).
- **Original Phase 12 & Extended Phase 13 Datasets:**
  - Verified Phase 12 baseline outputs remain preserved intact in [data/benchmarks/phase12/](../data/benchmarks/phase12/).
  - Extended Phase 13 outputs adding independent starvation threshold breach metrics (`vehicles_exceeding_max_wait`, `pct_vehicles_exceeding_max_wait`) and complete provenance metadata (`provenance`) reside in [data/benchmarks/phase13_extended/](../data/benchmarks/phase13_extended/).

---

## 2. Single-Intersection Core Comparison (`mean ± SD`, `n = 3` seeds)

| Scenario | Algorithm | Obs. Avg Wait (s) | % vs Fixed-Time | Throughput (vpm) | Norm. Fairness | Starvation Events | Vehicles Wait ≥ 90s |
|---|---|---:|---:|---:|---:|---:|---:|
| `balanced` | `fixed_time` | 52.77 ± 5.40 | Baseline | **19.44 ± 2.14** | 0.953 ± 0.018 | 0.0 ± 0.0 | 24.0 ± 13.0 |
| `balanced` | `round_robin` | **51.50 ± 5.72** | **+2.4%** | 18.56 ± 2.22 | 0.963 ± 0.011 | 0.0 ± 0.0 | **14.0 ± 9.8** |
| `balanced` | `hybrid` | 52.96 ± 3.51 | -0.3% | 18.00 ± 2.08 | **0.969 ± 0.019** | 5.7 ± 1.5 | 14.7 ± 10.0 |
| `balanced` | `priority` | 53.69 ± 3.01 | -1.7% | 17.33 ± 0.88 | 0.916 ± 0.072 | 0.0 ± 0.0 | 19.3 ± 5.9 |
| `balanced` | `fcfs` | 54.17 ± 5.08 | -2.6% | 17.33 ± 2.40 | 0.949 ± 0.022 | 0.0 ± 0.0 | 15.0 ± 10.4 |
| `congested_north` | `fixed_time` | **47.75 ± 1.36** | Baseline | **21.00 ± 1.20** | 0.960 ± 0.028 | 0.0 ± 0.0 | 20.7 ± 6.4 |
| `congested_north` | `priority` | 48.64 ± 1.18 | -1.9% | 20.67 ± 0.88 | 0.744 ± 0.184 | 0.0 ± 0.0 | **11.7 ± 2.3** |
| `congested_north` | `hybrid` | 49.20 ± 2.23 | -3.0% | 20.22 ± 1.39 | 0.976 ± 0.001 | 6.3 ± 1.5 | **11.7 ± 5.7** |
| `congested_north` | `fcfs` | 50.52 ± 3.12 | -5.8% | 20.22 ± 1.35 | **0.982 ± 0.008** | 0.0 ± 0.0 | 15.0 ± 6.9 |
| `congested_north` | `round_robin` | 51.47 ± 2.43 | -7.8% | 20.33 ± 1.53 | 0.885 ± 0.034 | 0.0 ± 0.0 | 17.7 ± 5.0 |
| `low_density_starvation` | `fixed_time` | **55.86 ± 4.34** | Baseline | 20.56 ± 0.69 | 0.880 ± 0.086 | 0.0 ± 0.0 | 39.0 ± 9.2 |
| `low_density_starvation` | `priority` | 57.41 ± 4.28 | -2.8% | **21.67 ± 0.88** | 0.701 ± 0.010 | 0.0 ± 0.0 | **27.7 ± 9.0** |
| `low_density_starvation` | `hybrid` | 60.05 ± 6.21 | -7.5% | 19.44 ± 0.19 | 0.910 ± 0.090 | 6.7 ± 2.1 | 40.3 ± 15.3 |
| `low_density_starvation` | `round_robin` | 60.07 ± 6.81 | -7.5% | 19.00 ± 1.45 | 0.798 ± 0.131 | 0.0 ± 0.0 | 32.7 ± 11.1 |
| `low_density_starvation` | `fcfs` | 61.27 ± 6.20 | -9.7% | 19.00 ± 0.00 | **0.974 ± 0.018** | 0.0 ± 0.0 | 41.7 ± 14.6 |
| `oversaturated` | `fixed_time` | **65.63 ± 5.25** | Baseline | **24.78 ± 1.17** | 0.964 ± 0.025 | 0.0 ± 0.0 | 95.7 ± 15.0 |
| `oversaturated` | `round_robin` | 66.71 ± 5.35 | -1.6% | 22.78 ± 1.54 | 0.962 ± 0.002 | 0.0 ± 0.0 | **90.3 ± 12.5** |
| `oversaturated` | `priority` | 68.58 ± 3.88 | -4.5% | 22.67 ± 1.53 | 0.776 ± 0.113 | 0.0 ± 0.0 | 97.3 ± 12.7 |
| `oversaturated` | `fcfs` | 69.73 ± 4.19 | -6.2% | 20.11 ± 0.51 | 0.982 ± 0.012 | 0.0 ± 0.0 | 101.7 ± 11.2 |
| `oversaturated` | `hybrid` | 69.84 ± 4.37 | -6.4% | 20.00 ± 0.67 | **0.984 ± 0.009** | 5.3 ± 1.2 | 102.0 ± 11.4 |

![Single-Intersection Observed Waiting Time](../data/benchmarks/phase12/plots/single_observed_wait.png)

---

## 3. Multi-Intersection (2×2 Network) Core Comparison (`mean ± SD`, `n = 3` seeds)

| Scenario | Algorithm | Obs. Avg Wait (s) | % vs Fixed-Time | Exit Throughput (vpm) | Norm. Fairness | Vehicles Wait ≥ 90s | Stop-Bar Spillback (mv·s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `balanced` | `fixed_time` | **50.49 ± 0.87** | Baseline | **43.78 ± 1.95** | 0.927 ± 0.021 | 41.3 ± 5.7 | **0.0 ± 0.0** |
| `balanced` | `hybrid` | 50.56 ± 3.61 | -0.1% | 40.22 ± 2.67 | **0.958 ± 0.012** | **37.0 ± 10.8** | **0.0 ± 0.0** |
| `balanced` | `fcfs` | 51.29 ± 4.45 | -1.6% | 40.44 ± 2.04 | 0.949 ± 0.014 | **37.0 ± 14.5** | **0.0 ± 0.0** |
| `balanced` | `round_robin` | 51.37 ± 1.62 | -1.7% | 43.33 ± 3.18 | 0.935 ± 0.018 | 38.0 ± 12.2 | **0.0 ± 0.0** |
| `balanced` | `priority` | 51.58 ± 2.71 | -2.2% | 39.56 ± 1.84 | 0.950 ± 0.030 | 42.0 ± 7.2 | **0.0 ± 0.0** |
| `congested_downstream` | `hybrid` | **57.47 ± 1.38** | **+1.4%** | 45.33 ± 2.60 | **0.958 ± 0.011** | **73.3 ± 8.6** | **0.0 ± 0.0** |
| `congested_downstream` | `priority` | 57.96 ± 1.25 | +0.6% | 42.11 ± 1.84 | 0.871 ± 0.040 | 75.3 ± 6.7 | 35.5 ± 19.2 |
| `congested_downstream` | `fixed_time` | 58.32 ± 1.91 | Baseline | **47.11 ± 4.35** | 0.904 ± 0.038 | 89.7 ± 14.3 | **0.0 ± 0.0** |
| `congested_downstream` | `round_robin` | 58.65 ± 2.21 | -0.6% | **47.11 ± 1.84** | 0.891 ± 0.016 | 73.7 ± 11.1 | **0.0 ± 0.0** |
| `congested_downstream` | `fcfs` | 59.15 ± 2.33 | -1.4% | 41.56 ± 1.35 | 0.931 ± 0.031 | 78.3 ± 13.7 | 6.6 ± 11.4 |
| `oversaturated` | `fixed_time` | **70.53 ± 1.30** | Baseline | **64.67 ± 2.03** | 0.908 ± 0.012 | **295.7 ± 11.0** | 2.0 ± 3.5 |
| `oversaturated` | `round_robin` | 71.95 ± 2.27 | -2.0% | 61.67 ± 6.23 | 0.903 ± 0.012 | 296.3 ± 6.8 | 1.4 ± 2.4 |
| `oversaturated` | `fcfs` | 76.42 ± 2.11 | -8.3% | 45.00 ± 3.53 | **0.942 ± 0.026** | 339.0 ± 9.5 | 18.8 ± 16.3 |
| `oversaturated` | `hybrid` | 76.57 ± 1.85 | -8.6% | 46.33 ± 2.33 | 0.932 ± 0.033 | 342.3 ± 7.4 | **0.0 ± 0.0** |
| `oversaturated` | `priority` | 78.30 ± 1.60 | -11.0% | 39.67 ± 4.51 | 0.813 ± 0.087 | 350.7 ± 4.0 | 57.7 ± 37.7 |
| `spillback` | `hybrid` | **61.45 ± 2.12** | **+3.8%** | 28.89 ± 0.38 | 0.959 ± 0.005 | 83.0 ± 4.0 | **0.0 ± 0.0** |
| `spillback` | `round_robin` | 61.71 ± 2.40 | +3.4% | **29.22 ± 1.07** | 0.939 ± 0.009 | 75.3 ± 9.0 | **0.0 ± 0.0** |
| `spillback` | `priority` | 62.51 ± 1.50 | +2.2% | 27.00 ± 1.76 | 0.922 ± 0.048 | **74.3 ± 2.1** | 52.0 ± 11.1 |
| `spillback` | `fcfs` | 62.80 ± 2.16 | +1.7% | 25.44 ± 1.07 | **0.974 ± 0.004** | 85.3 ± 6.4 | 23.8 ± 3.3 |
| `spillback` | `fixed_time` | 63.89 ± 2.59 | Baseline | 23.89 ± 1.02 | 0.870 ± 0.024 | 94.7 ± 5.5 | **0.0 ± 0.0** |
| `starvation` | `round_robin` | **54.61 ± 0.95** | **+7.7%** | **43.67 ± 1.86** | 0.922 ± 0.007 | **68.3 ± 11.0** | 0.6 ± 1.0 |
| `starvation` | `hybrid` | 56.26 ± 2.51 | +4.9% | 42.22 ± 2.83 | 0.926 ± 0.044 | 76.7 ± 15.9 | **0.0 ± 0.0** |
| `starvation` | `priority` | 57.23 ± 3.30 | +3.3% | 38.33 ± 3.00 | 0.846 ± 0.013 | 79.0 ± 18.7 | 36.8 ± 29.4 |
| `starvation` | `fcfs` | 58.07 ± 1.29 | +1.9% | 37.67 ± 4.37 | **0.937 ± 0.019** | 79.3 ± 18.9 | 20.9 ± 30.8 |
| `starvation` | `fixed_time` | 59.17 ± 1.60 | Baseline | 35.44 ± 0.51 | 0.918 ± 0.013 | 92.0 ± 11.0 | **0.0 ± 0.0** |

![Multi-Intersection Observed Waiting Time](../data/benchmarks/phase12/plots/multi_observed_wait.png)

---

## 4. Starvation & Coordination Ablation Study (`mean`, `n = 3`)

### Single-Intersection Starvation Ablation (`low_density_starvation`)
| Variant | Obs. Wait (s) | Throughput (vpm) | Norm. Fairness | Starvation Events | Vehicles ≥ 90s | % Arriving Vehicles ≥ 90s |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_starvation_off` | 58.07 | 21.22 | 0.695 | 0.0 *(disabled)* | 31.3 | 18.6% |
| `hybrid_starvation_on` | 60.05 | 19.44 | **0.910** | 6.7 *(3.3 unres)* | 40.3 | 24.0% |

**Interpretation:** Reporting `starvation_event_count = 0.0` when `StarvationMonitor` is disabled would falsely suggest no vehicles starved—yet independent `vehicles_exceeding_max_wait` proves **31.3 vehicles (18.6%)** waited $\ge 90\text{s}$ under `hybrid_starvation_off` while `W` remained starved (`NormFair = 0.695`). Turning starvation prevention on raises equity from `0.695` to **`0.910`** at a trade-off of slightly higher global mean wait (`+1.98s`) from extra clearance transitions.

### Multi-Intersection Coordination Ablation (`spillback`)
| Variant | Obs. Wait (s) | Exit TP (vpm) | Norm. Fairness | Stop-Bar Spillback (mv·s) | Blocked Demand (veh·s) | GW Recs | GW Admissions |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_independent` | 63.81 | 25.00 | 0.978 | 40.3 | 804.3 | 0.0 | 0.0 |
| `hybrid_greenwave_only` | 63.53 | 24.67 | 0.970 | 38.7 | 786.2 | 16.7 | 19.3 |
| `hybrid_spillback_only` | **61.37** | 28.67 | 0.955 | **0.0** | 2250.8 | 0.0 | 0.0 |
| `hybrid_coord_starv_off` | 61.44 | **29.33** | 0.934 | **0.0** | 2033.4 | 24.3 | 24.7 |
| `hybrid_full_coord` | 61.45 | 28.89 | 0.959 | **0.0** | 2033.4 | 23.7 | 21.3 |

![Multi-Intersection Ablation Spillback](../data/benchmarks/phase12/plots/multi_ablation_spillback.png)

---

## 5. Statistical Limitations & Engineering Disclosures
1. **Small-Seed Exploratory Confidence Intervals (`n = 3`, `df = 2`):** A two-sided 95% Student-$t$ multiplier at `df = 2` is $t_{0.975,2} = 4.3027$, making confidence intervals wide. Trends should be read alongside deterministic identical-trace paired differences (`paired_vs_fixed_time`) rather than treated as asymptotic proofs.
2. **Horizon-Censored Waiting Times:** At `duration_sec = 180.0s`, high-demand runs still have vehicles queued at `t = 180.0s`. `observed_all_avg_wait_sec` integrates wait up to `t = 180.0s` for every arrived vehicle; `completed_avg_wait_sec` is separated cleanly so unfinished queues are never disguised.
3. **Where Hybrid Performs Worse:** On uniformly **oversaturated** intersections/networks (`oversaturated`), Fixed-Time (`30s` non-preemptive green) and Round Robin (`20s` quantum) beat Hybrid in throughput and observed wait because switching frequently across already full phases spends more cumulative time in `3s YELLOW + 2s ALL_RED` clearance intervals.
4. **Independent Threshold Breaches (`vehicles_exceeding_max_wait`):** Baseline algorithms and disabled monitors always report `starvation_event_count = 0`; `vehicles_exceeding_max_wait` exposes actual $\ge 90\text{s}$ waits equally across all schedulers.
