# Traffic Streamliner — Technical Architecture & Interview Preparation Guide

This guide explains the engineering decisions, mathematical formulas, OS-scheduling analogies, and design trade-offs implemented in Traffic Streamliner for technical interviews and design reviews.

---

## 1. End-to-End Technical Workflow

```mermaid
flowchart TD
    V["Video / Camera (OpenCV)"] --> Y["YOLOv8n CPU Detector\nCOCO Classes {2:Car, 3:Motorcycle, 5:Bus, 7:Truck}"]
    Y --> BT["ByteTrack + Temporal Class Stabilizer\nStride-Aware Timestamps"]
    BT --> ROI["Polygon Lane ROI & Stop-Line Crossing\nincoming | outgoing | monitoring_only"]
    ROI --> DENS["PCU Density Analyzer\nCar=1.0, Moto=0.5, Bus=2.5, Truck=3.0"]

    SIM["Single / 2x2 Discrete-Event Simulator\nPoisson Traces & Exact Queue Integration"] --> DENS_SIM["IntersectionSnapshot\nSIMULATION / MEASURED vs VIDEO / ESTIMATED"]
    DENS --> DENS_SIM

    DENS_SIM --> STARV["StarvationMonitor\nAging = min(1, (W / 90.0)^1.5)"]
    STARV --> COORD["NetworkCoordinator (2x2)\nBackpressure & Damped 12s Green-Wave"]
    COORD --> SCHED["OS-Inspired Scheduler\nFixed | FCFS | RR | Priority | Hybrid"]
    SCHED --> FSM["SignalController FSM\nmin=10s, max=60s, Y=3s, AR=2s, Conflict Matrix"]
    FSM --> DB["SQLite (WAL + Foreign Keys v2) & Flask /api/v1 & Chart.js UI"]
```

---

## 2. Core Formulas & Algorithmic Decisions

### A. Passenger Car Unit (PCU) Load & Oversaturation-Preserving Density
Different vehicles occupy unequal intersection road space:
$$\text{PCU}_{\text{lane}} = 1.0 \cdot N_{\text{car}} + 0.5 \cdot N_{\text{moto}} + 2.5 \cdot N_{\text{bus}} + 3.0 \cdot N_{\text{truck}}$$
$$\text{Density} = \frac{\text{PCU}_{\text{lane}}}{\text{Capacity}_{\text{PCU}}}$$
- Raw density is **not** clipped at `1.0` (`low < 0.35`, `0.35 <= moderate < 0.70`, `high >= 0.70`), preserving oversaturation distinctions (`1.3` vs `2.1`) before normalized scheduling scores clamp features to `[0, 1]`.

### B. Operating System Scheduling Applied to Traffic Phases
| Scheduler | OS Analogy | Selection Rule | Non-Preemptive vs Early Switch | Key Weakness |
|---|---|---|---|---|
| **Fixed-Time** | Static TDM time-slice | Cyclic `N -> S -> E -> W` (`30s`) | Non-preemptive (`30s`) | Wastes green on empty lanes |
| **Round Robin** | Preemptive time quantum | Cyclic next non-empty phase (`20s` quantum, unknown policy aware) | Non-preemptive quantum (`20s`) | Ignores queue magnitude differences |
| **FCFS** | Non-prioritized FIFO job queue | Phase with earliest `oldest_queued_arrival_sec` (using `is not None` so `0.0` is preserved) | Adaptive after `min_green=10s` | Can starve newer crowded corridors if an earlier vehicle sits on another leg |
| **Priority** | Highest-priority job first | Highest `queued_pcu` / `max_density_score` | Adaptive after `min_green=10s` | Starves low-volume side streets indefinitely (`NormFair` drops to ~`0.70–0.81`) |
| **Hybrid Adaptive** | Multi-factor OS feedback queue with aging | Weighted normalized `density`, `queued_pcu`, `aging_score`, `-backpressure`, `+green_wave` | Adaptive (`min=10s`, `max=60s`) | More frequent switches under symmetric oversaturation pay higher `3s + 2s = 5s` clearance overhead |

### C. Starvation Aging Formula (Priority Trigger, Not Hard Bound)
$$\text{aging\_score} = \min\left(1.0,\ \left(\frac{W_{\text{oldest\_queued}}}{W_{\max}}\right)^{\alpha}\right), \quad W_{\max} = 90.0\,\text{s},\ \alpha = 1.5$$
- Evaluated **strictly** on the oldest currently waiting vehicle in `scheduling_eligible=True`, `LaneRole.INCOMING` lanes—never using average wait, signal red duration, or occluded gaps.
- When multiple lanes saturate at `aging_score = 1.0`, tie-breaking uses **raw `oldest_queued_wait_sec`** (`180s` beats `95s`).
- **Safety guarantee:** Starvation recommendations are still blocked if `phase_id in blocked_phases` and can never bypass `SignalController` `min_green_sec` (`10s`), `yellow_sec` (`3s`), `all_red_sec` (`2s`), or the conflict matrix.

### D. Multi-Intersection Backpressure & Green-Wave Coordination
1. **Physical Link Constraint Layer (Active for All Schedulers):** Directed connecting links (`capacity_pcu = 12.0`, `transit_time_sec = 6.0s`) reject stop-bar discharge when `occupied + reserved + veh_pcu > capacity_pcu`. Waiting vehicles remain behind stop bars (no teleportation or dropped vehicles), creating stop-bar spillback.
2. **Adaptive Coordination Layer (`NetworkCoordinator`, Evaluated Before Scheduling):**
   - **Downstream Backpressure:** For occupancy ratio $r = \frac{\text{occupied} + \text{reserved}}{\text{capacity\_pcu}}$, when $r \ge 0.80$, backpressure scales smoothly in $[0, 1]$: $\text{bp} = \min(1.0, \frac{r - 0.80}{1.0 - 0.80})$, reducing recommended green via `backpressure_green_reduction_factor = 0.5` or marking the phase `FULLY_BLOCKED` (`4_approach`) / `PARTIALLY_BLOCKED` (`2_phase`).
   - **Damped Green-Wave Lookahead (`12s` horizon):** Incoming platoons on connecting upstream links add a progression bonus damped by `(1 - bp)`, so Hybrid does **not** summon a green wave into an already jammed downstream link.

### E. Metric Rigor & Fairness
- **Provenance Separation (`SourceType` & `MetricPrecision`):** Camera outputs are labeled `VIDEO / ESTIMATED` (lane track IDs must never be summed globally because of ID switches and cross-lane transitions). Simulation metrics are `SIMULATION / MEASURED`.
- **Completed vs. Observed Horizon Waiting:** Completed wait excludes vehicles stranded in long queues at `t = duration_sec`. `observed_all_avg_wait_sec` integrates every arrived vehicle up to horizon end (`t = duration_sec`) so choked schedulers cannot look artificially fast by leaving congested queues uncounted.
- **Demand-Normalized Jain Fairness:** Computes $J(\{r_i\}) = \frac{(\sum r_i)^2}{n \sum r_i^2}$ on service ratio $r_i = \frac{\text{departures}_i}{\text{arrivals}_i}$ (excluding zero-arrival approaches and returning `None` when total service is zero).

---

## 3. Common Interview Questions & Concise Answers

1. **Why didn't Hybrid Adaptive beat Fixed-Time in the uniform `oversaturated` scenario?**
   Because every approach is heavily saturated simultaneously; switching phases frequently incurs `3s YELLOW + 2s ALL_RED = 5s` lost clearance time per cycle, whereas Fixed-Time (`30s`) and Round Robin (`20s`) amortize clearance overhead over longer green blocks. Adaptive control shines when demand is asymmetric, time-varying, starving, or subject to downstream link spillback (`+3.8%` wait improvement and `+20.9%` exit throughput over Fixed-Time in `multi_intersection / spillback` with `0.0 mv·s` stop-bar spillback).
2. **How did you guarantee simulation results don't depend on tick step size (`0.25s` vs `0.5s` vs `2.5s`) or intersection order?**
   By decoupling adaptive scheduling onto fixed `adaptive_decision_interval_sec = 1.0s` checkpoints, splitting each simulation step at exact discrete event boundaries (arrivals, link ETAs, service completions, signal transitions), sorting competing transfers by `(ready_ts, network_entry_time_sec, vehicle_id)`, and integrating queue lengths piecewise continuously rather than by coarse trapezoidal tick sampling.
3. **Why use transactional SQLite cursor staging in the Flask session manager?**
   Advancing event cursors in memory *before* DB commit silently loses transition/starvation events if a SQLite write fails. Staging candidate cursors inside an atomic transaction (`persist_telemetry_atomically()`) and advancing in-memory cursors only after `COMMIT` preserves idempotent retry safety and lossless event persistence.
4. **How does the offline video pipeline prevent future-frame leakage and missing-camera errors?**
   `VideoSignalBridge` processes `VideoPipeline` frames strictly monotonically (`ts >= prev_ts`), preserves `observation_available=False` (e.g., Chiang Mai `WEST_SIDE`) so schedulers classify `W` as `unavailable` rather than confirmed empty, uses causal `SignalController.advance_to(ts)` with `min_green/yellow/all_red` invariants, and tags outputs clearly as an offline `VIDEO / ESTIMATED` research demonstration.
