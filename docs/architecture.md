# Traffic Streamliner — Architecture & Data Flow

## 1. Architectural Separation & Data Provenance
1. **Data Sources (`vision/` and `simulation/`):** Tagged strictly with `SourceType.VIDEO` (`MetricPrecision.ESTIMATED`) or `SourceType.SIMULATION` (`MetricPrecision.MEASURED`). Video/model failures fail loudly via `error_message` and never silently substitute simulated vehicle counts.
2. **Metric Precision:**
   - **Current Occupancy (`current_occupancy_count`)** vs. **Queued Vehicles (`queued_count`)** vs. **Cumulative Arrivals (`cumulative_count`)** vs. **Throughput (`throughput_vpm`)**.
   - **Queued Waiting Time (`queued_wait_time_sec`)** measures time spent stopped/waiting behind the stop line, separated from **Total Arrival-to-Departure Travel Time (`total_travel_time_sec`)**.
   - **Jain's Fairness Index:** Returns `None` for empty inputs or zero-service scenarios (`sum == 0`) so complete inactivity/gridlock is never reported as 100% fairness.

## 2. Control Pipeline Data Flow (Coordination Before Scheduling)

```mermaid
flowchart LR
    OBS["LaneObservation\n(Video ROI or Simulator)"] --> DENS["Density Analyzer\n(PCU Load & Congestion)"]
    DENS --> STARV["Starvation Monitor\n(Optional: Wait & Aging)"]
    STARV --> COORD["Multi-Intersection Coordinator\n(Optional: Downstream Congestion & Green-Wave)"]
    COORD --> SCHED["Scheduling Engine\n(Fixed, FCFS, RR, Priority, Hybrid)"]
    SCHED --> FSM["Signal Controller FSM\n(min_green, Yellow, All-Red, Conflict Matrix)"]
```

- **Coordination precedes scheduling:** When `coordination.enabled = true`, the coordinator enriches candidate `LaneState`s with `downstream_occupancy` (spillback backpressure) and `green_wave_bonus` *before* the scheduler ranks phases and computes green durations.
- **Independent Benchmarking Toggles:** Both `starvation.enabled` and `coordination.enabled` can be toggled independently in config for controlled ablation and fair algorithm comparison.

## 3. Signal Phase Plans & Safety Invariants
- **Default (`4_approach`):** `PHASE_N`, `PHASE_S`, `PHASE_E`, `PHASE_W` (each approach scheduled independently; mutually conflicting).
- **Optional (`2_phase`):** `PHASE_NS` (`N`, `S`) and `PHASE_EW` (`E`, `W`).
- **Safe Starvation Trigger:** `max_wait_sec` acts as a priority trigger (`safe_priority_trigger`). The FSM still completes `min_green_sec`, `yellow_sec`, and `all_red_sec`, and verifies `conflicting_phases` before switching.
