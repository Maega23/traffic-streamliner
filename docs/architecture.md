# Traffic Streamliner — Architecture & Data Flow

## 1. Architectural Separation & Data Provenance
1. **Data Sources (`vision/` and `simulation/`):** Tagged strictly with `SourceType.VIDEO` (`MetricPrecision.ESTIMATED`) or `SourceType.SIMULATION` (`MetricPrecision.MEASURED`). Video/model failures fail loudly via `VisionError` / `VideoSourceError` / `error_message` and never silently substitute simulated vehicle counts.
2. **Metric Separation & Precision:**
   - **Unique Track IDs vs. Estimated Physical Vehicles:** `unique_track_ids_observed` counts distinct ByteTrack IDs assigned; `estimated_unique_physical_vehicles` is explicitly a tracking-ID-based proxy (not a corrected physical vehicle count) sensitive to ID switches and missed detections. Callers must **not** sum lane-level `cumulative_count` values across lanes to estimate global unique vehicles.
   - **Current Lane Occupancy (`current_occupancy_count`)** vs. **Queued Vehicle Count (`queued_count`)** vs. **Cumulative & Discharged Counts**.
   - **Rolling History vs. Full-Session Peaks:** `DensityAnalyzer` retains `deque(maxlen=history_window_size)` for charts alongside independent `SessionLanePeak` records for full-session maxima.
   - **Lane Roles & Scheduling Eligibility:** `LaneRole.INCOMING` (`scheduling_eligible=True`), `LaneRole.OUTGOING` (`False`), `LaneRole.MONITORING_ONLY` (`False`).
   - **Jain's Fairness Index:** Returns `None` for empty inputs or zero-service scenarios (`sum == 0`).

## 2. Phase 5 Scheduling Interface, Formulas & Policies
- **Interface (`BaseScheduler.select_phase`):** Accepts `(snapshot, phases, current_phase_id, timestamp_sec, history, blocked_phases)` and returns a `SchedulingDecision` recommendation.
- **Observation Statuses:** Distinguishes `available`, `confirmed_empty`, `partially_observed`, and `unavailable` phases.
- **FCFS Known-Arrival Preference:** Prefers known `oldest_queued_arrival_sec` (including `0.0`, preserved via explicit `None` check) over fallback wait/PCU ranking; mixed sensing completeness can disadvantage approaches without arrival timestamps.
- **Round Robin Unknown Policy:** Configurable `round_robin_unknown_policy` (`skip_if_known_demand`, `include`, `always_skip`).
- **Blocked-Phase Eligibility & Hybrid Downstream Limitation:** `blocked_phases` excludes restricted phases even when `starvation_triggered=True`. Prior to Phase 9, `downstream_occupancy` is an external phase-level input without turning-split modeling.

## 3. Phase 6 Signal Controller FSM (`control/signal_controller.py`)
- **Simulation-Only Scope:** Pure deterministic FSM driven by explicit simulation timestamps (`advance_to` / `advance_with_scheduler` / `step`); zero `time.sleep()`, wall-clock timing, or physical controller integration.
- **Decision Cadence & Green Commitment Policy:**
  - `GreenCommitmentPolicy.NON_PREEMPTIVE` + `SchedulingCadence.ON_PHASE_BOUNDARY` (default for Fixed-Time `30.0s` and Round Robin `20.0s`): preserves full committed green duration unless terminated by `max_green_sec` or active-phase blockage.
  - `GreenCommitmentPolicy.EARLY_SWITCH_AFTER_MIN_GREEN` + `SchedulingCadence.ADAPTIVE_INTERVAL` (default for FCFS, Priority, Hybrid): permits early switching after `min_green_sec = 10.0s`.
  - `advance_with_scheduler()` stops at exact boundaries and decision checkpoints so schedulers never receive stale pre-advance phase state.
- **Event Ordering & Timestamp Discipline:** `submit_recommendation(timestamp_sec=...)` rejects non-matching future/past timestamps. In `advance_to(target_ts)`, clock advances firing intermediate boundaries `< target_ts`, then `blocked_phases` updates at `target_ts`, then `recommendation` at `target_ts`, then boundaries right at `target_ts`. Active-phase blockage immediately enters `YELLOW -> ALL_RED` (documented exceptional early clearance) while preserving pending durations where valid and tagging all controller-generated fallbacks with `controller_override=True`.
- **Duration Audit & History Retention:** Separates `recommended_green_sec`, `initial_committed_green_sec`, `revised_green_target_sec`, and `actual_green_sec`, with configurable `max_transition_history` (`1000`) and cursor-gap-aware retrieval (`get_transition_batch_since`).
- **Conflict Matrix & `2_phase` Abstraction:** Symmetric conflict matrix validated at startup and asserted on every state change. `2_phase` (`PHASE_NS`, `PHASE_EW`) is a simplified simulation abstraction and does not assert conflict-free unprotected real-world turning movements.

## 4. Phase 7 Starvation Monitor (`control/starvation.py`)
- **Eligible Monitoring Only:** Evaluates `scheduling_eligible` `LaneRole.INCOMING` lanes only using oldest currently queued vehicle waiting time (never average wait, total travel time, or signal red duration) and aging score $\min(1.0, (W / W_{\max})^{\alpha})$. Video mode distinguishes `verified_stationary_duration` (`estimated_max_queued_wait_sec`, excluding unobserved gaps) from `elapsed_since_estimated_arrival` via `wait_basis`.
- **No Telemetry Fabrication & Missing Lanes:** Never fabricates waiting time on `observation_available=False` or missing/untracked arrival data (`UNKNOWN_UNAVAILABLE` / `UNKNOWN_OCCLUDED`), preserves `intersection_id` & `blocked_phases` validation, retains omitted monitored lanes as `UNKNOWN_OCCLUDED`/`UNKNOWN_UNAVAILABLE`, propagates combined `blocked_phases` onto `enriched_snapshot`, and reports cursor gaps via `get_event_batch_since()`.
- **Saturated Ranking & Resolution Rules:** Resolves only on verified `queued_count == 0` or oldest wait `< max_wait_sec`. When multiple lanes saturate (`aging_score = 1.0`), both `StarvationMonitor` and `HybridAdaptiveScheduler` rank strictly by `oldest_queued_wait_sec` (e.g. `180s > 95s`). `max_wait_sec = 90.0s` is a priority intervention trigger, not a hard guarantee.

## 5. Phase 8 Single-Intersection Simulation & Corrections (`simulation/`)
- **Reproducible Scheduler-Independent Traces (`arrivals.py`):** Pre-generates seeded `POISSON`, `CONSTANT`, time-varying `DemandSegment`, or `MANUAL` `ArrivalTrace` sequences independently of scheduler state and exports/replays them via JSON.
- **Tick-Size-Invariant Adaptive Cadence & Exact Queue Integration (`intersection_sim.py`):** Decouples adaptive scheduling decisions onto exact `adaptive_decision_interval_sec` (`1.0s`) checkpoints (`ON_PHASE_BOUNDARY` preserved for Fixed-Time and Round Robin), yielding identical vehicle departures, waiting times, and signal transitions across `0.25s`, `0.5s`, and `2.5s` ticks. Uses exact piecewise-constant integration between discrete vehicle events for separate in-lane, overflow, and total waiting queue areas (`active IN_SERVICE` head excluded).
- **Queue, Overflow & Fractional PCU/sec Service (`entities.py`, `intersection_sim.py`):** Per-lane FIFO queues (`in_lane` + explicit upstream `overflow` FIFO when `in_lane_pcu` reaches `max_in_lane_pcu`; preserves raw `density_score > 1.0` up to physical cutoff or unbounded when `None`). Discharges head-of-line vehicles strictly during `SignalLight.GREEN` at `saturation_flow_pcu_per_sec` (`0.60 PCU/s`), preserving fractional progress while discarding unused credit on empty queues or `RED`/`YELLOW`/`ALL_RED` (`stop-bar hold`). Verifies exact per-vehicle accounting `total_system_time == queued_wait + service`. Simplifies intersection physics (no car-following, acceleration, or turning trajectories).
- **Completed, Horizon-Observed & Demand-Normalized Metrics (`metrics.py`):** Separates completed-vehicle wait (`avg`, `max`, `median`, `p95`, `system_time`, `service_time`) from remaining/overflow wait, reports combined observed-wait clearly as horizon-accumulated (`observed_all_avg_queued_wait_sec`), and adds `demand_normalized_jains_fairness` (`departures / arrivals`, excluding zero-arrival approaches) alongside throughput-based fairness (`None` on zero service).

## 6. Phase 9 Multi-Intersection Coordination & Network Simulation (`control/coordinator.py`, `simulation/network_*`)
- **2x2 Topology & Acyclic Routes (`simulation/network_topology.py`, `network_arrivals.py`):** Loads and validates unique intersections/links, grid deltas, finite capacities (`12.0 PCU`) & transit times (`6.0s`), and loop-free multi-hop vehicle routes using `from_approach == to_approach` straight-through transfer convention across `configs/network_2x2.json`.
- **Synchronized Global Clock & Order Independence (`simulation/network_sim.py`):** Advances all intersections synchronously across exact sub-interval event boundaries (arrivals, link ETAs, service completions, boundaries, adaptive checkpoints), synchronizing snapshots/coordinator telemetry before any scheduling query and resolving competing reservations/admissions deterministically by `(ready_ts, network_entry_time_sec, vehicle_id)` so intersection iteration order has zero effect.
- **Physical Capacity vs. Adaptive Coordination (`control/coordinator.py`):**
  - **Physical Layer (always active for all schedulers):** Outbound link receiving capacity (`capacity_pcu`) is physically enforced via reservation at stop bar; vehicles targeting full links hold cleanly in `QUEUED` (non-service) without loss or teleportation, and link-end waiting vehicles remain on link as `WAITING_AT_LINK_END` until downstream `in_lane` admits them.
  - **Adaptive Coordination Layer (`NetworkCoordinator`, toggleable independently):** Computes downstream occupancy ratio `occupied_and_reserved_pcu / capacity_pcu`, clamped backpressure `(r - 0.80) / (1 - 0.80)` in `[0, 1]`, distinguishing `UNBLOCKED` vs. `PARTIALLY_BLOCKED` (`2_phase`) vs. `FULLY_BLOCKED`, and 12s lookahead green-wave platoon bonuses damped under downstream backpressure.

## 7. Control Pipeline Data Flow (Coordination Before Scheduling)

```mermaid
flowchart LR
    OBS["LaneObservation\n(Video ROI or Simulator)"] --> DENS["Density Analyzer\n(PCU Load & Session Peaks)"]
    DENS --> STARV["Starvation Monitor\n(Phase 7: Wait & Aging)"]
    STARV --> COORD["Multi-Intersection Coordinator\n(Phase 9: Downstream Congestion & Green-Wave)"]
    COORD --> SCHED["Scheduling Engine\n(Phase 5: Fixed, FCFS, RR, Priority, Hybrid)"]
    SCHED --> FSM["Signal Controller FSM\n(Phase 6: min_green, Yellow, All-Red, Conflict Matrix)"]
```
