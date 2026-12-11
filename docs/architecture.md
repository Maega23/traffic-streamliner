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
- **Simulation-Only Scope:** Pure deterministic FSM driven by explicit simulation timestamps (`advance_to` / `step`); zero `time.sleep()`, wall-clock timing, or physical controller integration.
- **Safe Initialization & Reset:** Starts in `ALL_RED` (all approaches `RED`) for `initial_all_red_sec` (`2.0s`).
- **State Transition Table:**
  - `ALL_RED` (elapsed `>= target`, eligible unblocked `pending_phase_id`) $\to$ `GREEN`
  - `GREEN` (switch requested & `continuous_green >= min_green_sec`, OR `continuous_green >= max_green_sec`, OR active phase blocked) $\to$ `YELLOW` (`3.0s`)
  - `YELLOW` (elapsed `>= yellow_sec`) $\to$ `ALL_RED` (`2.0s`)
  - `ALL_RED` (all phases blocked or no alternative after max green) $\to$ hold `ALL_RED`
- **Conflict Matrix & `2_phase` Abstraction:** Symmetric conflict matrix validated at startup and asserted on every state change. `2_phase` (`PHASE_NS`, `PHASE_EW`) is a simplified simulation abstraction and does not assert conflict-free unprotected real-world turning movements.
- **Same-Phase Extension & Max Continuous Green:** Repeated same-phase recommendations extend `GREEN` only up to `max_green_sec - continuous_green_sec` without resetting `continuous_green_sec`, preserving `latest_recommendation` separately from `executed_decision`.
- **Clearance Handling:** `YELLOW` allows updating `pending_phase_id` without shortening `yellow_sec`; active `ALL_RED` locks `pending_phase_id` unless resting with `pending_phase_id=None`.

## 4. Control Pipeline Data Flow (Coordination Before Scheduling)

```mermaid
flowchart LR
    OBS["LaneObservation\n(Video ROI or Simulator)"] --> DENS["Density Analyzer\n(PCU Load & Session Peaks)"]
    DENS --> STARV["Starvation Monitor\n(Phase 7: Wait & Aging)"]
    STARV --> COORD["Multi-Intersection Coordinator\n(Phase 9: Downstream Congestion & Green-Wave)"]
    COORD --> SCHED["Scheduling Engine\n(Phase 5: Fixed, FCFS, RR, Priority, Hybrid)"]
    SCHED --> FSM["Signal Controller FSM\n(Phase 6: min_green, Yellow, All-Red, Conflict Matrix)"]
```
