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
- **Duration Audit & History Retention:** Separates `recommended_green_sec`, `committed_green_sec`, and `actual_green_sec`, with configurable `max_transition_history` (`1000`) and monotonic cursor retrieval (`get_transitions_since`).
- **Conflict Matrix & `2_phase` Abstraction:** Symmetric conflict matrix validated at startup and asserted on every state change. `2_phase` (`PHASE_NS`, `PHASE_EW`) is a simplified simulation abstraction and does not assert conflict-free unprotected real-world turning movements.

## 4. Phase 7 Starvation Monitor (`control/starvation.py`)
- **Eligible Monitoring Only:** Evaluates `scheduling_eligible` `LaneRole.INCOMING` lanes only using oldest currently queued vehicle waiting time (never average wait, total travel time, or signal red duration) and aging score $\min(1.0, (W / W_{\max})^{\alpha})$.
- **No Telemetry Fabrication & Explicit States:** Never fabricates waiting time on `observation_available=False` or missing/untracked arrival data (`UNKNOWN_UNAVAILABLE` / `UNKNOWN_OCCLUDED`), preserves `SourceType` and `MetricPrecision`, prevents per-tick duplicate trigger events, and preserves waiting history across insufficient `GREEN` service.
- **Resolution & Safety Boundaries:** Resolves only on verified `queued_count == 0` (`RESOLVED_QUEUE_CLEARED`) or verified oldest queued wait dropping below `max_wait_sec` (`RESOLVED_BELOW_THRESHOLD`). Blocked starved phases are reported (`blocked=True`) but excluded from unblocked selection; `max_wait_sec = 90.0s` is a priority intervention trigger, not a mathematical hard guarantee. When `starvation.enabled = false`, aging and starvation overrides are zeroed without altering traffic demand or independent baseline schedulers.

## 5. Control Pipeline Data Flow (Coordination Before Scheduling)

```mermaid
flowchart LR
    OBS["LaneObservation\n(Video ROI or Simulator)"] --> DENS["Density Analyzer\n(PCU Load & Session Peaks)"]
    DENS --> STARV["Starvation Monitor\n(Phase 7: Wait & Aging)"]
    STARV --> COORD["Multi-Intersection Coordinator\n(Phase 9: Downstream Congestion & Green-Wave)"]
    COORD --> SCHED["Scheduling Engine\n(Phase 5: Fixed, FCFS, RR, Priority, Hybrid)"]
    SCHED --> FSM["Signal Controller FSM\n(Phase 6: min_green, Yellow, All-Red, Conflict Matrix)"]
```
