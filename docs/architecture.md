# Traffic Streamliner — Architecture & Data Flow

## 1. Architectural Separation & Data Provenance
1. **Data Sources (`vision/` and `simulation/`):** Tagged strictly with `SourceType.VIDEO` (`MetricPrecision.ESTIMATED`) or `SourceType.SIMULATION` (`MetricPrecision.MEASURED`). Video/model failures fail loudly via `VisionError` / `VideoSourceError` / `error_message` and never silently substitute simulated vehicle counts.
2. **Metric Separation & Precision:**
   - **Unique Track IDs vs. Estimated Physical Vehicles:** `unique_track_ids_observed` counts distinct ByteTrack IDs assigned; `estimated_unique_physical_vehicles` is explicitly a tracking-ID-based proxy (not a corrected physical vehicle count) sensitive to ID switches and missed detections. Callers must **not** sum lane-level `cumulative_count` values across lanes to estimate global unique vehicles.
   - **Current Lane Occupancy (`current_occupancy_count`):** Instantaneous vehicles inside a lane ROI (includes untracked detections).
   - **Queued Vehicle Count (`queued_count`):** Tracked vehicles inside the lane's queue zone (`queue_polygon`, `queue_max_distance_px`, or full polygon) whose pixel speed stays `<= stationary_speed_px_per_sec` across observed intervals (`max_occlusion_gap_sec` guards against treating unobserved occlusion time as verified stationary dwell) for `>= min_stationary_sec`.
   - **Cumulative & Discharged Counts:** Unique tracked IDs seen inside a lane vs. directionally crossing its stop line.
   - **Rolling History vs. Full-Session Peaks:** `DensityAnalyzer` retains `deque(maxlen=history_window_size)` for charts alongside independent `SessionLanePeak` records for full-session maxima.
   - **Lane Roles & Scheduling Eligibility:** `LaneRole.INCOMING` (`scheduling_eligible=True`), `LaneRole.OUTGOING` (`False`), `LaneRole.MONITORING_ONLY` (`False`). Only eligible incoming lanes with `observation_available=True` request green time.
   - **Jain's Fairness Index:** Returns `None` for empty inputs or zero-service scenarios (`sum == 0`).

## 2. Phase 5 Scheduling Interface, Formulas & Tie-Breaking
- **Interface (`BaseScheduler.select_phase`):** Accepts `(snapshot, phases, current_phase_id, timestamp_sec, history)` and returns a `SchedulingDecision` recommendation (`selected_phase_id`, `green_duration_sec`, `candidate_scores`, `score_breakdown`, `input_metrics`, `source_type`, `metric_precision`, `reason`). Schedulers do not mutate signal lights or bypass FSM safety intervals.
- **Availability Semantics:** `aggregate_phase_demands()` distinguishes `observation_available=False` (unavailable/unobserved) from `observation_available=True, has_demand=False` (confirmed empty).
- **Algorithms:**
  1. **Fixed-Time:** Cyclic index rotation, static `fixed_green_sec` clamped to `[min_green_sec, max_green_sec]`.
  2. **FCFS:** Minimum `oldest_queued_arrival_sec`; when unavailable, falls back to longest `max_queued_wait_sec`, then `pcu_load`, then `phase_order_idx`. Green: `clamp(min_green + pcu_gain * effective_pcu, min_green, max_green)`.
  3. **Round Robin:** Deterministic circular rotation with `rr_quantum_sec` and configurable `skip_empty`, reset via `reset()`.
  4. **Priority:** Highest instantaneous `pcu_load` (strictly independent of aging and coordination).
  5. **Hybrid Adaptive:** Normalizes factors to `[0.0, 1.0]`:
     - $\tilde{D}_p = \min(1.0, \text{max\_density\_score}_p / 1.0)$
     - $\tilde{Q}_p = \min(1.0, \text{queued\_pcu}_p / 15.0)$
     - $\text{Aging}_p = \text{aging\_score}_p$ (or $\min(1.0, (W_p / W_{\max})^{\alpha})$ when `starvation.enabled`)
     - $B_p = 0$ if $O_{\text{ds}} < 0.80$ else $\min(1.0, (O_{\text{ds}} - 0.80) / 0.20)$ (when `coordination.enabled`)
     - $G_p = \min(1.0, \text{green\_wave\_bonus}_p)$ (when `coordination.enabled`)
     - $\text{Score}(p) = 0.35\tilde{D}_p + 0.25\tilde{Q}_p + 0.30\text{Aging}_p - 0.20 B_p + 0.10 G_p$
     - $T_{\text{final}} = \text{clamp}(\text{clamp}(T_{\min} + k_{\text{pcu}} \cdot \text{PCU}_p + k_w \cdot \min(W_p, W_{\max}), T_{\min}, T_{\max}) \cdot (1 - \beta B_p), T_{\min}, T_{\max})$
     - Tie-breaker: `(-score, -pcu_load, -max_queued_wait_sec, phase_order_idx)`.

## 3. Control Pipeline Data Flow (Coordination Before Scheduling)

```mermaid
flowchart LR
    OBS["LaneObservation\n(Video ROI or Simulator)"] --> DENS["Density Analyzer\n(PCU Load & Session Peaks)"]
    DENS --> STARV["Starvation Monitor\n(Phase 7: Wait & Aging)"]
    STARV --> COORD["Multi-Intersection Coordinator\n(Phase 9: Downstream Congestion & Green-Wave)"]
    COORD --> SCHED["Scheduling Engine\n(Phase 5: Fixed, FCFS, RR, Priority, Hybrid)"]
    SCHED --> FSM["Signal Controller FSM\n(Phase 6: min_green, Yellow, All-Red, Conflict Matrix)"]
```
