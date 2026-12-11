# Traffic Streamliner — Architecture & Data Flow

## 1. Architectural Separation & Data Provenance
1. **Data Sources (`vision/` and `simulation/`):** Tagged strictly with `SourceType.VIDEO` (`MetricPrecision.ESTIMATED`) or `SourceType.SIMULATION` (`MetricPrecision.MEASURED`). Video/model failures fail loudly via `VisionError` / `VideoSourceError` / `error_message` and never silently substitute simulated vehicle counts.
2. **Metric Separation & Precision:**
   - **Unique Track IDs vs. Estimated Physical Vehicles:** In video mode, `unique_track_ids_observed` counts distinct ByteTrack IDs assigned; `estimated_unique_physical_vehicles` is explicitly documented as an estimate subject to overcounting (ID switches) and undercounting (missed detections / occlusions).
   - **Current Lane Occupancy (`current_occupancy_count`):** Instantaneous vehicles inside a lane ROI (includes untracked detections).
   - **Queued Vehicle Count (`queued_count`):** Tracked vehicles inside a lane ROI whose pixel speed stays `<= stationary_speed_px_per_sec` for at least `min_stationary_sec`. Untracked (`track_id=None`) detections are excluded.
   - **Cumulative Vehicle Count (`cumulative_count`):** Distinct tracked IDs observed inside a lane ROI over the session.
   - **Discharged Count (`discharged_count`) & Throughput (`throughput_vpm`):** Distinct tracked IDs crossing a lane's stop line in the forward discharge direction (guarded against reverse jitter and duplicate recounts).
   - **Queued Waiting Time (`queued_wait_time_sec`)** vs. **Total Arrival-to-Departure Travel Time (`total_travel_time_sec`):** Queued wait measures time spent stopped/waiting behind the stop line; total travel time measures full segment traversal.
   - **Jain's Fairness Index:** Returns `None` for empty inputs or zero-service scenarios (`sum == 0`) so complete inactivity/gridlock is never reported as 100% fairness.

## 2. Vision & Density Pipeline Details (Phases 3–4)
- **Temporal Class Stabilization:** `TemporalClassStabilizer` aggregates recent `(raw_vehicle_type, confidence)` observations per `track_id` via confidence-weighted voting while preserving `raw_vehicle_type` on `VehicleDetection`.
- **Lane Geometry & Deterministic Assignment:** `load_lane_roi_config()` validates frame bounds, non-degenerate polygon area, valid approach IDs (`N`, `S`, `E`, `W`), stop-line endpoints, and pairwise polygon overlap masks (`max_lane_overlap_ratio`). Each vehicle's configured anchor (`bottom_center` for perspective cameras; `center` for overhead views) is assigned to at most one lane (tie-breaker: nearest centroid, then sorted `lane_id`).
- **Pixel-Space Motion Limitations:** Pixel speed (`px/s`) is uncalibrated and varies with perspective foreshortening, camera elevation, and input resolution; thresholds in `vision.lane_analysis` must be tuned per camera view.
- **Oversaturated Density Preservation:** `DensityAnalyzer` computes `density_score = pcu_load / capacity_pcu` without capping at `1.0`, exposing oversaturation directly; future schedulers normalize separately via `scheduling.hybrid.normalization`.

## 3. Control Pipeline Data Flow (Coordination Before Scheduling)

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

## 4. Signal Phase Plans & Safety Invariants
- **Default (`4_approach`):** `PHASE_N`, `PHASE_S`, `PHASE_E`, `PHASE_W` (each approach scheduled independently; mutually conflicting).
- **Optional (`2_phase`):** `PHASE_NS` (`N`, `S`) and `PHASE_EW` (`E`, `W`), strictly requiring exact opposing pairs.
- **Safe Starvation Trigger:** `max_wait_sec` acts as a priority trigger (`safe_priority_trigger`). The FSM still completes `min_green_sec`, `yellow_sec`, and `all_red_sec`, and verifies `conflicting_phases` before switching.
