# Traffic Streamliner — SQLite Relational Schema (`storage/schema.sql`)

All tables execute under `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, and WAL journal mode (on file databases). Simulation timestamps (`*_sec`) are stored separately from wall-clock UTC audit timestamps (`*_utc`).

## 1. Entity-Relationship Overview

```mermaid
erDiagram
    arrival_traces ||--o{ simulation_runs : "shared trace_id"
    simulation_runs ||--|| run_configurations : "1:1 run_id"
    simulation_runs ||--o{ network_intersections : "1:N (run_id, intersection_id)"
    simulation_runs ||--o{ network_links : "1:N (run_id, link_id)"
    simulation_runs ||--o{ lane_observations : "1:N time series"
    simulation_runs ||--o{ link_observations : "1:N time series"
    simulation_runs ||--o{ scheduling_decisions : "1:N recommendations"
    simulation_runs ||--o{ signal_transitions : "1:N FSM audits"
    simulation_runs ||--o{ starvation_events : "1:N wait transitions"
    simulation_runs ||--o{ coordination_events : "1:N coord transitions"
    simulation_runs ||--o{ vehicle_records : "1:N vehicles"
    vehicle_records ||--o{ vehicle_transfer_events : "1:N hop audit"
    simulation_runs ||--|| run_metrics : "1:1 summary metrics"
    comparison_runs ||--o{ comparison_members : "1:N members"
    simulation_runs ||--o{ comparison_members : "member run_id"
```

## 2. Table Catalog & Constraints
1. **`schema_version`** (`version PK`, `applied_at_utc`, `description`): Tracks schema compatibility (`CURRENT_SCHEMA_VERSION = 2`) with transactional, idempotent v1 → v2 migrations preserving existing runs, events, observations, and metrics.
2. **`arrival_traces`** (`trace_id PK`, `trace_hash UNIQUE`, `trace_type`, `scenario`, `seed`, `duration_sec > 0`, `vehicle_count >= 0`, `trace_json`, `created_at_utc`): Content-deduplicated traces enabling identical-input benchmarking and reproducibility.
3. **`simulation_runs`** (`run_id PK`, `run_type CHECK`, `status CHECK`, `algorithm`, `scenario`, `seed`, `duration_sec > 0`, `tick_dt_sec > 0`, `adaptive_decision_interval_sec > 0`, `phase_plan`, booleans `starvation_enabled`, `coordination_enabled`, `spillback_aware`, `green_wave_enabled`, `saturation_flow_pcu_per_sec > 0`, `source_type CHECK ('simulation'|'video')`, `metric_precision CHECK ('measured'|'estimated')`, `arrival_trace_id FK SET NULL`, `arrival_trace_hash`, `app_version`, `schema_version`, `current_sim_time_sec`, `cursor_gaps_detected`, `telemetry_complete`, `created_at_utc`, `started_at_utc`, `completed_at_utc`, `updated_at_utc`, `error_message`).
4. **`run_configurations`** (`run_id PK/FK CASCADE`, `effective_config_json`, `starvation_config_json`, `coordination_config_json`, `network_topology_json`, `lane_capacities_json`, `pcu_weights_json`, `config_hash`).
5. **`network_intersections`** (`(run_id, intersection_id) PK`, `label`, `grid_x`, `grid_y`, `arrival_rates_json`).
6. **`network_links`** (`(run_id, link_id) PK`, `from_intersection_id`, `from_approach CHECK`, `to_intersection_id`, `to_approach CHECK`, `transit_time_sec > 0`, `capacity_pcu > 0`, composite FKs to `network_intersections`).
7. **`lane_observations`** (`observation_id PK`, `UNIQUE (run_id, timestamp_sec, intersection_id, lane_id)`): Captures `source_type`, `metric_precision`, `lane_role`, `scheduling_eligible`, `observation_available`, occupancy, queued count, overflow count, PCU loads, density, oldest queued wait, aging score, `starvation_triggered`, `downstream_occupancy`, `green_wave_bonus`, and `signal_light`.
8. **`link_observations`** (`observation_id PK`, `UNIQUE (run_id, timestamp_sec, link_id)`): Captures `occupied_pcu`, `reserved_pcu`, `capacity_pcu`, `occupancy_ratio`, `waiting_at_downstream_pcu`, and `available_receiving_pcu`.
9. **`scheduling_decisions`** (`id PK`, `UNIQUE (run_id, intersection_id, decision_seq)`): Preserves raw scheduler recommendations separately from FSM executions (`recommended_phase_id`, `recommended_green_sec`, `priority_score`, `starvation_override`, `blocked_phases_json`, `candidate_scores_json`, `score_breakdown_json`).
10. **`signal_transitions`** (`id PK`, `UNIQUE (run_id, intersection_id, sequence_id)`): Audits state transitions including `recommended_green_sec`, `initial_committed_green_sec`, `revised_green_target_sec`, `actual_green_sec`, `controller_override`, and `override_reason`.
11. **`starvation_events`** (`id PK`, `UNIQUE (run_id, intersection_id, sequence_id)`): Audits starvation lifecycle transitions preserving `source_type`, `metric_precision`, `wait_basis`, `resolution_status`, and `resolution_reason`.
12. **`coordination_events`** (`id PK`, `UNIQUE (run_id, sequence_id)`): Audits downstream blockage triggers/clearances and green-wave recommendations.
13. **`vehicle_records`** (`(run_id, vehicle_id) PK`): Scopes vehicle records inside each run; tracks entry, service start, final exit, `total_network_wait_sec`, `accumulated_overflow_wait_sec`, `link_end_wait_sec`, `total_transit_sec`, `accumulated_service_sec`, `hops_completed`, and `status`.
14. **`vehicle_transfer_events`** (`id PK`, `UNIQUE (run_id, vehicle_id, transfer_seq)`, FK CASCADE `(run_id, vehicle_id)`): Distinguishes `external_entry`, `link_transfer_out`, `link_admit_in`, and `boundary_exit`.
15. **`run_metrics`** (`run_id PK/FK CASCADE`): Persists final summary JSON, per-intersection JSON, per-link peak JSON, `last_snapshot_json`, `conservation_verified`, `cursor_gaps_detected`, `telemetry_complete`, counts, wait averages, spillback movement-seconds, `green_wave_recommendation_count`, `ordinary_green_link_admissions`, `realized_green_wave_admissions`, and event totals.
16. **`comparison_runs` & `comparison_members`**: Persists asynchronous identical-trace comparison lifecycle (`CREATED`, `RUNNING`, `COMPLETED`, `STOPPED`, `FAILED`), `total_members`, `completed_members`, `failed_members`, `progress_pct`, `arrival_trace_hash`, and `config_json` joined cleanly to member `run_id` records.

## 3. Indexes & Data Retention
- Indexes cover `simulation_runs(status, created_at_utc DESC)`, `(run_type, algorithm, scenario, created_at_utc DESC)`, time-series lookups on `(run_id, timestamp_sec, ...)`, sequence pagination on transitions/starvation/coordination events, vehicle status filtering, and comparison membership ordering.
- Deleting a run via `DELETE /api/v1/runs/{run_id}` uses `ON DELETE CASCADE` to clean up all scoped observations, decisions, events, vehicles, transfers, metrics, and comparison member references cleanly.

## 4. Schema Migrations (`v1 -> v2`)
- `CURRENT_SCHEMA_VERSION = 2` upgrades both original Phase 10 `v1` databases and intermediate `v1` databases already holding corrected columns.
- Column additions (`simulation_runs.cursor_gaps_detected`, `simulation_runs.telemetry_complete`, `run_metrics.last_snapshot_json`, `run_metrics.cursor_gaps_detected`, `run_metrics.telemetry_complete`, `run_metrics.ordinary_green_link_admissions`) inspect `PRAGMA table_info` first so repeated runs remain idempotent.
- When `comparison_runs` lacks async progress columns or `'STOPPED'` in its status `CHECK` constraint, `v1 -> v2` safely preserves existing `comparison_runs` (mapping legacy `'PARTIAL'` to `'FAILED'`) and `comparison_members` rows while rebuilding the table inside the migration transaction.
- Every migration executes atomically (`BEGIN IMMEDIATE ... COMMIT` with full `ROLLBACK` on error), preserves existing databases on failure, runs `PRAGMA foreign_key_check`, and rejects newer unknown schema versions cleanly.
