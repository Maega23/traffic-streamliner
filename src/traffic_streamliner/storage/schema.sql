-- Traffic Streamliner Phase 10 SQLite Relational Schema
-- Local research & simulation persistence (foreign keys enabled on every connection).
-- Note: simulation timestamps (`*_sec`) are strictly separated from UTC wall-clock (`*_utc`).

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arrival_traces (
    trace_id TEXT PRIMARY KEY,
    trace_hash TEXT NOT NULL UNIQUE,
    trace_type TEXT NOT NULL CHECK (trace_type IN ('single_intersection', 'multi_intersection')),
    scenario TEXT NOT NULL,
    seed INTEGER NOT NULL,
    duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
    vehicle_count INTEGER NOT NULL CHECK (vehicle_count >= 0),
    trace_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    run_id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL CHECK (run_type IN ('single_intersection', 'multi_intersection', 'video_analysis')),
    status TEXT NOT NULL CHECK (status IN ('CREATED', 'RUNNING', 'PAUSED', 'COMPLETED', 'STOPPED', 'FAILED')),
    algorithm TEXT NOT NULL,
    scenario TEXT NOT NULL,
    seed INTEGER NOT NULL,
    duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
    tick_dt_sec REAL NOT NULL CHECK (tick_dt_sec > 0.0),
    adaptive_decision_interval_sec REAL NOT NULL CHECK (adaptive_decision_interval_sec > 0.0),
    phase_plan TEXT NOT NULL CHECK (phase_plan IN ('4_approach', '2_phase')),
    starvation_enabled INTEGER NOT NULL CHECK (starvation_enabled IN (0, 1)),
    coordination_enabled INTEGER NOT NULL CHECK (coordination_enabled IN (0, 1)),
    spillback_aware INTEGER NOT NULL CHECK (spillback_aware IN (0, 1)),
    green_wave_enabled INTEGER NOT NULL CHECK (green_wave_enabled IN (0, 1)),
    saturation_flow_pcu_per_sec REAL NOT NULL CHECK (saturation_flow_pcu_per_sec > 0.0),
    source_type TEXT NOT NULL CHECK (source_type IN ('simulation', 'video')),
    metric_precision TEXT NOT NULL CHECK (metric_precision IN ('measured', 'estimated')),
    arrival_trace_id TEXT REFERENCES arrival_traces(trace_id) ON DELETE SET NULL,
    arrival_trace_hash TEXT,
    app_version TEXT NOT NULL,
    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
    current_sim_time_sec REAL NOT NULL DEFAULT 0.0 CHECK (current_sim_time_sec >= 0.0),
    cursor_gaps_detected INTEGER NOT NULL DEFAULT 0 CHECK (cursor_gaps_detected >= 0),
    telemetry_complete INTEGER NOT NULL DEFAULT 1 CHECK (telemetry_complete IN (0, 1)),
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    completed_at_utc TEXT,
    updated_at_utc TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS run_configurations (
    run_id TEXT PRIMARY KEY REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    effective_config_json TEXT NOT NULL,
    starvation_config_json TEXT NOT NULL,
    coordination_config_json TEXT NOT NULL,
    network_topology_json TEXT,
    lane_capacities_json TEXT NOT NULL,
    pcu_weights_json TEXT NOT NULL,
    config_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS network_intersections (
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    intersection_id TEXT NOT NULL,
    label TEXT NOT NULL,
    grid_x INTEGER,
    grid_y INTEGER,
    arrival_rates_json TEXT NOT NULL,
    PRIMARY KEY (run_id, intersection_id)
);

CREATE TABLE IF NOT EXISTS network_links (
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    link_id TEXT NOT NULL,
    from_intersection_id TEXT NOT NULL,
    from_approach TEXT NOT NULL CHECK (from_approach IN ('N', 'S', 'E', 'W')),
    to_intersection_id TEXT NOT NULL,
    to_approach TEXT NOT NULL CHECK (to_approach IN ('N', 'S', 'E', 'W')),
    transit_time_sec REAL NOT NULL CHECK (transit_time_sec > 0.0),
    capacity_pcu REAL NOT NULL CHECK (capacity_pcu > 0.0),
    PRIMARY KEY (run_id, link_id),
    FOREIGN KEY (run_id, from_intersection_id) REFERENCES network_intersections(run_id, intersection_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, to_intersection_id) REFERENCES network_intersections(run_id, intersection_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lane_observations (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    intersection_id TEXT NOT NULL,
    lane_id TEXT NOT NULL,
    approach TEXT NOT NULL CHECK (approach IN ('N', 'S', 'E', 'W', 'UNKNOWN')),
    lane_role TEXT NOT NULL,
    scheduling_eligible INTEGER NOT NULL CHECK (scheduling_eligible IN (0, 1)),
    observation_available INTEGER NOT NULL CHECK (observation_available IN (0, 1)),
    source_type TEXT NOT NULL CHECK (source_type IN ('simulation', 'video')),
    metric_precision TEXT NOT NULL CHECK (metric_precision IN ('measured', 'estimated')),
    occupancy_count INTEGER NOT NULL CHECK (occupancy_count >= 0),
    queued_count INTEGER NOT NULL CHECK (queued_count >= 0),
    overflow_count INTEGER NOT NULL DEFAULT 0 CHECK (overflow_count >= 0),
    cumulative_count INTEGER NOT NULL DEFAULT 0 CHECK (cumulative_count >= 0),
    discharged_count INTEGER NOT NULL DEFAULT 0 CHECK (discharged_count >= 0),
    pcu_load REAL NOT NULL CHECK (pcu_load >= 0.0),
    queued_pcu REAL NOT NULL CHECK (queued_pcu >= 0.0),
    overflow_pcu REAL NOT NULL DEFAULT 0.0 CHECK (overflow_pcu >= 0.0),
    density_score REAL NOT NULL CHECK (density_score >= 0.0),
    congestion_level TEXT NOT NULL,
    oldest_queued_wait_sec REAL,
    avg_queued_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (avg_queued_wait_sec >= 0.0),
    aging_score REAL NOT NULL DEFAULT 0.0 CHECK (aging_score >= 0.0 AND aging_score <= 1.0),
    starvation_triggered INTEGER NOT NULL CHECK (starvation_triggered IN (0, 1)),
    downstream_occupancy REAL NOT NULL DEFAULT 0.0 CHECK (downstream_occupancy >= 0.0),
    green_wave_bonus REAL NOT NULL DEFAULT 0.0 CHECK (green_wave_bonus >= 0.0 AND green_wave_bonus <= 1.0),
    signal_light TEXT NOT NULL,
    UNIQUE (run_id, timestamp_sec, intersection_id, lane_id)
);

CREATE TABLE IF NOT EXISTS link_observations (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    link_id TEXT NOT NULL,
    occupied_pcu REAL NOT NULL CHECK (occupied_pcu >= 0.0),
    reserved_pcu REAL NOT NULL CHECK (reserved_pcu >= 0.0),
    capacity_pcu REAL NOT NULL CHECK (capacity_pcu > 0.0),
    occupancy_ratio REAL NOT NULL CHECK (occupancy_ratio >= 0.0),
    waiting_at_downstream_pcu REAL NOT NULL DEFAULT 0.0 CHECK (waiting_at_downstream_pcu >= 0.0),
    available_receiving_pcu REAL NOT NULL DEFAULT 0.0 CHECK (available_receiving_pcu >= 0.0),
    UNIQUE (run_id, timestamp_sec, link_id)
);

CREATE TABLE IF NOT EXISTS scheduling_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    decision_seq INTEGER NOT NULL CHECK (decision_seq >= 1),
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    intersection_id TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    controller_state TEXT NOT NULL,
    current_phase_id TEXT,
    recommended_phase_id TEXT NOT NULL,
    recommended_green_sec REAL NOT NULL CHECK (recommended_green_sec >= 0.0),
    priority_score REAL NOT NULL,
    starvation_override INTEGER NOT NULL CHECK (starvation_override IN (0, 1)),
    blocked_phases_json TEXT NOT NULL,
    candidate_scores_json TEXT NOT NULL,
    score_breakdown_json TEXT NOT NULL,
    coordination_note TEXT NOT NULL,
    reason TEXT NOT NULL,
    UNIQUE (run_id, intersection_id, decision_seq)
);

CREATE TABLE IF NOT EXISTS signal_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    intersection_id TEXT NOT NULL,
    sequence_id INTEGER NOT NULL CHECK (sequence_id >= 1),
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    previous_state TEXT NOT NULL,
    next_state TEXT NOT NULL,
    previous_phase_id TEXT,
    next_phase_id TEXT,
    transition_reason TEXT NOT NULL,
    recommended_green_sec REAL,
    initial_committed_green_sec REAL,
    revised_green_target_sec REAL,
    actual_green_sec REAL,
    controller_override INTEGER NOT NULL CHECK (controller_override IN (0, 1)),
    override_reason TEXT NOT NULL,
    UNIQUE (run_id, intersection_id, sequence_id)
);

CREATE TABLE IF NOT EXISTS starvation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    intersection_id TEXT NOT NULL,
    sequence_id INTEGER NOT NULL CHECK (sequence_id >= 1),
    event_type TEXT NOT NULL,
    lane_id TEXT NOT NULL,
    approach TEXT NOT NULL,
    phase_id TEXT,
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    oldest_queued_wait_sec REAL,
    aging_score REAL NOT NULL CHECK (aging_score >= 0.0 AND aging_score <= 1.0),
    starvation_triggered INTEGER NOT NULL CHECK (starvation_triggered IN (0, 1)),
    trigger_timestamp_sec REAL,
    source_type TEXT NOT NULL CHECK (source_type IN ('simulation', 'video')),
    metric_precision TEXT NOT NULL CHECK (metric_precision IN ('measured', 'estimated')),
    blocked INTEGER NOT NULL CHECK (blocked IN (0, 1)),
    resolution_status TEXT NOT NULL,
    resolution_reason TEXT NOT NULL,
    wait_basis TEXT NOT NULL,
    UNIQUE (run_id, intersection_id, sequence_id)
);

CREATE TABLE IF NOT EXISTS coordination_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    sequence_id INTEGER NOT NULL CHECK (sequence_id >= 1),
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    intersection_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    phase_id TEXT,
    approach TEXT,
    link_id TEXT,
    occupancy_ratio REAL,
    green_wave_bonus REAL,
    detail TEXT NOT NULL,
    UNIQUE (run_id, sequence_id)
);

CREATE TABLE IF NOT EXISTS vehicle_records (
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    vehicle_id TEXT NOT NULL,
    vehicle_type TEXT NOT NULL,
    pcu_weight REAL NOT NULL CHECK (pcu_weight > 0.0),
    route_json TEXT NOT NULL,
    entry_intersection_id TEXT NOT NULL,
    entry_approach TEXT NOT NULL,
    network_entry_time_sec REAL NOT NULL CHECK (network_entry_time_sec >= 0.0),
    service_start_time_sec REAL,
    final_exit_time_sec REAL,
    total_network_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (total_network_wait_sec >= 0.0),
    accumulated_overflow_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (accumulated_overflow_wait_sec >= 0.0),
    link_end_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (link_end_wait_sec >= 0.0),
    total_transit_sec REAL NOT NULL DEFAULT 0.0 CHECK (total_transit_sec >= 0.0),
    accumulated_service_sec REAL NOT NULL DEFAULT 0.0 CHECK (accumulated_service_sec >= 0.0),
    hops_completed INTEGER NOT NULL DEFAULT 0 CHECK (hops_completed >= 0),
    status TEXT NOT NULL,
    PRIMARY KEY (run_id, vehicle_id)
);

CREATE TABLE IF NOT EXISTS vehicle_transfer_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    vehicle_id TEXT NOT NULL,
    transfer_seq INTEGER NOT NULL CHECK (transfer_seq >= 1),
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
    event_type TEXT NOT NULL CHECK (event_type IN ('external_entry', 'link_transfer_out', 'link_admit_in', 'boundary_exit')),
    from_intersection_id TEXT,
    from_approach TEXT,
    to_intersection_id TEXT,
    to_approach TEXT,
    link_id TEXT,
    FOREIGN KEY (run_id, vehicle_id) REFERENCES vehicle_records(run_id, vehicle_id) ON DELETE CASCADE,
    UNIQUE (run_id, vehicle_id, transfer_seq)
);

CREATE TABLE IF NOT EXISTS run_metrics (
    run_id TEXT PRIMARY KEY REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    summary_json TEXT NOT NULL,
    per_intersection_json TEXT NOT NULL,
    per_link_json TEXT NOT NULL,
    last_snapshot_json TEXT,
    conservation_verified INTEGER NOT NULL CHECK (conservation_verified IN (0, 1)),
    cursor_gaps_detected INTEGER NOT NULL DEFAULT 0 CHECK (cursor_gaps_detected >= 0),
    telemetry_complete INTEGER NOT NULL DEFAULT 1 CHECK (telemetry_complete IN (0, 1)),
    total_arrivals INTEGER NOT NULL DEFAULT 0 CHECK (total_arrivals >= 0),
    total_departures INTEGER NOT NULL DEFAULT 0 CHECK (total_departures >= 0),
    total_internal_transfers INTEGER NOT NULL DEFAULT 0 CHECK (total_internal_transfers >= 0),
    final_network_exits INTEGER NOT NULL DEFAULT 0 CHECK (final_network_exits >= 0),
    completed_avg_wait_sec REAL,
    observed_all_avg_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (observed_all_avg_wait_sec >= 0.0),
    throughput_vpm REAL NOT NULL DEFAULT 0.0 CHECK (throughput_vpm >= 0.0),
    peak_density REAL NOT NULL DEFAULT 0.0 CHECK (peak_density >= 0.0),
    peak_link_occupancy_ratio REAL,
    stop_bar_spillback_movement_seconds REAL NOT NULL DEFAULT 0.0 CHECK (stop_bar_spillback_movement_seconds >= 0.0),
    green_wave_recommendation_count INTEGER NOT NULL DEFAULT 0 CHECK (green_wave_recommendation_count >= 0),
    ordinary_green_link_admissions INTEGER NOT NULL DEFAULT 0 CHECK (ordinary_green_link_admissions >= 0),
    realized_green_wave_admissions INTEGER NOT NULL DEFAULT 0 CHECK (realized_green_wave_admissions >= 0),
    starvation_event_count INTEGER NOT NULL DEFAULT 0 CHECK (starvation_event_count >= 0),
    controller_override_count INTEGER NOT NULL DEFAULT 0 CHECK (controller_override_count >= 0),
    signal_transition_count INTEGER NOT NULL DEFAULT 0 CHECK (signal_transition_count >= 0),
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comparison_runs (
    comparison_id TEXT PRIMARY KEY,
    comparison_type TEXT NOT NULL,
    run_type TEXT NOT NULL CHECK (run_type IN ('single_intersection', 'multi_intersection')),
    scenario TEXT NOT NULL,
    seed INTEGER NOT NULL,
    duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
    phase_plan TEXT NOT NULL,
    arrival_trace_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('CREATED', 'RUNNING', 'COMPLETED', 'STOPPED', 'FAILED')),
    total_members INTEGER NOT NULL DEFAULT 0 CHECK (total_members >= 0),
    completed_members INTEGER NOT NULL DEFAULT 0 CHECK (completed_members >= 0),
    failed_members INTEGER NOT NULL DEFAULT 0 CHECK (failed_members >= 0),
    progress_pct REAL NOT NULL DEFAULT 0.0 CHECK (progress_pct >= 0.0 AND progress_pct <= 100.0),
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    completed_at_utc TEXT,
    updated_at_utc TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS comparison_members (
    comparison_id TEXT NOT NULL REFERENCES comparison_runs(comparison_id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    member_order INTEGER NOT NULL CHECK (member_order >= 0),
    PRIMARY KEY (comparison_id, run_id),
    UNIQUE (comparison_id, label)
);

-- Relational query indexes
CREATE INDEX IF NOT EXISTS idx_runs_status_created ON simulation_runs(status, created_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_runs_filter ON simulation_runs(run_type, algorithm, scenario, created_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_lane_obs_run_ts ON lane_observations(run_id, timestamp_sec, intersection_id, lane_id);
CREATE INDEX IF NOT EXISTS idx_link_obs_run_ts ON link_observations(run_id, timestamp_sec, link_id);
CREATE INDEX IF NOT EXISTS idx_decisions_run_ts ON scheduling_decisions(run_id, intersection_id, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_transitions_run_seq ON signal_transitions(run_id, intersection_id, sequence_id);
CREATE INDEX IF NOT EXISTS idx_starv_run_seq ON starvation_events(run_id, intersection_id, sequence_id);
CREATE INDEX IF NOT EXISTS idx_coord_run_seq ON coordination_events(run_id, sequence_id);
CREATE INDEX IF NOT EXISTS idx_vehicles_run_status ON vehicle_records(run_id, status);
CREATE INDEX IF NOT EXISTS idx_vtransfers_run_ts ON vehicle_transfer_events(run_id, timestamp_sec, vehicle_id);
CREATE INDEX IF NOT EXISTS idx_comp_members ON comparison_members(comparison_id, member_order);
