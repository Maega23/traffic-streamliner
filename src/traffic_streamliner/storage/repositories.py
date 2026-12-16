"""Repository layer separating SQLite SQL queries from Flask routes and simulation logic."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from traffic_streamliner.storage.database import DatabaseManager, compute_content_hash
from traffic_streamliner.storage.migrations import utc_now_iso


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {k: row[k] for k in row.keys()}


class TrafficRepository:
    """Parameterized, idempotent SQLite persistence operations scoped strictly by `run_id`."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    @property
    def db(self) -> DatabaseManager:
        return self._db

    # ------------------------------------------------------------------
    # Arrival Traces
    # ------------------------------------------------------------------
    def save_arrival_trace(
        self,
        *,
        trace_id: str,
        trace_type: str,
        scenario: str,
        seed: int,
        duration_sec: float,
        vehicle_count: int,
        trace_payload: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Persist canonical arrival trace idempotently by content hash.

        Returns `(resolved_trace_id, trace_hash)`.
        """
        trace_hash = compute_content_hash(trace_payload)
        trace_json = json.dumps(trace_payload, separators=(",", ":"), ensure_ascii=True)
        now_utc = utc_now_iso()
        with self._db.transaction(write=True) as conn:
            existing = conn.execute(
                "SELECT trace_id FROM arrival_traces WHERE trace_hash = ?",
                (trace_hash,),
            ).fetchone()
            if existing is not None:
                return str(existing["trace_id"]), trace_hash
            conn.execute(
                """
                INSERT INTO arrival_traces (
                    trace_id, trace_hash, trace_type, scenario, seed,
                    duration_sec, vehicle_count, trace_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    trace_hash,
                    trace_type,
                    scenario,
                    int(seed),
                    float(duration_sec),
                    int(vehicle_count),
                    trace_json,
                    now_utc,
                ),
            )
            return trace_id, trace_hash

    def get_arrival_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        with self._db.transaction(write=False) as conn:
            row = conn.execute("SELECT * FROM arrival_traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                return None
            out = _row_to_dict(row)
            out["trace_payload"] = json.loads(out.pop("trace_json"))
            return out

    # ------------------------------------------------------------------
    # Simulation Runs & Configurations
    # ------------------------------------------------------------------
    def create_run(
        self,
        *,
        run_id: str,
        run_type: str,
        status: str,
        algorithm: str,
        scenario: str,
        seed: int,
        duration_sec: float,
        tick_dt_sec: float,
        adaptive_decision_interval_sec: float,
        phase_plan: str,
        starvation_enabled: bool,
        coordination_enabled: bool,
        spillback_aware: bool,
        green_wave_enabled: bool,
        saturation_flow_pcu_per_sec: float,
        source_type: str,
        metric_precision: str,
        arrival_trace_id: Optional[str],
        arrival_trace_hash: Optional[str],
        app_version: str,
        effective_config: Dict[str, Any],
        starvation_config: Dict[str, Any],
        coordination_config: Dict[str, Any],
        lane_capacities: Dict[str, Any],
        pcu_weights: Dict[str, Any],
        network_topology: Optional[Dict[str, Any]] = None,
        intersections: Optional[Sequence[Dict[str, Any]]] = None,
        links: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Atomically insert `simulation_runs`, `run_configurations`, and optional network graph."""
        now_utc = utc_now_iso()
        cfg_hash = compute_content_hash(effective_config)
        with self._db.transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO simulation_runs (
                    run_id, run_type, status, algorithm, scenario, seed,
                    duration_sec, tick_dt_sec, adaptive_decision_interval_sec,
                    phase_plan, starvation_enabled, coordination_enabled,
                    spillback_aware, green_wave_enabled, saturation_flow_pcu_per_sec,
                    source_type, metric_precision, arrival_trace_id, arrival_trace_hash,
                    app_version, schema_version, current_sim_time_sec,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, ?)
                """,
                (
                    run_id,
                    run_type,
                    status,
                    algorithm,
                    scenario,
                    int(seed),
                    float(duration_sec),
                    float(tick_dt_sec),
                    float(adaptive_decision_interval_sec),
                    phase_plan,
                    1 if starvation_enabled else 0,
                    1 if coordination_enabled else 0,
                    1 if spillback_aware else 0,
                    1 if green_wave_enabled else 0,
                    float(saturation_flow_pcu_per_sec),
                    source_type,
                    metric_precision,
                    arrival_trace_id,
                    arrival_trace_hash,
                    app_version,
                    self._db.schema_version,
                    now_utc,
                    now_utc,
                ),
            )
            conn.execute(
                """
                INSERT INTO run_configurations (
                    run_id, effective_config_json, starvation_config_json,
                    coordination_config_json, network_topology_json,
                    lane_capacities_json, pcu_weights_json, config_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    json.dumps(effective_config, sort_keys=True, ensure_ascii=True),
                    json.dumps(starvation_config, sort_keys=True, ensure_ascii=True),
                    json.dumps(coordination_config, sort_keys=True, ensure_ascii=True),
                    json.dumps(network_topology, sort_keys=True, ensure_ascii=True)
                    if network_topology is not None
                    else None,
                    json.dumps(lane_capacities, sort_keys=True, ensure_ascii=True),
                    json.dumps(pcu_weights, sort_keys=True, ensure_ascii=True),
                    cfg_hash,
                ),
            )
            if intersections:
                conn.executemany(
                    """
                    INSERT INTO network_intersections (
                        run_id, intersection_id, label, grid_x, grid_y, arrival_rates_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            str(node["intersection_id"]),
                            str(node["label"]),
                            node.get("grid_x"),
                            node.get("grid_y"),
                            json.dumps(node.get("arrival_rates_vpm", {}), sort_keys=True),
                        )
                        for node in intersections
                    ],
                )
            if links:
                conn.executemany(
                    """
                    INSERT INTO network_links (
                        run_id, link_id, from_intersection_id, from_approach,
                        to_intersection_id, to_approach, transit_time_sec, capacity_pcu
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            str(lk["link_id"]),
                            str(lk["from_id"]),
                            str(lk["from_approach"]),
                            str(lk["to_id"]),
                            str(lk["to_approach"]),
                            float(lk["transit_time_sec"]),
                            float(lk["capacity_pcu"]),
                        )
                        for lk in links
                    ],
                )
        return self.get_run(run_id) or {}

    def update_run_status(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        current_sim_time_sec: Optional[float] = None,
        started_at_utc: Optional[str] = None,
        completed_at_utc: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        clauses: List[str] = ["updated_at_utc = ?"]
        params: List[Any] = [utc_now_iso()]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if current_sim_time_sec is not None:
            clauses.append("current_sim_time_sec = ?")
            params.append(float(current_sim_time_sec))
        if started_at_utc is not None:
            clauses.append("started_at_utc = COALESCE(started_at_utc, ?)")
            params.append(started_at_utc)
        if completed_at_utc is not None:
            clauses.append("completed_at_utc = ?")
            params.append(completed_at_utc)
        if error_message is not None:
            clauses.append("error_message = ?")
            params.append(error_message)
        params.append(run_id)
        with self._db.transaction(write=True) as conn:
            conn.execute(
                f"UPDATE simulation_runs SET {', '.join(clauses)} WHERE run_id = ?",
                tuple(params),
            )

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._db.transaction(write=False) as conn:
            row = conn.execute("SELECT * FROM simulation_runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            out = _row_to_dict(row)
            for bkey in ("starvation_enabled", "coordination_enabled", "spillback_aware", "green_wave_enabled"):
                out[bkey] = bool(out[bkey])

            cfg_row = conn.execute("SELECT * FROM run_configurations WHERE run_id = ?", (run_id,)).fetchone()
            if cfg_row is not None:
                out["configuration"] = {
                    "config_hash": cfg_row["config_hash"],
                    "effective_config": json.loads(cfg_row["effective_config_json"]),
                    "starvation_config": json.loads(cfg_row["starvation_config_json"]),
                    "coordination_config": json.loads(cfg_row["coordination_config_json"]),
                    "lane_capacities": json.loads(cfg_row["lane_capacities_json"]),
                    "pcu_weights": json.loads(cfg_row["pcu_weights_json"]),
                    "network_topology": (
                        json.loads(cfg_row["network_topology_json"])
                        if cfg_row["network_topology_json"] is not None
                        else None
                    ),
                }

            node_rows = conn.execute(
                "SELECT * FROM network_intersections WHERE run_id = ? ORDER BY intersection_id",
                (run_id,),
            ).fetchall()
            if node_rows:
                out["network_intersections"] = [
                    {
                        "intersection_id": r["intersection_id"],
                        "label": r["label"],
                        "grid_pos": [r["grid_x"], r["grid_y"]] if r["grid_x"] is not None else None,
                        "arrival_rates_vpm": json.loads(r["arrival_rates_json"]),
                    }
                    for r in node_rows
                ]
                link_rows = conn.execute(
                    "SELECT * FROM network_links WHERE run_id = ? ORDER BY link_id",
                    (run_id,),
                ).fetchall()
                out["network_links"] = [_row_to_dict(r) for r in link_rows]

            met_row = conn.execute("SELECT * FROM run_metrics WHERE run_id = ?", (run_id,)).fetchone()
            if met_row is not None:
                out["metrics"] = {
                    "summary": json.loads(met_row["summary_json"]),
                    "per_intersection": json.loads(met_row["per_intersection_json"]),
                    "per_link": json.loads(met_row["per_link_json"]),
                    "conservation_verified": bool(met_row["conservation_verified"]),
                }
            return out

    def list_runs(
        self,
        *,
        run_type: Optional[str] = None,
        algorithm: Optional[str] = None,
        scenario: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        where: List[str] = []
        params: List[Any] = []
        if run_type is not None:
            where.append("run_type = ?")
            params.append(run_type)
        if algorithm is not None:
            where.append("algorithm = ?")
            params.append(algorithm)
        if scenario is not None:
            where.append("scenario = ?")
            params.append(scenario)
        if status is not None:
            where.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self._db.transaction(write=False) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM simulation_runs {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT r.*, rm.conservation_verified, rm.throughput_vpm, rm.completed_avg_wait_sec,
                       rm.observed_all_avg_wait_sec, rm.final_network_exits
                FROM simulation_runs r
                LEFT JOIN run_metrics rm ON rm.run_id = r.run_id
                {where_sql}
                ORDER BY r.created_at_utc DESC, r.run_id DESC
                LIMIT ? OFFSET ?
                """,
                tuple(params + [int(limit), int(offset)]),
            ).fetchall()
            items: List[Dict[str, Any]] = []
            for row in rows:
                d = _row_to_dict(row)
                for bkey in ("starvation_enabled", "coordination_enabled", "spillback_aware", "green_wave_enabled"):
                    d[bkey] = bool(d[bkey])
                if d.get("conservation_verified") is not None:
                    d["conservation_verified"] = bool(d["conservation_verified"])
                items.append(d)
        return {"total": total, "limit": int(limit), "offset": int(offset), "items": items}

    def delete_run(self, run_id: str) -> bool:
        """Delete run and cascade all scoped child tables (`ON DELETE CASCADE`)."""
        with self._db.transaction(write=True) as conn:
            cur = conn.execute("DELETE FROM simulation_runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Observations & Events (Idempotent Batch Inserts)
    # ------------------------------------------------------------------
    def record_observations_batch(
        self,
        run_id: str,
        *,
        lane_rows: Sequence[Tuple[Any, ...]] = (),
        link_rows: Sequence[Tuple[Any, ...]] = (),
    ) -> None:
        if not lane_rows and not link_rows:
            return
        with self._db.transaction(write=True) as conn:
            if lane_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO lane_observations (
                        run_id, timestamp_sec, intersection_id, lane_id, approach,
                        lane_role, scheduling_eligible, observation_available,
                        source_type, metric_precision, occupancy_count, queued_count,
                        overflow_count, cumulative_count, discharged_count, pcu_load,
                        queued_pcu, overflow_pcu, density_score, congestion_level,
                        oldest_queued_wait_sec, avg_queued_wait_sec, aging_score,
                        starvation_triggered, downstream_occupancy, green_wave_bonus, signal_light
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    lane_rows,
                )
            if link_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO link_observations (
                        run_id, timestamp_sec, link_id, occupied_pcu, reserved_pcu,
                        capacity_pcu, occupancy_ratio, waiting_at_downstream_pcu,
                        available_receiving_pcu
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    link_rows,
                )

    def record_scheduling_decisions_batch(self, rows: Sequence[Tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._db.transaction(write=True) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO scheduling_decisions (
                    run_id, decision_seq, timestamp_sec, intersection_id, algorithm,
                    controller_state, current_phase_id, recommended_phase_id,
                    recommended_green_sec, priority_score, starvation_override,
                    blocked_phases_json, candidate_scores_json, score_breakdown_json,
                    coordination_note, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def record_signal_transitions_batch(self, rows: Sequence[Tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._db.transaction(write=True) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO signal_transitions (
                    run_id, intersection_id, sequence_id, timestamp_sec,
                    previous_state, next_state, previous_phase_id, next_phase_id,
                    transition_reason, recommended_green_sec, initial_committed_green_sec,
                    revised_green_target_sec, actual_green_sec,
                    controller_override, override_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def record_starvation_events_batch(self, rows: Sequence[Tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._db.transaction(write=True) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO starvation_events (
                    run_id, intersection_id, sequence_id, event_type, lane_id, approach,
                    phase_id, timestamp_sec, oldest_queued_wait_sec, aging_score,
                    starvation_triggered, trigger_timestamp_sec, source_type,
                    metric_precision, blocked, resolution_status, resolution_reason, wait_basis
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def record_coordination_events_batch(self, rows: Sequence[Tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._db.transaction(write=True) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO coordination_events (
                    run_id, sequence_id, timestamp_sec, intersection_id, event_type,
                    phase_id, approach, link_id, occupancy_ratio, green_wave_bonus, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def persist_vehicles_and_transfers(
        self,
        *,
        vehicle_rows: Sequence[Tuple[Any, ...]],
        transfer_rows: Sequence[Tuple[Any, ...]],
    ) -> None:
        if not vehicle_rows and not transfer_rows:
            return
        with self._db.transaction(write=True) as conn:
            if vehicle_rows:
                conn.executemany(
                    """
                    INSERT INTO vehicle_records (
                        run_id, vehicle_id, vehicle_type, pcu_weight, route_json,
                        entry_intersection_id, entry_approach, network_entry_time_sec,
                        service_start_time_sec, final_exit_time_sec, total_network_wait_sec,
                        accumulated_overflow_wait_sec, link_end_wait_sec, total_transit_sec,
                        accumulated_service_sec, hops_completed, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, vehicle_id) DO UPDATE SET
                        service_start_time_sec = excluded.service_start_time_sec,
                        final_exit_time_sec = excluded.final_exit_time_sec,
                        total_network_wait_sec = excluded.total_network_wait_sec,
                        accumulated_overflow_wait_sec = excluded.accumulated_overflow_wait_sec,
                        link_end_wait_sec = excluded.link_end_wait_sec,
                        total_transit_sec = excluded.total_transit_sec,
                        accumulated_service_sec = excluded.accumulated_service_sec,
                        hops_completed = excluded.hops_completed,
                        status = excluded.status
                    """,
                    vehicle_rows,
                )
            if transfer_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO vehicle_transfer_events (
                        run_id, vehicle_id, transfer_seq, timestamp_sec, event_type,
                        from_intersection_id, from_approach, to_intersection_id, to_approach, link_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    transfer_rows,
                )

    def save_run_metrics(
        self,
        *,
        run_id: str,
        summary: Dict[str, Any],
        per_intersection: Dict[str, Any],
        per_link: Dict[str, Any],
        conservation_verified: bool,
        total_arrivals: int,
        total_departures: int,
        total_internal_transfers: int,
        final_network_exits: int,
        completed_avg_wait_sec: Optional[float],
        observed_all_avg_wait_sec: float,
        throughput_vpm: float,
        peak_density: float,
        peak_link_occupancy_ratio: Optional[float],
        stop_bar_spillback_movement_seconds: float,
        green_wave_recommendation_count: int,
        realized_green_wave_admissions: int,
        starvation_event_count: int,
        controller_override_count: int,
        signal_transition_count: int,
    ) -> None:
        now_utc = utc_now_iso()
        with self._db.transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO run_metrics (
                    run_id, summary_json, per_intersection_json, per_link_json,
                    conservation_verified, total_arrivals, total_departures,
                    total_internal_transfers, final_network_exits,
                    completed_avg_wait_sec, observed_all_avg_wait_sec,
                    throughput_vpm, peak_density, peak_link_occupancy_ratio,
                    stop_bar_spillback_movement_seconds, green_wave_recommendation_count,
                    realized_green_wave_admissions, starvation_event_count,
                    controller_override_count, signal_transition_count, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    summary_json = excluded.summary_json,
                    per_intersection_json = excluded.per_intersection_json,
                    per_link_json = excluded.per_link_json,
                    conservation_verified = excluded.conservation_verified,
                    total_arrivals = excluded.total_arrivals,
                    total_departures = excluded.total_departures,
                    total_internal_transfers = excluded.total_internal_transfers,
                    final_network_exits = excluded.final_network_exits,
                    completed_avg_wait_sec = excluded.completed_avg_wait_sec,
                    observed_all_avg_wait_sec = excluded.observed_all_avg_wait_sec,
                    throughput_vpm = excluded.throughput_vpm,
                    peak_density = excluded.peak_density,
                    peak_link_occupancy_ratio = excluded.peak_link_occupancy_ratio,
                    stop_bar_spillback_movement_seconds = excluded.stop_bar_spillback_movement_seconds,
                    green_wave_recommendation_count = excluded.green_wave_recommendation_count,
                    realized_green_wave_admissions = excluded.realized_green_wave_admissions,
                    starvation_event_count = excluded.starvation_event_count,
                    controller_override_count = excluded.controller_override_count,
                    signal_transition_count = excluded.signal_transition_count,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    run_id,
                    json.dumps(summary, sort_keys=True, ensure_ascii=True),
                    json.dumps(per_intersection, sort_keys=True, ensure_ascii=True),
                    json.dumps(per_link, sort_keys=True, ensure_ascii=True),
                    1 if conservation_verified else 0,
                    int(total_arrivals),
                    int(total_departures),
                    int(total_internal_transfers),
                    int(final_network_exits),
                    completed_avg_wait_sec,
                    float(observed_all_avg_wait_sec),
                    float(throughput_vpm),
                    float(peak_density),
                    peak_link_occupancy_ratio,
                    float(stop_bar_spillback_movement_seconds),
                    int(green_wave_recommendation_count),
                    int(realized_green_wave_admissions),
                    int(starvation_event_count),
                    int(controller_override_count),
                    int(signal_transition_count),
                    now_utc,
                ),
            )

    # ------------------------------------------------------------------
    # Paginated & Filtered Queries
    # ------------------------------------------------------------------
    def _paginated_query(
        self,
        table: str,
        order_by: str,
        *,
        run_id: str,
        intersection_id: Optional[str] = None,
        lane_id: Optional[str] = None,
        link_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
        extra_filters: Optional[List[Tuple[str, Any]]] = None,
    ) -> Dict[str, Any]:
        where = ["run_id = ?"]
        params: List[Any] = [run_id]
        if intersection_id is not None:
            where.append("intersection_id = ?")
            params.append(intersection_id)
        if lane_id is not None:
            where.append("lane_id = ?")
            params.append(lane_id)
        if link_id is not None:
            where.append("link_id = ?")
            params.append(link_id)
        if start_sec is not None:
            where.append("timestamp_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            where.append("timestamp_sec <= ?")
            params.append(float(end_sec))
        if extra_filters:
            for expr, val in extra_filters:
                where.append(expr)
                params.append(val)
        wsql = f"WHERE {' AND '.join(where)}"
        with self._db.transaction(write=False) as conn:
            cnt = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table} {wsql}", tuple(params)).fetchone()
            total = int(cnt["cnt"]) if cnt else 0
            rows = conn.execute(
                f"SELECT * FROM {table} {wsql} ORDER BY {order_by} LIMIT ? OFFSET ?",
                tuple(params + [int(limit), int(offset)]),
            ).fetchall()
            items = [_row_to_dict(r) for r in rows]
        return {"total": total, "limit": int(limit), "offset": int(offset), "items": items}

    def query_lane_observations(
        self,
        run_id: str,
        *,
        intersection_id: Optional[str] = None,
        lane_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        res = self._paginated_query(
            "lane_observations",
            "timestamp_sec ASC, intersection_id ASC, lane_id ASC",
            run_id=run_id,
            intersection_id=intersection_id,
            lane_id=lane_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
        for it in res["items"]:
            for b in ("scheduling_eligible", "observation_available", "starvation_triggered"):
                it[b] = bool(it[b])
        return res

    def query_link_observations(
        self,
        run_id: str,
        *,
        link_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self._paginated_query(
            "link_observations",
            "timestamp_sec ASC, link_id ASC",
            run_id=run_id,
            link_id=link_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )

    def query_signal_transitions(
        self,
        run_id: str,
        *,
        intersection_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        res = self._paginated_query(
            "signal_transitions",
            "timestamp_sec ASC, intersection_id ASC, sequence_id ASC",
            run_id=run_id,
            intersection_id=intersection_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
        for it in res["items"]:
            it["controller_override"] = bool(it["controller_override"])
        return res

    def query_scheduling_decisions(
        self,
        run_id: str,
        *,
        intersection_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        res = self._paginated_query(
            "scheduling_decisions",
            "timestamp_sec ASC, intersection_id ASC, decision_seq ASC",
            run_id=run_id,
            intersection_id=intersection_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
        for it in res["items"]:
            it["starvation_override"] = bool(it["starvation_override"])
            it["blocked_phases"] = json.loads(it.pop("blocked_phases_json"))
            it["candidate_scores"] = json.loads(it.pop("candidate_scores_json"))
            it["score_breakdown"] = json.loads(it.pop("score_breakdown_json"))
        return res

    def query_starvation_events(
        self,
        run_id: str,
        *,
        intersection_id: Optional[str] = None,
        lane_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        res = self._paginated_query(
            "starvation_events",
            "timestamp_sec ASC, intersection_id ASC, sequence_id ASC",
            run_id=run_id,
            intersection_id=intersection_id,
            lane_id=lane_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
        for it in res["items"]:
            it["starvation_triggered"] = bool(it["starvation_triggered"])
            it["blocked"] = bool(it["blocked"])
        return res

    def query_coordination_events(
        self,
        run_id: str,
        *,
        intersection_id: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self._paginated_query(
            "coordination_events",
            "timestamp_sec ASC, sequence_id ASC",
            run_id=run_id,
            intersection_id=intersection_id,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )

    def query_vehicles(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        where = ["run_id = ?"]
        params: List[Any] = [run_id]
        if status is not None:
            where.append("status = ?")
            params.append(status)
        wsql = f"WHERE {' AND '.join(where)}"
        with self._db.transaction(write=False) as conn:
            cnt = conn.execute(f"SELECT COUNT(*) AS cnt FROM vehicle_records {wsql}", tuple(params)).fetchone()
            total = int(cnt["cnt"]) if cnt else 0
            rows = conn.execute(
                f"SELECT * FROM vehicle_records {wsql} ORDER BY network_entry_time_sec ASC, vehicle_id ASC LIMIT ? OFFSET ?",
                tuple(params + [int(limit), int(offset)]),
            ).fetchall()
            items = []
            for r in rows:
                d = _row_to_dict(r)
                d["route"] = json.loads(d.pop("route_json"))
                items.append(d)
        return {"total": total, "limit": int(limit), "offset": int(offset), "items": items}

    def query_vehicle_transfers(
        self,
        run_id: str,
        *,
        vehicle_id: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> Dict[str, Any]:
        extra = [("vehicle_id = ?", vehicle_id)] if vehicle_id is not None else None
        return self._paginated_query(
            "vehicle_transfer_events",
            "timestamp_sec ASC, vehicle_id ASC, transfer_seq ASC",
            run_id=run_id,
            limit=limit,
            offset=offset,
            extra_filters=extra,
        )

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------
    def create_comparison(
        self,
        *,
        comparison_id: str,
        comparison_type: str,
        run_type: str,
        scenario: str,
        seed: int,
        duration_sec: float,
        phase_plan: str,
        arrival_trace_hash: str,
        config: Dict[str, Any],
        status: str = "RUNNING",
    ) -> None:
        with self._db.transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO comparison_runs (
                    comparison_id, comparison_type, run_type, scenario, seed,
                    duration_sec, phase_plan, arrival_trace_hash, config_json,
                    status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comparison_id,
                    comparison_type,
                    run_type,
                    scenario,
                    int(seed),
                    float(duration_sec),
                    phase_plan,
                    arrival_trace_hash,
                    json.dumps(config, sort_keys=True, ensure_ascii=True),
                    status,
                    utc_now_iso(),
                ),
            )

    def add_comparison_member(self, *, comparison_id: str, run_id: str, label: str, member_order: int) -> None:
        with self._db.transaction(write=True) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO comparison_members (comparison_id, run_id, label, member_order)
                VALUES (?, ?, ?, ?)
                """,
                (comparison_id, run_id, label, int(member_order)),
            )

    def update_comparison_status(self, comparison_id: str, status: str) -> None:
        with self._db.transaction(write=True) as conn:
            conn.execute(
                "UPDATE comparison_runs SET status = ? WHERE comparison_id = ?",
                (status, comparison_id),
            )

    def get_comparison(self, comparison_id: str) -> Optional[Dict[str, Any]]:
        with self._db.transaction(write=False) as conn:
            comp = conn.execute(
                "SELECT * FROM comparison_runs WHERE comparison_id = ?",
                (comparison_id,),
            ).fetchone()
            if comp is None:
                return None
            out = _row_to_dict(comp)
            out["config"] = json.loads(out.pop("config_json"))
            members = conn.execute(
                """
                SELECT cm.label, cm.member_order, sr.run_id, sr.algorithm, sr.status,
                       sr.starvation_enabled, sr.coordination_enabled, sr.spillback_aware,
                       sr.green_wave_enabled, sr.source_type, sr.metric_precision,
                       rm.summary_json, rm.conservation_verified
                FROM comparison_members cm
                JOIN simulation_runs sr ON sr.run_id = cm.run_id
                LEFT JOIN run_metrics rm ON rm.run_id = cm.run_id
                WHERE cm.comparison_id = ?
                ORDER BY cm.member_order ASC
                """,
                (comparison_id,),
            ).fetchall()
            out["members"] = []
            for m in members:
                d = _row_to_dict(m)
                for b in ("starvation_enabled", "coordination_enabled", "spillback_aware", "green_wave_enabled"):
                    d[b] = bool(d[b])
                if d.get("conservation_verified") is not None:
                    d["conservation_verified"] = bool(d["conservation_verified"])
                d["metrics"] = json.loads(d.pop("summary_json")) if d.get("summary_json") else None
                out["members"].append(d)
            return out

    # ------------------------------------------------------------------
    # Video Provenance Boundary (Section 14)
    # ------------------------------------------------------------------
    def record_video_lane_observations(
        self,
        *,
        run_id: str,
        intersection_id: str,
        observations: Sequence[Any],  # LaneObservation | LaneState objects with SourceType.VIDEO
    ) -> int:
        """Persist externally produced VIDEO/ESTIMATED observations strictly preserving provenance."""
        rows: List[Tuple[Any, ...]] = []
        for ob in observations:
            src = getattr(getattr(ob, "source_type", None), "value", str(getattr(ob, "source_type", "video")))
            prec = getattr(getattr(ob, "metric_precision", None), "value", str(getattr(ob, "metric_precision", "estimated")))
            if src != "video" or prec != "estimated":
                raise ValueError(
                    f"Video persistence endpoint requires source_type='video' and metric_precision='estimated', got {src}/{prec}"
                )
            role = getattr(getattr(ob, "lane_role", None), "value", str(getattr(ob, "lane_role", "incoming")))
            cong = getattr(getattr(ob, "congestion_level", None), "value", str(getattr(ob, "congestion_level", "low")))
            occ = int(getattr(ob, "occupancy_count", getattr(ob, "current_occupancy_count", 0)))
            rows.append(
                (
                    run_id,
                    float(ob.timestamp_sec),
                    intersection_id,
                    str(ob.lane_id),
                    str(ob.approach),
                    role,
                    1 if bool(getattr(ob, "scheduling_eligible", True)) else 0,
                    1 if bool(getattr(ob, "observation_available", True)) else 0,
                    "video",
                    "estimated",
                    occ,
                    int(getattr(ob, "queued_count", 0)),
                    int(getattr(ob, "overflow_count", 0)),
                    int(getattr(ob, "cumulative_count", 0)),
                    int(getattr(ob, "discharged_count", 0)),
                    float(getattr(ob, "pcu_load", 0.0)),
                    float(getattr(ob, "queued_pcu", 0.0)),
                    float(getattr(ob, "overflow_pcu", 0.0)),
                    float(getattr(ob, "density_score", 0.0)),
                    cong,
                    getattr(ob, "estimated_max_queued_wait_sec", getattr(ob, "oldest_queued_wait_sec", None)),
                    float(getattr(ob, "estimated_wait_sec", getattr(ob, "queued_wait_time_sec", 0.0))),
                    float(getattr(ob, "aging_score", 0.0)),
                    1 if bool(getattr(ob, "starvation_triggered", False)) else 0,
                    float(getattr(ob, "downstream_occupancy", 0.0)),
                    float(getattr(ob, "green_wave_bonus", 0.0)),
                    "UNKNOWN",
                )
            )
        self.record_observations_batch(run_id, lane_rows=rows)
        return len(rows)

    def get_table_counts(self) -> Dict[str, int]:
        """Return actual row counts for every domain table (diagnostics & auditing)."""
        tables = (
            "schema_version",
            "arrival_traces",
            "simulation_runs",
            "run_configurations",
            "network_intersections",
            "network_links",
            "lane_observations",
            "link_observations",
            "scheduling_decisions",
            "signal_transitions",
            "starvation_events",
            "coordination_events",
            "vehicle_records",
            "vehicle_transfer_events",
            "run_metrics",
            "comparison_runs",
            "comparison_members",
        )
        counts: Dict[str, int] = {}
        with self._db.transaction(write=False) as conn:
            for t in tables:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {t}").fetchone()
                counts[t] = int(row["cnt"]) if row else 0
        return counts
