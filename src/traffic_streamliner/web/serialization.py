"""Structured JSON serialization, DB row mappers, and CSV export helpers."""

from __future__ import annotations

import csv
from dataclasses import asdict
import io
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.control.coordinator import LinkTelemetryInput
from traffic_streamliner.control.signal_controller import (
    RecommendationAuditRecord,
    SignalTransitionEvent,
)
from traffic_streamliner.control.starvation import StarvationEvent
from traffic_streamliner.core.models import IntersectionSnapshot, SignalLight
from traffic_streamliner.simulation.entities import SimulatedVehicle
from traffic_streamliner.simulation.metrics import SimulationMetrics
from traffic_streamliner.simulation.network_sim import (
    CoordinationEvent,
    NetworkSimulationMetrics,
    NetworkVehicle,
)


def error_envelope(code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Consistent structured API error format hiding tracebacks and filesystem paths."""
    return {
        "error": {
            "code": str(code),
            "message": str(message),
            "details": details or {},
        }
    }


def serialize_snapshot(snap: IntersectionSnapshot) -> Dict[str, Any]:
    """Convert standardized `IntersectionSnapshot` into a clean JSON-ready dict."""
    lanes = {}
    for lid, st in sorted(snap.lane_states.items()):
        lanes[lid] = {
            "lane_id": st.lane_id,
            "approach": st.approach,
            "timestamp_sec": round(st.timestamp_sec, 6),
            "source_type": st.source_type.value,
            "metric_precision": st.metric_precision.value,
            "lane_role": st.lane_role.value,
            "scheduling_eligible": st.scheduling_eligible,
            "observation_available": st.observation_available,
            "occupancy_count": st.current_occupancy_count,
            "queued_count": st.queued_count,
            "overflow_count": st.overflow_count,
            "overflow_pcu": round(st.overflow_pcu, 4),
            "overflow_avg_wait_sec": round(st.overflow_avg_wait_sec, 4),
            "overflow_max_wait_sec": round(st.overflow_max_wait_sec, 4),
            "cumulative_count": st.cumulative_count,
            "discharged_count": st.discharged_count,
            "pcu_load": round(st.pcu_load, 4),
            "queued_pcu": round(st.queued_pcu, 4),
            "density_score": round(st.density_score, 4),
            "congestion_level": st.congestion_level.value,
            "queued_wait_time_sec": round(st.queued_wait_time_sec, 4),
            "oldest_queued_arrival_sec": st.oldest_queued_arrival_sec,
            "oldest_queued_wait_sec": st.oldest_queued_wait_sec,
            "aging_score": round(st.aging_score, 6),
            "starvation_triggered": st.starvation_triggered,
            "downstream_occupancy": round(st.downstream_occupancy, 4),
            "green_wave_bonus": round(st.green_wave_bonus, 4),
            "throughput_vpm": round(st.throughput_vpm, 4),
        }
    dec_dict = None
    if snap.last_decision is not None:
        dec = snap.last_decision
        dec_dict = {
            "algorithm": dec.algorithm.value,
            "recommended_phase_id": dec.selected_phase_id,
            "recommended_green_sec": round(dec.green_duration_sec, 4),
            "priority_score": round(dec.priority_score, 6),
            "starvation_override": dec.starvation_override,
            "blocked_phases_excluded": list(dec.blocked_phases_excluded),
            "candidate_scores": {k: round(v, 6) for k, v in dec.candidate_scores.items()},
            "score_breakdown": dict(dec.score_breakdown),
            "coordination_note": dec.coordination_note,
            "reason": dec.reason,
        }
    return {
        "intersection_id": snap.intersection_id,
        "timestamp_sec": round(snap.timestamp_sec, 6),
        "source_type": snap.source_type.value,
        "metric_precision": snap.metric_precision.value,
        "algorithm": snap.algorithm.value,
        "phase_plan": snap.phase_plan.value,
        "active_phase_id": snap.active_phase_id,
        "signal_state": snap.signal_state.value,
        "remaining_sec": round(snap.remaining_sec, 4),
        "assigned_green_sec": round(snap.assigned_green_sec, 4),
        "approach_lights": {app: lt.value for app, lt in sorted(snap.approach_lights.items())},
        "blocked_phases": list(snap.blocked_phases),
        "total_discharged": snap.total_discharged,
        "throughput_vpm": round(snap.throughput_vpm, 4),
        "avg_queued_wait_sec": round(snap.avg_queued_wait_sec, 4),
        "max_queued_wait_sec": round(snap.max_queued_wait_sec, 4),
        "most_congested_lane": snap.most_congested_lane,
        "lanes": lanes,
        "last_decision": dec_dict,
    }


def serialize_link_telemetry(link: LinkTelemetryInput) -> Dict[str, Any]:
    return {
        "link_id": link.link_id,
        "from_intersection_id": link.from_id,
        "from_approach": link.from_approach,
        "to_intersection_id": link.to_id,
        "to_approach": link.to_approach,
        "capacity_pcu": round(link.capacity_pcu, 4),
        "occupied_pcu": round(link.occupied_pcu, 4),
        "reserved_pcu": round(link.reserved_pcu, 4),
        "occupied_and_reserved_pcu": round(link.occupied_and_reserved_pcu, 4),
        "available_receiving_pcu": round(link.available_receiving_pcu, 4),
        "occupancy_ratio": round(link.occupancy_ratio, 6),
        "waiting_at_downstream_pcu": round(link.waiting_at_downstream_pcu, 4),
        "in_transit_count": len(link.in_transit_arrival_etas_and_pcu),
        "observation_available": link.observation_available,
    }


def snapshot_to_lane_db_rows(run_id: str, snap: IntersectionSnapshot) -> List[Tuple[Any, ...]]:
    rows: List[Tuple[Any, ...]] = []
    for lid, st in sorted(snap.lane_states.items()):
        sig = snap.approach_lights.get(st.approach, SignalLight.RED).value
        oldest_wait = (
            st.oldest_queued_wait_sec
            if st.oldest_queued_wait_sec is not None
            else (max(0.0, snap.timestamp_sec - st.oldest_queued_arrival_sec) if st.oldest_queued_arrival_sec is not None else None)
        )
        rows.append(
            (
                run_id,
                float(round(snap.timestamp_sec, 6)),
                snap.intersection_id,
                st.lane_id,
                st.approach,
                st.lane_role.value,
                1 if st.scheduling_eligible else 0,
                1 if st.observation_available else 0,
                st.source_type.value,
                st.metric_precision.value,
                int(st.current_occupancy_count),
                int(st.queued_count),
                int(st.overflow_count),
                int(st.cumulative_count),
                int(st.discharged_count),
                float(st.pcu_load),
                float(st.queued_pcu),
                float(st.overflow_pcu),
                float(st.density_score),
                st.congestion_level.value,
                float(oldest_wait) if oldest_wait is not None else None,
                float(st.queued_wait_time_sec),
                float(st.aging_score),
                1 if st.starvation_triggered else 0,
                float(st.downstream_occupancy),
                float(st.green_wave_bonus),
                sig,
            )
        )
    return rows


def links_to_db_rows(
    run_id: str,
    timestamp_sec: float,
    link_states: Dict[str, LinkTelemetryInput],
) -> List[Tuple[Any, ...]]:
    ts = float(round(timestamp_sec, 6))
    return [
        (
            run_id,
            ts,
            lk.link_id,
            float(lk.occupied_pcu),
            float(lk.reserved_pcu),
            float(lk.capacity_pcu),
            float(lk.occupancy_ratio),
            float(lk.waiting_at_downstream_pcu),
            float(lk.available_receiving_pcu),
        )
        for _, lk in sorted(link_states.items())
    ]


def transitions_to_db_rows(
    run_id: str,
    intersection_id: str,
    events: Sequence[SignalTransitionEvent],
) -> List[Tuple[Any, ...]]:
    return [
        (
            run_id,
            intersection_id,
            int(ev.sequence_id),
            float(round(ev.timestamp_sec, 6)),
            ev.previous_state.value,
            ev.next_state.value,
            ev.previous_phase_id,
            ev.next_phase_id,
            ev.transition_reason,
            float(ev.recommended_green_sec) if ev.recommended_green_sec is not None else None,
            float(ev.initial_committed_green_sec) if ev.initial_committed_green_sec is not None else None,
            float(ev.revised_green_target_sec) if ev.revised_green_target_sec is not None else None,
            float(ev.actual_green_sec) if ev.actual_green_sec is not None else None,
            1 if ev.controller_override else 0,
            ev.override_reason,
        )
        for ev in events
    ]


def starvation_events_to_db_rows(
    run_id: str,
    intersection_id: str,
    events: Sequence[StarvationEvent],
) -> List[Tuple[Any, ...]]:
    return [
        (
            run_id,
            intersection_id,
            int(ev.sequence_id),
            ev.event_type.value,
            ev.lane_id,
            ev.approach,
            ev.phase_id,
            float(round(ev.timestamp_sec, 6)),
            float(ev.oldest_queued_wait_sec) if ev.oldest_queued_wait_sec is not None else None,
            float(ev.aging_score),
            1 if ev.starvation_triggered else 0,
            float(ev.trigger_timestamp_sec) if ev.trigger_timestamp_sec is not None else None,
            ev.source_type.value,
            ev.metric_precision.value,
            1 if ev.blocked else 0,
            ev.resolution_status.value,
            ev.resolution_reason,
            ev.wait_basis,
        )
        for ev in events
    ]


def coordination_events_to_db_rows(
    run_id: str,
    events: Sequence[CoordinationEvent],
) -> List[Tuple[Any, ...]]:
    return [
        (
            run_id,
            int(ev.sequence_id),
            float(round(ev.timestamp_sec, 6)),
            ev.intersection_id,
            ev.event_type,
            ev.phase_id,
            ev.approach,
            ev.link_id,
            float(ev.occupancy_ratio) if ev.occupancy_ratio is not None else None,
            float(ev.green_wave_bonus) if ev.green_wave_bonus is not None else None,
            ev.detail,
        )
        for ev in events
    ]


def recommendations_to_db_rows(
    run_id: str,
    intersection_id: str,
    records: Sequence[RecommendationAuditRecord],
    *,
    start_seq: int = 1,
) -> List[Tuple[Any, ...]]:
    rows: List[Tuple[Any, ...]] = []
    for offset, rec in enumerate(records):
        dec = rec.decision
        rows.append(
            (
                run_id,
                int(start_seq + offset),
                float(round(rec.timestamp_sec, 6)),
                intersection_id,
                dec.algorithm.value,
                rec.controller_state_at_decision.value,
                rec.current_phase_at_decision,
                dec.selected_phase_id,
                float(dec.green_duration_sec),
                float(dec.priority_score),
                1 if dec.starvation_override else 0,
                json.dumps(list(dec.blocked_phases_excluded), ensure_ascii=True),
                json.dumps(dec.candidate_scores, sort_keys=True, ensure_ascii=True),
                json.dumps(dec.score_breakdown, sort_keys=True, ensure_ascii=True),
                dec.coordination_note,
                dec.reason,
            )
        )
    return rows


def single_metrics_to_db_payload(
    metrics: SimulationMetrics,
) -> Dict[str, Any]:
    summary = {
        "intersection_id": metrics.intersection_id,
        "algorithm": metrics.algorithm,
        "phase_plan": metrics.phase_plan,
        "scenario": metrics.scenario,
        "seed": metrics.seed,
        "starvation_enabled": metrics.starvation_enabled,
        "duration_sec": round(metrics.duration_sec, 6),
        "tick_dt_sec": metrics.tick_dt_sec,
        "adaptive_decision_interval_sec": metrics.adaptive_decision_interval_sec,
        "total_arrivals": metrics.total_arrivals,
        "total_departures": metrics.total_departures,
        "remaining_in_queue": metrics.remaining_in_queue,
        "remaining_in_overflow": metrics.remaining_in_overflow,
        "remaining_total": metrics.remaining_total,
        "throughput_vpm": round(metrics.throughput_vpm, 4),
        "completed_avg_queued_wait_sec": round(metrics.completed_avg_queued_wait_sec, 4),
        "completed_max_queued_wait_sec": round(metrics.completed_max_queued_wait_sec, 4),
        "completed_p95_queued_wait_sec": round(metrics.completed_p95_queued_wait_sec, 4) if metrics.completed_p95_queued_wait_sec is not None else None,
        "unfinished_avg_queued_wait_sec": round(metrics.unfinished_avg_queued_wait_sec, 4),
        "observed_all_avg_queued_wait_sec": round(metrics.all_vehicles_avg_queued_wait_sec, 4),
        "observed_all_max_queued_wait_sec": round(metrics.all_vehicles_max_queued_wait_sec, 4),
        "completed_avg_system_time_sec": round(metrics.completed_avg_system_time_sec, 4),
        "avg_queue_length": round(metrics.avg_queue_length, 4),
        "time_weighted_avg_queue_length": round(metrics.time_weighted_avg_queue_length, 4),
        "time_weighted_avg_in_lane_queue_length": round(metrics.time_weighted_avg_in_lane_queue_length, 4),
        "time_weighted_avg_overflow_queue_length": round(metrics.time_weighted_avg_overflow_queue_length, 4),
        "avg_density": round(metrics.avg_density, 4),
        "peak_density": round(metrics.peak_density, 4),
        "jains_fairness_index": round(metrics.jains_fairness_index, 6) if metrics.jains_fairness_index is not None else None,
        "demand_normalized_jains_fairness": round(metrics.demand_normalized_jains_fairness, 6) if metrics.demand_normalized_jains_fairness is not None else None,
        "starvation_event_count": metrics.starvation_event_count,
        "unresolved_starvation_episodes": metrics.unresolved_starvation_episodes,
        "controller_override_count": metrics.controller_override_count,
        "signal_transition_count": metrics.signal_transition_count,
        "conservation_verified": metrics.conservation_verified,
        "source_type": "simulation",
        "metric_precision": "measured",
        "units": {
            "wait_time": "sec",
            "throughput": "vpm",
            "queue_length": "vehicles",
        },
    }
    per_intersection = {
        metrics.intersection_id: {
            "arrivals_by_approach": dict(metrics.per_approach_arrivals),
            "departures_by_approach": dict(metrics.per_approach_departures),
            "throughput_vpm": round(metrics.throughput_vpm, 4),
            "peak_density": round(metrics.peak_density, 4),
        }
    }
    return {
        "summary": summary,
        "per_intersection": per_intersection,
        "per_link": {},
        "conservation_verified": metrics.conservation_verified,
        "total_arrivals": metrics.total_arrivals,
        "total_departures": metrics.total_departures,
        "total_internal_transfers": 0,
        "final_network_exits": metrics.total_departures,
        "completed_avg_wait_sec": metrics.completed_avg_queued_wait_sec,
        "observed_all_avg_wait_sec": metrics.all_vehicles_avg_queued_wait_sec,
        "throughput_vpm": metrics.throughput_vpm,
        "peak_density": metrics.peak_density,
        "peak_link_occupancy_ratio": None,
        "stop_bar_spillback_movement_seconds": 0.0,
        "green_wave_recommendation_count": 0,
        "ordinary_green_link_admissions": 0,
        "realized_green_wave_admissions": 0,
        "starvation_event_count": metrics.starvation_event_count,
        "controller_override_count": metrics.controller_override_count,
        "signal_transition_count": metrics.signal_transition_count,
    }


def network_metrics_to_db_payload(metrics: NetworkSimulationMetrics) -> Dict[str, Any]:
    summary = {
        "network_name": metrics.network_name,
        "algorithm": metrics.algorithm.value,
        "phase_plan": metrics.phase_plan.value,
        "scenario": metrics.scenario.value,
        "seed": metrics.seed,
        "duration_sec": round(metrics.duration_sec, 6),
        "tick_dt_sec": metrics.tick_dt_sec,
        "adaptive_decision_interval_sec": metrics.adaptive_decision_interval_sec,
        "starvation_enabled": metrics.starvation_enabled,
        "coordination_enabled": metrics.coordination_enabled,
        "spillback_aware": metrics.spillback_aware,
        "green_wave_enabled": metrics.green_wave_enabled,
        "total_external_arrivals": metrics.total_external_arrivals,
        "total_internal_arrivals": metrics.total_internal_arrivals,
        "total_intersection_departures": metrics.total_intersection_departures,
        "total_internal_transfers": metrics.total_internal_transfers,
        "final_network_exits": metrics.final_network_exits,
        "remaining_at_intersections": metrics.remaining_at_intersections,
        "remaining_in_lanes_and_service": metrics.remaining_in_lanes_and_service,
        "remaining_overflow": metrics.remaining_overflow,
        "remaining_in_transit_on_links": metrics.remaining_in_transit_on_links,
        "remaining_waiting_at_link_ends": metrics.remaining_waiting_at_link_ends,
        "remaining_on_links": metrics.remaining_on_links,
        "network_exit_throughput_vpm": round(metrics.network_exit_throughput_vpm, 4),
        "total_intersection_throughput_vpm": round(metrics.total_intersection_throughput_vpm, 4),
        "completed_avg_network_wait_sec": round(metrics.completed_avg_network_wait_sec, 4) if metrics.completed_avg_network_wait_sec is not None else None,
        "completed_p95_network_wait_sec": round(metrics.completed_p95_network_wait_sec, 4) if metrics.completed_p95_network_wait_sec is not None else None,
        "completed_max_network_wait_sec": round(metrics.completed_max_network_wait_sec, 4) if metrics.completed_max_network_wait_sec is not None else None,
        "completed_avg_transit_sec": round(metrics.completed_avg_transit_sec, 4) if metrics.completed_avg_transit_sec is not None else None,
        "completed_avg_travel_time_sec": round(metrics.completed_avg_travel_time_sec, 4) if metrics.completed_avg_travel_time_sec is not None else None,
        "unfinished_avg_network_wait_sec": round(metrics.unfinished_avg_network_wait_sec, 4) if metrics.unfinished_avg_network_wait_sec is not None else None,
        "observed_all_avg_network_wait_sec": round(metrics.observed_all_avg_network_wait_sec, 4),
        "observed_all_max_network_wait_sec": round(metrics.observed_all_max_network_wait_sec, 4),
        "observed_all_avg_link_end_wait_sec": round(metrics.observed_all_avg_link_end_wait_sec, 4),
        "network_time_weighted_avg_queue_length": round(metrics.network_time_weighted_avg_queue_length, 4),
        "peak_link_occupancy_ratio": round(metrics.peak_link_occupancy_ratio, 6),
        "stop_bar_spillback_movement_seconds": round(metrics.stop_bar_spillback_movement_seconds, 4),
        "downstream_blocked_movement_seconds": round(metrics.downstream_blocked_movement_seconds, 4),
        "blocked_demand_vehicle_seconds": round(metrics.blocked_demand_vehicle_seconds, 4),
        "total_link_end_wait_vehicle_seconds": round(metrics.total_link_end_wait_vehicle_seconds, 4),
        "link_end_blocked_link_seconds": round(metrics.link_end_blocked_link_seconds, 4),
        "downstream_block_override_count": metrics.downstream_block_override_count,
        "controller_override_count": metrics.controller_override_count,
        "signal_transition_count": metrics.signal_transition_count,
        "starvation_event_count": metrics.starvation_event_count,
        "starvation_trigger_count": metrics.starvation_trigger_count,
        "starvation_resolution_count": metrics.starvation_resolution_count,
        "starvation_occlusion_count": metrics.starvation_occlusion_count,
        "unresolved_starvation_episodes": metrics.unresolved_starvation_episodes,
        "green_wave_recommendation_count": metrics.green_wave_recommendation_count,
        "ordinary_green_link_admissions": metrics.ordinary_green_link_admissions,
        "realized_green_wave_admissions": metrics.realized_green_wave_admissions,
        "realized_green_wave_immediate_service_count": metrics.realized_green_wave_immediate_service_count,
        "conservation_verified": metrics.conservation_verified,
        "source_type": metrics.source_type.value,
        "metric_precision": metrics.metric_precision.value,
        "units": {
            "wait_time": "sec",
            "throughput": "vpm",
            "stop_bar_spillback": "movement-seconds",
            "blocked_demand": "vehicle-seconds",
            "link_end_wait": "vehicle-seconds",
        },
    }
    per_intersection = {iid: asdict(im) for iid, im in sorted(metrics.intersections.items())}
    per_link = {lid: round(r, 6) for lid, r in sorted(metrics.link_peak_occupancy_ratios.items())}
    peak_dens = max((im.peak_density for im in metrics.intersections.values()), default=0.0)
    return {
        "summary": summary,
        "per_intersection": per_intersection,
        "per_link": per_link,
        "conservation_verified": metrics.conservation_verified,
        "total_arrivals": metrics.total_external_arrivals,
        "total_departures": metrics.total_intersection_departures,
        "total_internal_transfers": metrics.total_internal_transfers,
        "final_network_exits": metrics.final_network_exits,
        "completed_avg_wait_sec": metrics.completed_avg_network_wait_sec,
        "observed_all_avg_wait_sec": metrics.observed_all_avg_network_wait_sec,
        "throughput_vpm": metrics.network_exit_throughput_vpm,
        "peak_density": peak_dens,
        "peak_link_occupancy_ratio": metrics.peak_link_occupancy_ratio,
        "stop_bar_spillback_movement_seconds": metrics.stop_bar_spillback_movement_seconds,
        "green_wave_recommendation_count": metrics.green_wave_recommendation_count,
        "ordinary_green_link_admissions": metrics.ordinary_green_link_admissions,
        "realized_green_wave_admissions": metrics.realized_green_wave_admissions,
        "starvation_event_count": metrics.starvation_event_count,
        "controller_override_count": metrics.controller_override_count,
        "signal_transition_count": metrics.signal_transition_count,
    }


def single_vehicles_to_db_rows(
    run_id: str,
    vehicles: Sequence[SimulatedVehicle],
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    v_rows: List[Tuple[Any, ...]] = []
    t_rows: List[Tuple[Any, ...]] = []
    for v in vehicles:
        v_rows.append(
            (
                run_id,
                v.vehicle_id,
                v.vehicle_type.value,
                float(v.pcu_weight),
                json.dumps([[v.intersection_id, v.approach]], ensure_ascii=True),
                v.intersection_id,
                v.approach,
                float(round(v.arrival_time_sec, 6)),
                float(round(v.service_start_time_sec, 6)) if v.service_start_time_sec is not None else None,
                float(round(v.departure_time_sec, 6)) if v.departure_time_sec is not None else None,
                float(round(v.accumulated_queued_wait_sec, 6)),
                float(round(v.accumulated_overflow_wait_sec, 6)),
                0.0,
                0.0,
                float(round(v.accumulated_service_sec, 6)),
                1 if v.departure_time_sec is not None else 0,
                v.status.value,
            )
        )
        t_rows.append(
            (
                run_id,
                v.vehicle_id,
                1,
                float(round(v.arrival_time_sec, 6)),
                "external_entry",
                None,
                None,
                v.intersection_id,
                v.approach,
                None,
            )
        )
        if v.departure_time_sec is not None:
            t_rows.append(
                (
                    run_id,
                    v.vehicle_id,
                    2,
                    float(round(v.departure_time_sec, 6)),
                    "boundary_exit",
                    v.intersection_id,
                    v.approach,
                    None,
                    None,
                    None,
                )
            )
    return v_rows, t_rows


def network_vehicles_to_db_rows(
    run_id: str,
    vehicles: Dict[str, NetworkVehicle],
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    v_rows: List[Tuple[Any, ...]] = []
    t_rows: List[Tuple[Any, ...]] = []
    for vid in sorted(vehicles.keys()):
        v = vehicles[vid]
        entry_iid, entry_app = v.route[0]
        v_rows.append(
            (
                run_id,
                v.vehicle_id,
                v.vehicle_type.value,
                float(v.pcu_weight),
                json.dumps([[iid, app] for iid, app in v.route], ensure_ascii=True),
                entry_iid,
                entry_app,
                float(round(v.network_entry_time_sec, 6)),
                float(round(v.service_start_time_sec, 6)) if v.service_start_time_sec is not None else None,
                float(round(v.final_exit_time_sec, 6)) if v.final_exit_time_sec is not None else None,
                float(round(v.total_network_wait_sec, 6)),
                float(round(v.accumulated_overflow_wait_sec, 6)),
                float(round(v.link_end_wait_sec, 6)),
                float(round(v.total_transit_sec, 6)),
                float(round(v.accumulated_service_sec, 6)),
                int(v.hops_completed),
                v.status.value,
            )
        )
        seq = 1
        t_rows.append(
            (
                run_id,
                v.vehicle_id,
                seq,
                float(round(v.network_entry_time_sec, 6)),
                "external_entry",
                None,
                None,
                entry_iid,
                entry_app,
                None,
            )
        )
        if v.link_entry_time_sec is not None and len(v.route) > 1:
            seq += 1
            src_i, src_a = v.route[0]
            dst_i, dst_a = v.route[1]
            t_rows.append(
                (
                    run_id,
                    v.vehicle_id,
                    seq,
                    float(round(v.link_entry_time_sec, 6)),
                    "link_transfer_out",
                    src_i,
                    src_a,
                    dst_i,
                    dst_a,
                    f"{src_i}:{src_a}->{dst_i}:{dst_a}",
                )
            )
            if v.current_hop_idx >= 1:
                seq += 1
                admit_t = float(round((v.link_eta_sec or v.link_entry_time_sec), 6))
                t_rows.append(
                    (
                        run_id,
                        v.vehicle_id,
                        seq,
                        admit_t,
                        "link_admit_in",
                        src_i,
                        src_a,
                        dst_i,
                        dst_a,
                        f"{src_i}:{src_a}->{dst_i}:{dst_a}",
                    )
                )
        if v.final_exit_time_sec is not None:
            seq += 1
            exit_i, exit_a = v.route[-1]
            t_rows.append(
                (
                    run_id,
                    v.vehicle_id,
                    seq,
                    float(round(v.final_exit_time_sec, 6)),
                    "boundary_exit",
                    exit_i,
                    exit_a,
                    None,
                    None,
                    None,
                )
            )
    return v_rows, t_rows


def dicts_to_csv_string(rows: Sequence[Dict[str, Any]], columns: Optional[Sequence[str]] = None) -> str:
    """Serialize structured dict rows cleanly into RFC-4180 CSV text."""
    buf = io.StringIO()
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        flat: Dict[str, Any] = {}
        for col in columns:
            val = row.get(col)
            if isinstance(val, (dict, list)):
                flat[col] = json.dumps(val, sort_keys=True, ensure_ascii=True)
            else:
                flat[col] = val
        writer.writerow(flat)
    return buf.getvalue()
