"""Versioned REST API routes (`/api/v1/...`) for Traffic Streamliner."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from flask import Blueprint, Response, current_app, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from traffic_streamliner import __version__
from traffic_streamliner.core.models import (
    CongestionLevel,
    LaneObservation,
    LaneRole,
    LaneState,
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SourceType,
    VehicleType,
)
from traffic_streamliner.simulation.arrivals import ArrivalScenario
from traffic_streamliner.simulation.network_arrivals import NetworkScenario
from traffic_streamliner.storage.database import DatabaseError
from traffic_streamliner.storage.repositories import TrafficRepository
from traffic_streamliner.web.serialization import dicts_to_csv_string, error_envelope
from traffic_streamliner.web.session_manager import SimulationSessionManager
from traffic_streamliner.web.validation import (
    ApiConflictError,
    ApiNotFoundError,
    ApiPayloadTooLargeError,
    ApiValidationError,
    validate_comparison_payload,
    validate_create_run_payload,
    validate_identifier,
    validate_pagination_and_filters,
    validate_safe_filename,
    validate_step_payload,
)

ui_bp = Blueprint("ui", __name__)
api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")
SAFE_PNG_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,96}\.png$")


@ui_bp.route("/", methods=["GET"])
def dashboard_index() -> str:
    """Serve the Phase 11 single-page Traffic Control Center dashboard."""
    return render_template("index.html")


def _manager() -> SimulationSessionManager:
    return current_app.extensions["session_manager"]


def _repo() -> TrafficRepository:
    return current_app.extensions["repository"]


def _cfg() -> Any:
    return current_app.extensions["app_config"]


def _parse_json_body(*, optional: bool = False) -> Any:
    if optional and (not request.data or not request.data.strip()):
        return None
    data = request.get_json(silent=True)
    if data is None:
        raise ApiValidationError("Malformed or missing JSON request body", code="invalid_json")
    return data


def _require_run_exists(run_id: str) -> Dict[str, Any]:
    rid = validate_identifier(run_id, "run_id")
    run_row = _repo().get_run(rid)
    if run_row is None:
        raise ApiNotFoundError(f"Run '{rid}' not found")
    return run_row


@api_v1.route("/health", methods=["GET"])
def get_health() -> Response:
    mgr = _manager()
    db_status = _repo().db.health_check()
    return jsonify(
        {
            "status": "ok",
            "service": "Traffic Streamliner Backend API",
            "version": __version__,
            "prototype_notice": "Local research & simulation prototype only; not certified for live road hardware.",
            "active_sessions": mgr.active_session_count(),
            "max_active_sessions": mgr.limits.max_active_sessions,
            "database": db_status,
        }
    )


@api_v1.route("/config", methods=["GET"])
def get_config_summary() -> Response:
    cfg = _cfg()
    return jsonify(
        {
            "system": {
                "project_name": cfg.system.project_name,
                "device": cfg.system.device,
                "default_seed": cfg.system.default_seed,
            },
            "signal_control": {
                "phase_plan": cfg.signal_control.phase_plan.value,
                "min_green_sec": cfg.signal_control.timings.min_green_sec,
                "max_green_sec": cfg.signal_control.timings.max_green_sec,
                "yellow_sec": cfg.signal_control.timings.yellow_sec,
                "all_red_sec": cfg.signal_control.timings.all_red_sec,
                "fixed_green_sec": cfg.signal_control.timings.fixed_green_sec,
                "rr_quantum_sec": cfg.signal_control.timings.rr_quantum_sec,
            },
            "density": {
                "default_lane_capacity_pcu": cfg.density.default_lane_capacity_pcu,
                "pcu_weights": dict(cfg.density.pcu_weights),
                "low_max": cfg.density.low_max,
                "moderate_max": cfg.density.moderate_max,
            },
            "starvation": {
                "enabled": cfg.starvation.enabled,
                "max_wait_sec": cfg.starvation.max_wait_sec,
                "aging_exponent": cfg.starvation.aging_exponent,
            },
            "coordination": {
                "enabled": cfg.coordination.enabled,
                "spillback_threshold": cfg.coordination.spillback_threshold,
                "backpressure_green_reduction_factor": cfg.coordination.backpressure_green_reduction_factor,
                "green_wave_lookahead_sec": cfg.coordination.green_wave_lookahead_sec,
            },
            "simulation": {
                "tick_dt_sec": cfg.simulation.tick_dt_sec,
                "adaptive_decision_interval_sec": cfg.simulation.adaptive_decision_interval_sec,
                "saturation_flow_pcu_per_sec": cfg.simulation.saturation_flow_pcu_per_sec,
                "default_arrival_rates_vpm": dict(cfg.simulation.default_arrival_rates_vpm),
                "vehicle_type_probabilities": dict(cfg.simulation.vehicle_type_probabilities),
            },
            "limits": {
                "max_duration_sec": _manager().limits.max_duration_sec,
                "max_active_sessions": _manager().limits.max_active_sessions,
                "max_page_limit": _manager().limits.max_page_limit,
            },
        }
    )


@api_v1.route("/schedulers", methods=["GET"])
def get_schedulers() -> Response:
    return jsonify(
        {
            "schedulers": [
                {"id": SchedulingAlgorithm.FIXED_TIME.value, "label": "Fixed-Time", "type": "non_preemptive_baseline"},
                {"id": SchedulingAlgorithm.FCFS.value, "label": "First Come First Served (FCFS)", "type": "baseline"},
                {"id": SchedulingAlgorithm.ROUND_ROBIN.value, "label": "Round Robin", "type": "non_preemptive_baseline"},
                {"id": SchedulingAlgorithm.PRIORITY.value, "label": "Priority Scheduling", "type": "baseline"},
                {"id": SchedulingAlgorithm.HYBRID.value, "label": "Hybrid Adaptive", "type": "adaptive_coordinated"},
            ],
            "phase_plans": [p.value for p in PhasePlanType],
        }
    )


@api_v1.route("/scenarios", methods=["GET"])
def get_scenarios() -> Response:
    return jsonify(
        {
            "single_intersection": [s.value for s in ArrivalScenario if s != ArrivalScenario.MANUAL],
            "multi_intersection": [s.value for s in NetworkScenario if s != NetworkScenario.MANUAL],
        }
    )


@api_v1.route("/network/topology", methods=["GET"])
def get_default_topology() -> Response:
    topo = _manager().default_topology
    return jsonify(
        {
            "network_name": topo.network_name,
            "description": topo.description,
            "intersections": [
                {
                    "intersection_id": n.intersection_id,
                    "label": n.label,
                    "grid_pos": list(n.grid_pos) if n.grid_pos else None,
                    "arrival_rates_vpm": dict(n.arrival_rates_vpm),
                }
                for n in topo.intersections.values()
            ],
            "links": [
                {
                    "link_id": lk.link_id,
                    "from_intersection_id": lk.from_id,
                    "from_approach": lk.from_approach,
                    "to_intersection_id": lk.to_id,
                    "to_approach": lk.to_approach,
                    "transit_time_sec": lk.transit_time_sec,
                    "capacity_pcu": lk.capacity_pcu,
                }
                for lk in topo.links.values()
            ],
        }
    )


@api_v1.route("/runs", methods=["POST"])
def create_run() -> Response:
    mgr = _manager()
    payload = _parse_json_body()
    params = validate_create_run_payload(payload, _cfg(), mgr.default_topology, mgr.limits)
    run_record = mgr.create_run(params)
    resp = jsonify(run_record)
    resp.status_code = 201
    return resp


@api_v1.route("/runs", methods=["GET"])
def list_runs() -> Response:
    mgr = _manager()
    limit, offset, _, _ = validate_pagination_and_filters(dict(request.args), mgr.limits)
    run_type = request.args.get("run_type")
    algorithm = request.args.get("algorithm") or request.args.get("scheduler")
    scenario = request.args.get("scenario")
    status = request.args.get("status")
    return jsonify(
        _repo().list_runs(
            run_type=run_type,
            algorithm=algorithm,
            scenario=scenario,
            status=status,
            limit=limit,
            offset=offset,
        )
    )


@api_v1.route("/runs/<run_id>", methods=["GET"])
def get_run_detail(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().get_run_status(rid))


@api_v1.route("/runs/<run_id>/start", methods=["POST"])
def start_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().start_run(rid))


@api_v1.route("/runs/<run_id>/pause", methods=["POST"])
def pause_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().pause_run(rid))


@api_v1.route("/runs/<run_id>/resume", methods=["POST"])
def resume_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().resume_run(rid))


@api_v1.route("/runs/<run_id>/step", methods=["POST"])
def step_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    mgr = _manager()
    run_row = _require_run_exists(rid)
    raw = _parse_json_body(optional=True)
    phases = _cfg().signal_control.build_phases(PhasePlanType(run_row["phase_plan"]))
    valid_phase_ids = {p.phase_id for p in phases}
    if run_row["run_type"] == "single_intersection":
        valid_iids = {"I1"}
    else:
        valid_iids = {n["intersection_id"] for n in run_row.get("network_intersections", [])} or {"I1", "I2", "I3", "I4"}

    parsed = validate_step_payload(
        raw,
        default_dt=float(run_row["tick_dt_sec"]),
        valid_phase_ids=valid_phase_ids,
        valid_intersection_ids=valid_iids,
        limits=mgr.limits,
    )
    return jsonify(
        mgr.step_run(
            rid,
            steps=parsed["steps"],
            dt_sec=parsed["dt_sec"],
            blocked_phases_by_intersection=parsed["blocked_phases_by_intersection"],
        )
    )


@api_v1.route("/runs/<run_id>/stop", methods=["POST"])
def stop_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().stop_run(rid))


@api_v1.route("/runs/<run_id>/reset", methods=["POST"])
def reset_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().reset_run(rid))


@api_v1.route("/runs/<run_id>/snapshot", methods=["GET"])
def get_snapshot(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().get_snapshot(rid))


@api_v1.route("/runs/<run_id>/metrics", methods=["GET"])
def get_metrics(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    return jsonify(_manager().get_metrics(rid))


@api_v1.route("/runs/<run_id>/observations", methods=["GET"])
def get_observations(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, start_sec, end_sec = validate_pagination_and_filters(dict(request.args), _manager().limits)
    iid = request.args.get("intersection_id")
    lid = request.args.get("lane_id")
    return jsonify(
        _repo().query_lane_observations(
            run_row["run_id"],
            intersection_id=iid,
            lane_id=lid,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
    )


@api_v1.route("/runs/<run_id>/signals", methods=["GET"])
def get_signals(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, start_sec, end_sec = validate_pagination_and_filters(dict(request.args), _manager().limits)
    iid = request.args.get("intersection_id")
    transitions = _repo().query_signal_transitions(
        run_row["run_id"],
        intersection_id=iid,
        start_sec=start_sec,
        end_sec=end_sec,
        limit=limit,
        offset=offset,
    )
    decisions = _repo().query_scheduling_decisions(
        run_row["run_id"],
        intersection_id=iid,
        start_sec=start_sec,
        end_sec=end_sec,
        limit=limit,
        offset=offset,
    )
    return jsonify({"run_id": run_row["run_id"], "transitions": transitions, "decisions": decisions})


@api_v1.route("/runs/<run_id>/starvation-events", methods=["GET"])
def get_starvation_events(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, start_sec, end_sec = validate_pagination_and_filters(dict(request.args), _manager().limits)
    iid = request.args.get("intersection_id")
    lid = request.args.get("lane_id")
    return jsonify(
        _repo().query_starvation_events(
            run_row["run_id"],
            intersection_id=iid,
            lane_id=lid,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
    )


@api_v1.route("/runs/<run_id>/coordination-events", methods=["GET"])
def get_coordination_events(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, start_sec, end_sec = validate_pagination_and_filters(dict(request.args), _manager().limits)
    iid = request.args.get("intersection_id")
    return jsonify(
        _repo().query_coordination_events(
            run_row["run_id"],
            intersection_id=iid,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
            offset=offset,
        )
    )


@api_v1.route("/runs/<run_id>/links", methods=["GET"])
def get_links(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, start_sec, end_sec = validate_pagination_and_filters(dict(request.args), _manager().limits)
    link_id = request.args.get("link_id")
    history = _repo().query_link_observations(
        run_row["run_id"],
        link_id=link_id,
        start_sec=start_sec,
        end_sec=end_sec,
        limit=limit,
        offset=offset,
    )
    return jsonify(
        {
            "run_id": run_row["run_id"],
            "topology_links": run_row.get("network_links", []),
            "observations": history,
        }
    )


@api_v1.route("/runs/<run_id>/vehicles", methods=["GET"])
def get_vehicles(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    limit, offset, _, _ = validate_pagination_and_filters(dict(request.args), _manager().limits)
    status_filter = request.args.get("status")
    include_transfers = str(request.args.get("include_transfers", "false")).lower() == "true"
    vehicles = _repo().query_vehicles(
        run_row["run_id"],
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    payload: Dict[str, Any] = {"run_id": run_row["run_id"], "vehicles": vehicles}
    if include_transfers:
        vid = request.args.get("vehicle_id")
        payload["transfers"] = _repo().query_vehicle_transfers(
            run_row["run_id"],
            vehicle_id=vid,
            limit=limit,
            offset=offset,
        )
    return jsonify(payload)


MAX_EXPORT_ROWS = 25000


def _fetch_all_dataset_rows(repo: TrafficRepository, run_id: str, dataset: str, max_rows: int = MAX_EXPORT_ROWS) -> Tuple[List[Dict[str, Any]], int, bool]:
    """Fetch complete paginated rows for any export dataset up to explicit `max_rows` limit."""
    query_fn_map = {
        "observations": repo.query_lane_observations,
        "vehicles": lambda rid, limit, offset: repo.query_vehicles(rid, limit=limit, offset=offset),
        "transitions": repo.query_signal_transitions,
        "starvation": repo.query_starvation_events,
        "coordination": repo.query_coordination_events,
        "links": repo.query_link_observations,
    }
    fn = query_fn_map[dataset]
    items: List[Dict[str, Any]] = []
    offset = 0
    total_available = 0
    page_size = 500
    while len(items) < max_rows:
        take = min(page_size, max_rows - len(items))
        res = fn(run_id, limit=take, offset=offset)
        total_available = int(res["total"])
        batch = res["items"]
        if not batch:
            break
        items.extend(batch)
        offset += len(batch)
        if offset >= total_available:
            break
    truncated = total_available > len(items)
    return items, total_available, truncated


@api_v1.route("/runs/<run_id>/timeseries", methods=["GET"])
def get_run_timeseries(run_id: str) -> Response:
    """Return complete timestamp-aligned time-series data across the full run horizon."""
    run_row = _require_run_exists(run_id)
    raw_mp = request.args.get("max_points", "180")
    try:
        mp = int(raw_mp)
    except ValueError as exc:
        raise ApiValidationError("'max_points' must be an integer between 10 and 500", details={"field": "max_points"}) from exc
    if mp < 10 or mp > 500:
        raise ApiValidationError("'max_points' must be between 10 and 500", details={"field": "max_points"})
    ts_payload = _repo().query_run_timeseries(run_row["run_id"], max_points=mp)
    if ts_payload is None:
        raise ApiNotFoundError(f"Run '{run_id}' not found")
    return jsonify(ts_payload)


@api_v1.route("/runs/<run_id>/export", methods=["GET"])
def export_run(run_id: str) -> Response:
    run_row = _require_run_exists(run_id)
    rid = run_row["run_id"]
    fmt = str(request.args.get("format", "json")).strip().lower()
    if fmt not in {"json", "csv"}:
        raise ApiValidationError("Export 'format' must be 'json' or 'csv'")
    dataset = str(request.args.get("dataset", "summary")).strip().lower()
    allowed_datasets = {"summary", "observations", "vehicles", "transitions", "starvation", "coordination", "links"}
    if dataset not in allowed_datasets:
        raise ApiValidationError(f"Export 'dataset' must be one of {sorted(allowed_datasets)}")

    repo = _repo()
    filename = validate_safe_filename(f"{rid}_{dataset}", fmt)

    if dataset == "summary":
        rows = [run_row["metrics"]["summary"]] if "metrics" in run_row else [
            {
                "run_id": rid,
                "status": run_row["status"],
                "algorithm": run_row["algorithm"],
                "scenario": run_row["scenario"],
                "source_type": run_row["source_type"],
                "metric_precision": run_row["metric_precision"],
                "arrival_trace_hash": run_row.get("arrival_trace_hash"),
                "telemetry_complete": run_row.get("telemetry_complete", True),
                "cursor_gaps_detected": run_row.get("cursor_gaps_detected", 0),
            }
        ]
        total_records, exported_records, truncated = len(rows), len(rows), False
    else:
        rows, total_records, truncated = _fetch_all_dataset_rows(repo, rid, dataset)
        exported_records = len(rows)

    export_headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-Export-Total-Records": str(total_records),
        "X-Export-Exported-Records": str(exported_records),
        "X-Export-Truncated": "true" if truncated else "false",
    }

    if fmt == "json":
        metrics = _manager().get_metrics(rid) if "metrics" in run_row else None
        payload: Dict[str, Any] = {
            "export_format": "json",
            "run_id": rid,
            "dataset": dataset,
            "source_type": run_row["source_type"],
            "metric_precision": run_row["metric_precision"],
            "arrival_trace_hash": run_row.get("arrival_trace_hash"),
            "telemetry_complete": run_row.get("telemetry_complete", True),
            "cursor_gaps_detected": run_row.get("cursor_gaps_detected", 0),
            "total_records": total_records,
            "exported_records": exported_records,
            "truncated": truncated,
            "max_export_rows": MAX_EXPORT_ROWS,
            "units": {
                "simulation_time": "sec",
                "wait_time": "sec",
                "throughput": "vpm",
                "pcu": "passenger_car_units",
            },
            "waiting_metric_note": "Completed and unfinished/horizon-observed waiting times are reported separately.",
            "run": run_row,
            "metrics": metrics,
            "records": rows,
        }
        if dataset != "summary":
            payload[dataset] = rows
        else:
            obs_preview, obs_total, obs_trunc = _fetch_all_dataset_rows(repo, rid, "observations", max_rows=200)
            payload["observations_count"] = obs_total
            payload["observations"] = obs_preview
            payload["observations_truncated_preview"] = obs_trunc
        resp = jsonify(payload)
        for hk, hv in export_headers.items():
            resp.headers[hk] = hv
        return resp

    csv_text = dicts_to_csv_string(rows)
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers=export_headers,
    )


@api_v1.route("/runs/<run_id>", methods=["DELETE"])
def delete_run(run_id: str) -> Response:
    rid = validate_identifier(run_id, "run_id")
    _manager().delete_run(rid)
    return jsonify({"deleted": True, "run_id": rid})


@api_v1.route("/comparisons", methods=["POST"])
def create_comparison() -> Response:
    mgr = _manager()
    payload = _parse_json_body()
    parsed = validate_comparison_payload(payload, _cfg(), mgr.default_topology, mgr.limits)
    comp = mgr.create_comparison_async(parsed)
    resp = jsonify(comp)
    resp.status_code = 202
    return resp


@api_v1.route("/comparisons", methods=["GET"])
def list_comparisons() -> Response:
    mgr = _manager()
    limit, offset, _, _ = validate_pagination_and_filters(dict(request.args), mgr.limits)
    status = request.args.get("status")
    return jsonify(_repo().list_comparisons(status=status, limit=limit, offset=offset))


@api_v1.route("/comparisons/<comparison_id>", methods=["GET"])
def get_comparison(comparison_id: str) -> Response:
    cid = validate_identifier(comparison_id, "comparison_id")
    comp = _repo().get_comparison(cid)
    if comp is None:
        raise ApiNotFoundError(f"Comparison '{cid}' not found")
    return jsonify(comp)


@api_v1.route("/comparisons/<comparison_id>/stop", methods=["POST"])
def stop_comparison(comparison_id: str) -> Response:
    cid = validate_identifier(comparison_id, "comparison_id")
    return jsonify(_manager().stop_comparison(cid))


@api_v1.route("/benchmarks/latest", methods=["GET"])
def get_latest_benchmark() -> Response:
    """Return pre-generated Phase 12 multi-seed benchmark results if present on disk."""
    root = _project_root_or_none()
    if root is None:
        return jsonify({"available": False, "notice": "Project root unavailable."})
    summary_path = root / "data" / "benchmarks" / "phase12" / "benchmark_summary.json"
    if not summary_path.is_file():
        return jsonify(
            {
                "available": False,
                "notice": "No Phase 12 multi-seed benchmark output found. Run scripts/run_benchmark.py to generate measured results.",
            }
        )
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return jsonify({"available": False, "notice": "Benchmark summary file could not be parsed cleanly."})
    return jsonify(
        {
            "available": True,
            "generated_at_utc": data.get("generated_at_utc"),
            "benchmark_config": data.get("benchmark_config"),
            "total_runs": data.get("total_runs"),
            "all_conservation_verified": data.get("all_conservation_verified"),
            "trace_hashes": data.get("trace_hashes"),
            "aggregated_summary": data.get("aggregated_summary", []),
            "ablation_summary": data.get("ablation_summary", []),
        }
    )


# ----------------------------------------------------------------------
# Video-Analysis Provenance Persistence & Safe Sample Inspection
# ----------------------------------------------------------------------
def _project_root_or_none() -> Optional[Path]:
    root = current_app.extensions.get("project_root")
    if root is not None:
        return Path(root)
    candidate = Path(__file__).resolve().parents[3]
    return candidate if (candidate / "configs").exists() else None


@api_v1.route("/video-samples", methods=["GET"])
def get_video_samples() -> Response:
    """List verified pre-rendered annotated frames, Chiang Mai ROI metadata, and CLI info without loading YOLO."""
    root = _project_root_or_none()
    frames_list: List[Dict[str, Any]] = []
    lane_frames_list: List[Dict[str, Any]] = []
    roi_summary: Dict[str, Any] = {}
    attribution_summary = ""

    if root is not None:
        outputs_dir = root / "data" / "outputs"
        for folder, dest in (("frames", frames_list), ("lane_frames", lane_frames_list)):
            fdir = outputs_dir / folder
            if fdir.is_dir():
                for p in sorted(fdir.glob("*.png")):
                    if SAFE_PNG_PATTERN.match(p.name):
                        dest.append(
                            {
                                "filename": p.name,
                                "folder": folder,
                                "size_bytes": p.stat().st_size,
                                "url": f"/api/v1/video-samples/image/{folder}/{p.name}",
                            }
                        )
        roi_path = root / "configs" / "lanes_intersection_chiangmai.json"
        if roi_path.is_file():
            try:
                raw_roi = json.loads(roi_path.read_text(encoding="utf-8"))
                raw_lanes = raw_roi.get("lanes", {})
                parsed_lanes: List[Dict[str, Any]] = []
                if isinstance(raw_lanes, dict):
                    for lid, ln in raw_lanes.items():
                        role_val = str(ln.get("lane_role", ln.get("role", "incoming")))
                        sched_el = bool(ln.get("scheduling_eligible", role_val == "incoming"))
                        if role_val != "incoming":
                            sched_el = False
                        parsed_lanes.append(
                            {
                                "lane_id": str(lid),
                                "approach": ln.get("approach"),
                                "role": role_val,
                                "scheduling_eligible": sched_el,
                                "observation_available": bool(ln.get("observation_available", True)),
                                "capacity_pcu": ln.get("capacity_pcu"),
                            }
                        )
                elif isinstance(raw_lanes, list):
                    for ln in raw_lanes:
                        role_val = str(ln.get("lane_role", ln.get("role", "incoming")))
                        sched_el = bool(ln.get("scheduling_eligible", role_val == "incoming"))
                        if role_val != "incoming":
                            sched_el = False
                        parsed_lanes.append(
                            {
                                "lane_id": ln.get("lane_id"),
                                "approach": ln.get("approach"),
                                "role": role_val,
                                "scheduling_eligible": sched_el,
                                "observation_available": bool(ln.get("observation_available", True)),
                                "capacity_pcu": ln.get("capacity_pcu"),
                            }
                        )
                roi_summary = {
                    "config_file": "configs/lanes_intersection_chiangmai.json",
                    "description": raw_roi.get("description"),
                    "frame_width": raw_roi.get("frame_width"),
                    "frame_height": raw_roi.get("frame_height"),
                    "anchor_point": raw_roi.get("anchor_point", "bottom_center"),
                    "lanes": parsed_lanes,
                }
            except Exception:
                roi_summary = {}
        attr_path = root / "data" / "samples" / "ATTRIBUTION.md"
        if attr_path.is_file():
            attribution_summary = attr_path.read_text(encoding="utf-8")[:2500]

    return jsonify(
        {
            "source_type": SourceType.VIDEO.value,
            "metric_precision": MetricPrecision.ESTIMATED.value,
            "live_browser_inference_enabled": False,
            "notice": (
                "Dashboard startup does not load YOLO model weights or perform browser-side video decoding. "
                "View persisted VIDEO / ESTIMATED runs or import pre-computed lane observations exported by the CLI pipeline."
            ),
            "cli_commands": {
                "vehicle_detection": (
                    ".\\.venv\\Scripts\\python.exe scripts\\demo_detection.py "
                    "--source data\\samples\\car-detection.mp4 --save-frames-dir data\\outputs\\frames "
                    "--save-video data\\outputs\\car-detection-annotated.mp4"
                ),
                "lane_density": (
                    ".\\.venv\\Scripts\\python.exe scripts\\demo_lane_density.py "
                    "--source data\\samples\\chiang_mai_intersection.ogv "
                    "--lanes-config configs\\lanes_intersection_chiangmai.json "
                    "--anchor bottom_center --save-frames-dir data\\outputs\\lane_frames "
                    "--save-video data\\outputs\\chiang-mai-lane-density.mp4 "
                    "--export-observations-json data\\outputs\\chiang_mai_observations.json"
                ),
            },
            "frames": frames_list,
            "lane_frames": lane_frames_list,
            "roi_summary": roi_summary,
            "attribution": attribution_summary,
        }
    )


@api_v1.route("/video-samples/image/<folder>/<filename>", methods=["GET"])
def get_video_sample_image(folder: str, filename: str) -> Response:
    """Safely serve existing annotated PNG frames without allowing arbitrary filesystem access."""
    if folder not in {"frames", "lane_frames"}:
        raise ApiValidationError("Sample folder must be 'frames' or 'lane_frames'", details={"field": "folder"})
    if not SAFE_PNG_PATTERN.match(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise ApiValidationError("Invalid sample PNG filename", details={"field": "filename"})
    root = _project_root_or_none()
    if root is None:
        raise ApiNotFoundError("Sample outputs directory unavailable")
    base_dir = (root / "data" / "outputs" / folder).resolve()
    target = (base_dir / filename).resolve()
    if target.parent != base_dir or not target.is_file():
        raise ApiNotFoundError(f"Sample image '{folder}/{filename}' not found")
    return send_file(str(target), mimetype="image/png")


@api_v1.route("/video-runs", methods=["POST"])
def create_video_analysis_run() -> Response:
    """Create a strictly VIDEO/ESTIMATED persistence session without touching simulation telemetry."""
    payload = _parse_json_body()
    if not isinstance(payload, dict):
        raise ApiValidationError("Request body must be a JSON object")
    intersection_id = validate_identifier(payload.get("intersection_id", "CAM_1"), "intersection_id")
    source_label = str(payload.get("source_label", "video_stream")).strip()[:120]
    if not source_label:
        raise ApiValidationError("'source_label' must be non-empty")

    cfg = _cfg()
    run_id = f"vid_{validate_identifier(payload.get('run_tag', 'session'), 'run_tag')}_{abs(hash(source_label)) % 100000:05d}"
    import uuid

    run_id = f"vid_{uuid.uuid4().hex[:12]}"
    created = _repo().create_run(
        run_id=run_id,
        run_type="video_analysis",
        status="CREATED",
        algorithm=cfg.scheduling.default_algorithm.value,
        scenario=source_label,
        seed=0,
        duration_sec=1.0,
        tick_dt_sec=cfg.simulation.tick_dt_sec,
        adaptive_decision_interval_sec=cfg.simulation.adaptive_decision_interval_sec,
        phase_plan=cfg.signal_control.phase_plan.value,
        starvation_enabled=cfg.starvation.enabled,
        coordination_enabled=False,
        spillback_aware=False,
        green_wave_enabled=False,
        saturation_flow_pcu_per_sec=cfg.simulation.saturation_flow_pcu_per_sec,
        source_type=SourceType.VIDEO.value,
        metric_precision=MetricPrecision.ESTIMATED.value,
        arrival_trace_id=None,
        arrival_trace_hash=None,
        app_version=__version__,
        effective_config={"run_type": "video_analysis", "intersection_id": intersection_id, "source_label": source_label},
        starvation_config={"enabled": cfg.starvation.enabled},
        coordination_config={"enabled": False},
        lane_capacities={"default_lane_capacity_pcu": cfg.density.default_lane_capacity_pcu},
        pcu_weights=dict(cfg.density.pcu_weights),
    )
    resp = jsonify(created)
    resp.status_code = 201
    return resp


def _strict_non_neg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"'{name}' must be a non-negative integer (got {val!r})")
    return val


def _strict_finite_non_neg_float(val: Any, name: str, *, max_val: Optional[float] = None, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"'{name}' must be a finite number (got {val!r})")
    num = float(val)
    if positive and num <= 0.0:
        raise ValueError(f"'{name}' must be > 0 (got {num})")
    if not positive and num < 0.0:
        raise ValueError(f"'{name}' must be >= 0 (got {num})")
    if max_val is not None and num > max_val:
        raise ValueError(f"'{name}' must be <= {max_val} (got {num})")
    return num


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"'{name}' must be a boolean (got {val!r})")
    return val


@api_v1.route("/video-runs/<run_id>/observations", methods=["POST"])
def ingest_video_observations(run_id: str) -> Response:
    """Persist verified video-derived LaneObservations strictly preserving VIDEO/ESTIMATED provenance."""
    run_row = _require_run_exists(run_id)
    if run_row["run_type"] != "video_analysis" or run_row["source_type"] != "video":
        raise ApiConflictError("Video observations can only be ingested into a 'video_analysis' run")
    payload = _parse_json_body()
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list) or not payload["observations"]:
        raise ApiValidationError("'observations' must be a non-empty list")

    parsed_states: List[Any] = []
    cfg_density = _cfg().density
    iid = validate_identifier(payload.get("intersection_id", "CAM_1"), "intersection_id")
    allowed_approaches = {"N", "S", "E", "W", "UNKNOWN"}
    for idx, item in enumerate(payload["observations"]):
        if not isinstance(item, dict):
            raise ApiValidationError(f"observations[{idx}] must be an object")
        src = item.get("source_type", "video")
        prec = item.get("metric_precision", "estimated")
        if src != "video" or prec != "estimated":
            raise ApiValidationError("Video observations must declare source_type='video' and metric_precision='estimated'")
        try:
            lane_id = str(item["lane_id"]).strip()
            if not lane_id:
                raise ValueError("'lane_id' must be non-empty")
            approach = str(item.get("approach", "UNKNOWN")).strip().upper()
            if approach not in allowed_approaches:
                raise ValueError(f"'approach' must be one of {sorted(allowed_approaches)}")

            ts_sec = _strict_finite_non_neg_float(item["timestamp_sec"], "timestamp_sec")
            obs_avail = _strict_bool(item.get("observation_available", True), "observation_available")
            role = LaneRole(str(item.get("lane_role", "incoming")).strip().lower())
            sched_el_raw = item.get("scheduling_eligible", role == LaneRole.INCOMING)
            sched_el = _strict_bool(sched_el_raw, "scheduling_eligible")
            if role != LaneRole.INCOMING:
                sched_el = False
            starv_trig = _strict_bool(item.get("starvation_triggered", False), "starvation_triggered")

            raw_counts = item.get("vehicle_counts_by_type", {})
            if raw_counts is None:
                raw_counts = {}
            if not isinstance(raw_counts, dict):
                raise ValueError("'vehicle_counts_by_type' must be an object")
            v_counts: Dict[VehicleType, int] = {}
            for k, v in raw_counts.items():
                vt = VehicleType(str(k).strip().lower())
                v_counts[vt] = _strict_non_neg_int(v, f"vehicle_counts_by_type.{k}")

            cap_pcu = _strict_finite_non_neg_float(
                item.get("capacity_pcu", cfg_density.default_lane_capacity_pcu),
                "capacity_pcu",
                positive=True,
            )

            if not obs_avail:
                occ_cnt = _strict_non_neg_int(item.get("occupancy_count", 0), "occupancy_count")
                q_cnt = _strict_non_neg_int(item.get("queued_count", 0), "queued_count")
                cum_cnt = _strict_non_neg_int(item.get("cumulative_count", 0), "cumulative_count")
                dis_cnt = _strict_non_neg_int(item.get("discharged_count", 0), "discharged_count")
                if q_cnt > occ_cnt:
                    raise ValueError("'queued_count' cannot exceed 'occupancy_count'")
                pcu_load = 0.0
                queued_pcu = 0.0
                density = 0.0
                cong = CongestionLevel.LOW
                est_wait = 0.0
                est_max_wait = None
                aging = 0.0
                tp_vpm = 0.0
                starv_trig = False
            else:
                default_occ = sum(v_counts.values()) if v_counts else 0
                occ_cnt = _strict_non_neg_int(item.get("occupancy_count", default_occ), "occupancy_count")
                q_cnt = _strict_non_neg_int(item.get("queued_count", 0), "queued_count")
                cum_cnt = _strict_non_neg_int(item.get("cumulative_count", 0), "cumulative_count")
                dis_cnt = _strict_non_neg_int(item.get("discharged_count", 0), "discharged_count")
                if q_cnt > occ_cnt:
                    raise ValueError("'queued_count' cannot exceed 'occupancy_count'")
                if v_counts and sum(v_counts.values()) > occ_cnt:
                    raise ValueError("sum of 'vehicle_counts_by_type' cannot exceed 'occupancy_count'")

                derived_pcu = (
                    sum(cnt * cfg_density.pcu_weights.get(vt.value, 1.0) for vt, cnt in v_counts.items())
                    if v_counts
                    else float(occ_cnt)
                )
                if item.get("pcu_load") is not None:
                    pcu_load = _strict_finite_non_neg_float(item["pcu_load"], "pcu_load")
                    if v_counts and abs(pcu_load - derived_pcu) > 0.5:
                        raise ValueError(
                            f"'pcu_load' ({pcu_load}) disagrees with weighted 'vehicle_counts_by_type' ({derived_pcu:.2f})"
                        )
                else:
                    pcu_load = derived_pcu

                if item.get("queued_pcu") is not None:
                    queued_pcu = _strict_finite_non_neg_float(item["queued_pcu"], "queued_pcu")
                    if queued_pcu > pcu_load + 1e-4:
                        raise ValueError("'queued_pcu' cannot exceed 'pcu_load'")
                else:
                    queued_pcu = min(pcu_load, float(q_cnt))

                computed_density = pcu_load / cap_pcu
                if item.get("density_score") is not None:
                    density = _strict_finite_non_neg_float(item["density_score"], "density_score")
                    if abs(density - computed_density) > 0.05:
                        raise ValueError(
                            f"'density_score' ({density}) inconsistent with pcu_load/capacity_pcu ({computed_density:.4f})"
                        )
                else:
                    density = computed_density

                if density < cfg_density.low_max:
                    expected_cong = CongestionLevel.LOW
                elif density < cfg_density.moderate_max:
                    expected_cong = CongestionLevel.MODERATE
                else:
                    expected_cong = CongestionLevel.HIGH
                if item.get("congestion_level") is not None:
                    cong = CongestionLevel(str(item["congestion_level"]).strip().lower())
                    if cong != expected_cong:
                        raise ValueError(
                            f"'congestion_level' ({cong.value}) disagrees with threshold for density={density:.4f} ({expected_cong.value})"
                        )
                else:
                    cong = expected_cong

                est_wait = _strict_finite_non_neg_float(item.get("estimated_wait_sec", 0.0), "estimated_wait_sec")
                est_max_wait = (
                    _strict_finite_non_neg_float(item["estimated_max_queued_wait_sec"], "estimated_max_queued_wait_sec")
                    if item.get("estimated_max_queued_wait_sec") is not None
                    else None
                )
                aging = _strict_finite_non_neg_float(item.get("aging_score", 0.0), "aging_score", max_val=1.0)
                tp_vpm = _strict_finite_non_neg_float(item.get("throughput_vpm", 0.0), "throughput_vpm")

            obs = LaneState(
                lane_id=lane_id,
                approach=approach,
                timestamp_sec=ts_sec,
                source_type=SourceType.VIDEO,
                metric_precision=MetricPrecision.ESTIMATED,
                current_occupancy_count=occ_cnt,
                queued_count=q_cnt,
                cumulative_count=cum_cnt,
                discharged_count=dis_cnt,
                vehicle_counts_by_type=v_counts,
                pcu_load=round(pcu_load, 4),
                queued_pcu=round(queued_pcu, 4),
                density_score=round(density, 4),
                congestion_level=cong,
                queued_wait_time_sec=est_wait,
                aging_score=aging,
                starvation_triggered=starv_trig,
                throughput_vpm=tp_vpm,
                estimated_max_queued_wait_sec=est_max_wait,
                oldest_queued_wait_sec=est_max_wait,
                lane_role=role,
                scheduling_eligible=sched_el,
                observation_available=obs_avail,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ApiValidationError(f"Invalid video observation at index {idx}: {exc}") from exc
        parsed_states.append(obs)

    count = _repo().record_video_lane_observations(run_id=run_row["run_id"], intersection_id=iid, observations=parsed_states)
    _repo().update_run_status(
        run_row["run_id"],
        status="COMPLETED",
        completed_at_utc=run_row.get("updated_at_utc"),
    )
    return jsonify({"run_id": run_row["run_id"], "ingested": count, "source_type": "video", "metric_precision": "estimated"}), 201


def register_error_handlers(app: Any) -> None:
    """Attach uniform sanitized JSON error handlers across the Flask app."""

    @app.errorhandler(ApiValidationError)
    def handle_validation(err: ApiValidationError):
        return jsonify(error_envelope(err.code, str(err), details=err.details)), 400

    @app.errorhandler(ApiNotFoundError)
    def handle_not_found(err: ApiNotFoundError):
        return jsonify(error_envelope("not_found", str(err))), 404

    @app.errorhandler(ApiConflictError)
    def handle_conflict(err: ApiConflictError):
        return jsonify(error_envelope("conflict", str(err))), 409

    @app.errorhandler(ApiPayloadTooLargeError)
    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(err: Exception):
        return jsonify(error_envelope("payload_too_large", "Request or session exceeds configured backend limits")), 413

    @app.errorhandler(DatabaseError)
    def handle_db_error(err: DatabaseError):
        return jsonify(error_envelope("database_error", "SQLite persistence operation failed safely")), 500

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException):
        return jsonify(error_envelope("http_error", err.description or err.name)), err.code or 500

    @app.errorhandler(Exception)
    def handle_unexpected(err: Exception):
        app.logger.exception("Unhandled backend API error")
        return jsonify(error_envelope("internal_error", "Internal backend processing error")), 500
