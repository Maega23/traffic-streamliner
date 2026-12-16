"""Versioned REST API routes (`/api/v1/...`) for Traffic Streamliner."""

from __future__ import annotations

from typing import Any, Dict, List
from flask import Blueprint, Response, current_app, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from traffic_streamliner import __version__
from traffic_streamliner.core.models import (
    LaneObservation,
    LaneRole,
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SourceType,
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

api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")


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

    if fmt == "json":
        metrics = _manager().get_metrics(rid) if "metrics" in run_row else None
        obs = repo.query_lane_observations(rid, limit=5000, offset=0)["items"]
        payload = {
            "export_format": "json",
            "source_type": run_row["source_type"],
            "metric_precision": run_row["metric_precision"],
            "telemetry_complete": run_row.get("telemetry_complete", True),
            "cursor_gaps_detected": run_row.get("cursor_gaps_detected", 0),
            "units": {
                "simulation_time": "sec",
                "wait_time": "sec",
                "throughput": "vpm",
                "pcu": "passenger_car_units",
            },
            "waiting_metric_note": "Completed and unfinished/horizon-observed waiting times are reported separately.",
            "run": run_row,
            "metrics": metrics,
            "observations_count": len(obs),
            "observations": obs if dataset == "observations" else obs[:50],
            "vehicles": repo.query_vehicles(rid, limit=5000, offset=0)["items"] if dataset == "vehicles" else None,
            "transitions": repo.query_signal_transitions(rid, limit=5000, offset=0)["items"] if dataset == "transitions" else None,
            "links": repo.query_link_observations(rid, limit=5000, offset=0)["items"] if dataset == "links" else None,
        }
        resp = jsonify(payload)
        resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return resp

    if dataset == "summary":
        rows = [run_row["metrics"]["summary"]] if "metrics" in run_row else [
            {
                "run_id": rid,
                "status": run_row["status"],
                "algorithm": run_row["algorithm"],
                "scenario": run_row["scenario"],
                "source_type": run_row["source_type"],
                "metric_precision": run_row["metric_precision"],
            }
        ]
    elif dataset == "observations":
        rows = repo.query_lane_observations(rid, limit=5000, offset=0)["items"]
    elif dataset == "vehicles":
        rows = repo.query_vehicles(rid, limit=5000, offset=0)["items"]
    elif dataset == "transitions":
        rows = repo.query_signal_transitions(rid, limit=5000, offset=0)["items"]
    elif dataset == "starvation":
        rows = repo.query_starvation_events(rid, limit=5000, offset=0)["items"]
    elif dataset == "coordination":
        rows = repo.query_coordination_events(rid, limit=5000, offset=0)["items"]
    else:
        rows = repo.query_link_observations(rid, limit=5000, offset=0)["items"]

    csv_text = dicts_to_csv_string(rows)
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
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


# ----------------------------------------------------------------------
# Video-Analysis Provenance Persistence Boundary (Section 14)
# ----------------------------------------------------------------------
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
        status="RUNNING",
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


@api_v1.route("/video-runs/<run_id>/observations", methods=["POST"])
def ingest_video_observations(run_id: str) -> Response:
    """Persist verified video-derived LaneObservations strictly preserving VIDEO/ESTIMATED provenance."""
    run_row = _require_run_exists(run_id)
    if run_row["run_type"] != "video_analysis" or run_row["source_type"] != "video":
        raise ApiConflictError("Video observations can only be ingested into a 'video_analysis' run")
    payload = _parse_json_body()
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list) or not payload["observations"]:
        raise ApiValidationError("'observations' must be a non-empty list")

    parsed_obs: List[LaneObservation] = []
    iid = validate_identifier(payload.get("intersection_id", "CAM_1"), "intersection_id")
    for idx, item in enumerate(payload["observations"]):
        if not isinstance(item, dict):
            raise ApiValidationError(f"observations[{idx}] must be an object")
        src = str(item.get("source_type", "video"))
        prec = str(item.get("metric_precision", "estimated"))
        if src != "video" or prec != "estimated":
            raise ApiValidationError("Video observations must declare source_type='video' and metric_precision='estimated'")
        try:
            obs = LaneObservation(
                lane_id=str(item["lane_id"]),
                approach=str(item.get("approach", "UNKNOWN")),
                timestamp_sec=float(item["timestamp_sec"]),
                source_type=SourceType.VIDEO,
                metric_precision=MetricPrecision.ESTIMATED,
                current_occupancy_count=int(item.get("occupancy_count", 0)),
                queued_count=int(item.get("queued_count", 0)),
                cumulative_count=int(item.get("cumulative_count", 0)),
                discharged_count=int(item.get("discharged_count", 0)),
                estimated_wait_sec=float(item.get("estimated_wait_sec", 0.0)),
                estimated_max_queued_wait_sec=(
                    float(item["estimated_max_queued_wait_sec"])
                    if item.get("estimated_max_queued_wait_sec") is not None
                    else None
                ),
                lane_role=LaneRole(str(item.get("lane_role", "incoming"))),
                scheduling_eligible=bool(item.get("scheduling_eligible", True)),
                observation_available=bool(item.get("observation_available", True)),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ApiValidationError(f"Invalid video observation at index {idx}: {exc}") from exc
        parsed_obs.append(obs)

    count = _repo().record_video_lane_observations(run_id=run_row["run_id"], intersection_id=iid, observations=parsed_obs)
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
